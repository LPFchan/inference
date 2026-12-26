"""GPU placement types, selector validation, llama-server command builder, and GPU detection."""

import copy
import json
import math
import os
import subprocess
from dataclasses import dataclass

from grimoire import config
from grimoire.chat_template import (
    REQUEST_ONLY_TEMPLATE_KWARGS,
    configured_chat_template_kwargs,
    split_chat_template_kwargs,
)
from grimoire.registry import MODELS_DIR, registry as default_registry


@dataclass(frozen=True)
class GpuPlacement:
    """Ordered physical CUDA devices assigned to one backend process."""

    device_ids: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "device_ids", tuple(self.device_ids))
        if not self.device_ids:
            raise ValueError("GPU placement must contain at least one device")
        if any(isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0 for gpu in self.device_ids):
            raise ValueError("GPU placement IDs must be non-negative integers")
        if len(set(self.device_ids)) != len(self.device_ids):
            raise ValueError("GPU placement IDs must be unique")

    @property
    def primary(self):
        return self.device_ids[0]

    @property
    def is_multi(self):
        return len(self.device_ids) > 1


_PIN_INHERIT = "inherit"
_PIN_UNPINNED = "unpinned"


@dataclass(frozen=True)
class RuntimeModelOverride:
    """Ephemeral placement/protection overlay; never persisted in the registry."""

    gpu_ids: tuple[int, ...] | None = None
    tensor_split: tuple[float, ...] | None = None
    pin_state: str | int = _PIN_INHERIT

    @property
    def empty(self):
        return self.gpu_ids is None and self.pin_state == _PIN_INHERIT


_SELECTOR_FLAGS = {
    "--split-mode": "split_mode",
    "-sm": "split_mode",
    "--tensor-split": "tensor_split",
    "-ts": "tensor_split",
    "--main-gpu": "main_gpu",
    "-mg": "main_gpu",
}
_UNSAFE_MULTI_DEVICE_FLAGS = {
    "--device",
    "-dev",
    "--device-draft",
    "-devd",
}
_SELECTOR_ENV_VARS = (
    "LLAMA_ARG_SPLIT_MODE",
    "LLAMA_ARG_TENSOR_SPLIT",
    "LLAMA_ARG_MAIN_GPU",
)

MIRROR_SUFFIX = "@mirror"


def mirror_twin_name(model_name):
    """Manager-internal name of a model's mirror-mode twin (never in the registry)."""
    return f"{model_name}{MIRROR_SUFFIX}"


def effective_extra_args(cfg, family_defaults_getter=None, *, registry=None):
    """Return model and family extra arguments in command-line order."""
    args = [str(arg) for arg in (cfg.get("extra-args", []) or [])]
    family = cfg.get("family")
    if family:
        getter = family_defaults_getter or (registry or default_registry).get_family_defaults
        fd = getter(family)
        args.extend(str(arg) for arg in (fd.get("extra-args", []) or []))
    return args


def validate_multi_gpu_selectors(cfg, placement, family_defaults_getter=None, *, registry=None):
    """Validate llama.cpp selectors against CUDA's placement-local numbering."""
    if not placement.is_multi:
        return

    args = effective_extra_args(
        cfg,
        family_defaults_getter=family_defaults_getter,
        registry=registry,
    )
    selectors = {}
    index = 0
    while index < len(args):
        token = args[index]
        flag, separator, inline_value = token.partition("=")
        if flag in _UNSAFE_MULTI_DEVICE_FLAGS:
            raise ValueError(f"'{flag}' is not supported with 'gpu-ids'")
        selector = _SELECTOR_FLAGS.get(flag)
        if selector is None:
            index += 1
            continue
        if selector in selectors:
            raise ValueError(f"Duplicate or conflicting GPU selector '{flag}'")
        if separator:
            value = inline_value
        else:
            index += 1
            if index >= len(args) or args[index].startswith("-"):
                raise ValueError(f"GPU selector '{flag}' requires a value")
            value = args[index]
        if not value:
            raise ValueError(f"GPU selector '{flag}' requires a value")
        selectors[selector] = value
        index += 1

    split_mode = selectors.get("split_mode")
    if split_mode is not None:
        if split_mode not in {"layer", "row", "tensor"}:
            raise ValueError(f"Invalid multi-GPU split mode '{split_mode}'")

    tensor_split = selectors.get("tensor_split")
    if tensor_split is not None:
        pieces = tensor_split.split(",")
        if len(pieces) != len(placement.device_ids):
            raise ValueError(
                f"--tensor-split has {len(pieces)} values for "
                f"{len(placement.device_ids)} visible GPUs"
            )
        try:
            proportions = [float(piece) for piece in pieces]
        except ValueError as exc:
            raise ValueError("--tensor-split values must be numeric") from exc
        if any(not math.isfinite(value) or value < 0 for value in proportions) or not any(proportions):
            raise ValueError("--tensor-split values must be finite non-negative proportions with a positive total")

    main_gpu = selectors.get("main_gpu")
    if main_gpu is not None:
        try:
            logical_gpu = int(main_gpu)
        except ValueError as exc:
            raise ValueError("--main-gpu must be a logical GPU integer") from exc
        if str(logical_gpu) != main_gpu.strip() or not 0 <= logical_gpu < len(placement.device_ids):
            raise ValueError(
                f"--main-gpu {main_gpu!r} is outside logical visible-device range "
                f"0-{len(placement.device_ids) - 1}"
            )


def configure_gpu_environment(env, cfg, placement, *, registry=None):
    """Apply validated ordered CUDA visibility for one placement."""
    validate_multi_gpu_selectors(cfg, placement, registry=registry)
    if placement.is_multi:
        for key in _SELECTOR_ENV_VARS:
            env.pop(key, None)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in placement.device_ids)
    return env


def _resolve_config_path(path, base_dir=MODELS_DIR):
    if not path:
        return None
    path = str(path)
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir, path)


def _extend_optional_arg(cmd, cfg, key, flag=None):
    value = cfg.get(key)
    if value is not None:
        cmd.extend([flag or f"--{key}", str(value)])


def _prepend_library_paths(env, paths, exclude_prefixes=()):
    existing = []
    for path in env.get("LD_LIBRARY_PATH", "").split(":"):
        if not path:
            continue
        if any(path == prefix or path.startswith(f"{prefix}/") for prefix in exclude_prefixes):
            continue
        existing.append(path)

    merged = []
    for path in [*(paths or []), *existing]:
        if path and path not in merged:
            merged.append(path)
    if merged:
        env["LD_LIBRARY_PATH"] = ":".join(merged)
    else:
        env.pop("LD_LIBRARY_PATH", None)


def build_cmd(cfg, port, alias=None, *, registry=None):
    """Build llama-server command from model config."""
    model_path = _resolve_config_path(cfg["file"])
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")

    cmd = [
        config.LLAMA_SERVER_BIN,
        "--model", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(cfg.get("ctx-size", config.DEFAULT_CTX_SIZE)),
        "--n-gpu-layers", str(cfg.get("n-gpu-layers", config.DEFAULT_N_GPU_LAYERS)),
        "--parallel", str(cfg.get("parallel", 1)),
    ]

    capabilities = cfg.get("capabilities", [])
    if "completion" in capabilities:
        cmd.append("--jinja")

    cmd.extend([
        "--flash-attn", "on" if not cfg.get("cpu-only") else "off",
        "--metrics",
        "--slot-save-path", "/dev/shm/grimoire-slots",
        "--predict", str(cfg.get("predict", config.DEFAULT_PREDICT)),
    ])

    effective_alias = alias or cfg.get("alias")
    if effective_alias:
        cmd.extend(["--alias", effective_alias])

    if cfg.get("cache-type-k"):
        cmd.extend(["--cache-type-k", cfg["cache-type-k"]])
    if cfg.get("cache-type-v"):
        cmd.extend(["--cache-type-v", cfg["cache-type-v"]])

    if cfg.get("mmproj"):
        mmproj_path = _resolve_config_path(cfg["mmproj"])
        if not mmproj_path or not os.path.exists(mmproj_path):
            raise FileNotFoundError(f"MMProj file not found at {mmproj_path}")
        cmd.extend(["--mmproj", mmproj_path])

    family = cfg.get("family")
    family_defaults = (registry or default_registry).get_family_defaults(family) if family else {}

    if "chat-template-file" in cfg:
        chat_template_file = cfg.get("chat-template-file")
    else:
        chat_template_file = family_defaults.get("chat-template-file")
    if chat_template_file:
        template_path = _resolve_config_path(chat_template_file, base_dir="/")
        if not template_path or not os.path.exists(template_path):
            raise FileNotFoundError(f"Chat template file not found at {template_path}")
        cmd.extend(["--chat-template-file", template_path])

    _extend_optional_arg(cmd, cfg, "image-min-tokens")
    _extend_optional_arg(cmd, cfg, "image-max-tokens")

    spec_type = cfg.get("speculative-type")
    if spec_type in ("nextn", "mtp"):
        # TheTom's fork (and upstream #22673) use draft-mtp for --spec-type.
        # For nextn (Qwen), MTP layers are in the same GGUF — the server
        # auto-detects them, so we do NOT pass -md (which would load a full
        # second model copy and double VRAM).
        # For mtp (Gemma4), the assistant is a separate GGUF file passed via -md.
        cmd.extend(["--spec-type", "draft-mtp"])
        if spec_type == "mtp":
            mtp_head = _resolve_config_path(cfg.get("mtp-head"))
            if mtp_head and os.path.exists(mtp_head):
                cmd.extend(["-md", mtp_head])
    model_extra_args, _ = split_chat_template_kwargs(cfg.get("extra-args", []))
    if spec_type in ("nextn", "mtp"):
        model_extra_args = [
            arg for arg in model_extra_args
            if arg != "--spec-type" and arg not in ("nextn", "mtp", "draft-mtp", "draft-nextn")
        ]

    for bias in cfg.get("logit-bias", []) or []:
        cmd.extend(["--logit-bias", str(bias)])

    for arg in model_extra_args:
        cmd.append(str(arg))

    if family:
        family_extra_args, _ = split_chat_template_kwargs(family_defaults.get("extra-args", []))
        for arg in family_extra_args:
            cmd.append(str(arg))

    startup_template_kwargs = configured_chat_template_kwargs(cfg, family_defaults)
    for key in REQUEST_ONLY_TEMPLATE_KWARGS:
        startup_template_kwargs.pop(key, None)
    if startup_template_kwargs:
        cmd.extend(["--chat-template-kwargs", json.dumps(startup_template_kwargs, separators=(",", ":"))])

    return cmd


def runtime_command_signature(cfg, *, registry=None):
    """Return the load-affecting llama-server command for alias reuse."""
    try:
        return tuple(build_cmd(copy.deepcopy(cfg), port=0, alias="__grimoire_runtime__", registry=registry))
    except (FileNotFoundError, KeyError, RuntimeError):
        return None


def detect_gpu_count():
    """Detect number of available GPUs."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--list-gpus"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            gpus = [line for line in result.stdout.splitlines() if line.strip()]
            if gpus:
                return len(gpus)
    except Exception:
        pass
    return 0
