"""Canonical Pydantic v2 schemas and shared validators for Grimoire model configs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from grimoire import config

BACKEND_LLAMA = "llama"
BACKEND_VLLM_REMOTE = "vllm-remote"

CacheType = Literal["q8_0", "q4_0", "turbo4", "f16"]
PositiveStrictInt = Annotated[StrictInt, Field(gt=0)]
NonEmptyStrictStr = Annotated[StrictStr, StringConstraints(min_length=1)]


def valid_remote_base_url(value: object, allow_path: bool = False) -> bool:
    """Return True for a credential-free HTTP(S) origin (or base path when allow_path=True)."""
    if not isinstance(value, str) or not value:
        return False
    parsed = urlsplit(value)
    return (
        parsed.scheme in {"http", "https"}
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.password is None
        and (allow_path or parsed.path in {"", "/"})
        and not parsed.query
        and not parsed.fragment
    )


def format_validation_error(exc: ValidationError) -> str:
    """Render the first Pydantic validation error with wire field names."""
    first = exc.errors()[0]
    msg = first["msg"]
    if msg.startswith("Value error, "):
        return msg.removeprefix("Value error, ")
    loc = first.get("loc", ())
    if not loc:
        return msg
    parts: list[str] = []
    for item in loc:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
        else:
            parts.append(str(item))
    head = parts[0]
    if "[" in head:
        field_name, suffix = head.split("[", 1)
        label = f"'{field_name}'[{suffix}"
    elif len(parts) > 1:
        label = f"'{'.'.join(parts)}'"
    else:
        label = f"'{head}'"
    return f"{label}: {msg}"


NonNegativeNumber = Annotated[StrictFloat, Field(ge=0)]


class ModelCost(BaseModel):
    """Per-token cost metadata (USD per million tokens)."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    input: NonNegativeNumber | None = None
    output: NonNegativeNumber | None = None
    cache_read: NonNegativeNumber | None = None


class ModelConfig(BaseModel):
    """Canonical schema for one model entry in models.json and /registry/model/{name}."""

    model_config = ConfigDict(
        extra="allow",
        populate_by_name=True,
        allow_inf_nan=False,
    )

    backend: StrictStr = BACKEND_LLAMA
    file: StrictStr | None = None
    remote_url: StrictStr | None = Field(default=None, alias="remote-url")
    remote_agent_url: StrictStr | None = Field(default=None, alias="remote-agent-url")
    remote_model_id: StrictStr | None = Field(default=None, alias="remote-model-id")
    remote_api_key_env: StrictStr | None = Field(default=None, alias="remote-api-key-env")
    remote_session_header: StrictStr | None = Field(default=None, alias="remote-session-header")
    backend_model_id: StrictStr | None = Field(default=None, alias="backend-model-id")

    ctx_size: PositiveStrictInt | None = Field(default=None, alias="ctx-size")
    predict: StrictInt | None = None
    parallel: PositiveStrictInt | None = None
    n_gpu_layers: PositiveStrictInt | None = Field(default=None, alias="n-gpu-layers")
    image_min_tokens: PositiveStrictInt | None = Field(default=None, alias="image-min-tokens")
    image_max_tokens: PositiveStrictInt | None = Field(default=None, alias="image-max-tokens")
    vram_budget_mib: PositiveStrictInt | None = Field(default=None, alias="vram-budget-mib")

    cache_type_k: CacheType | None = Field(default=None, alias="cache-type-k")
    cache_type_v: CacheType | None = Field(default=None, alias="cache-type-v")
    cost: ModelCost | None = None

    extra_args: list[StrictStr] | None = Field(default=None, alias="extra-args")
    accounts: Annotated[list[NonEmptyStrictStr], Field(min_length=1)] | None = None
    replica_peers: list[StrictStr] | None = None
    gpu_ids: list[StrictInt] | None = Field(default=None, alias="gpu-ids")
    cpu_only: StrictBool | None = Field(default=None, alias="cpu-only")

    speculative_type: StrictStr | None = Field(default=None, alias="speculative-type")
    mtp_head: StrictStr | None = Field(default=None, alias="mtp-head")
    api_only: StrictBool | None = Field(default=None, alias="api-only")
    fallback: dict[str, Any] | None = None

    @field_validator("predict")
    @classmethod
    def _validate_predict(cls, value: int | None) -> int | None:
        if value is not None and value != -1 and value <= 0:
            raise ValueError("'predict' must be -1 or a positive integer")
        return value

    @model_validator(mode="after")
    def _validate_cross_field_rules(self) -> ModelConfig:
        extra = self.model_extra or {}
        for retired_field in config.RETIRED_MODEL_FIELDS:
            if extra.get(retired_field):
                raise ValueError(f"'{retired_field}' is no longer supported")

        if self.backend == BACKEND_LLAMA:
            if not self.file:
                raise ValueError("'file' is required and must be a string")
        elif self.backend == BACKEND_VLLM_REMOTE:
            if not valid_remote_base_url(self.remote_url, allow_path=True):
                raise ValueError("'remote-url' must be a credential-free HTTP(S) URL")
            for attr, wire in (
                ("remote_api_key_env", "remote-api-key-env"),
                ("remote_session_header", "remote-session-header"),
            ):
                if attr in self.model_fields_set and not getattr(self, attr):
                    raise ValueError(f"'{wire}' must be a non-empty string")
            if self.remote_agent_url is not None:
                if not valid_remote_base_url(self.remote_agent_url):
                    raise ValueError("'remote-agent-url' must be a credential-free HTTP(S) origin")
                if not self.remote_model_id:
                    raise ValueError("'remote-model-id' is required and must be a string")
            incompatible = [
                wire
                for wire, val in (
                    ("file", self.file),
                    ("cpu-only", self.cpu_only),
                    ("gpu-ids", self.gpu_ids),
                    ("vram-budget-mib", self.vram_budget_mib),
                )
                if val
            ]
            if incompatible:
                raise ValueError(f"Remote backend is incompatible with {', '.join(incompatible)}")
        else:
            raise ValueError(f"Unknown backend '{self.backend}'")

        if self.speculative_type:
            if self.speculative_type not in config.SUPPORTED_SPECULATIVE_TYPES:
                supported = ", ".join(sorted(config.SUPPORTED_SPECULATIVE_TYPES))
                raise ValueError(
                    f"Unsupported speculative-type '{self.speculative_type}' (supported: {supported})"
                )
            if self.speculative_type == "mtp" and not self.mtp_head:
                raise ValueError("'mtp-head' is required when speculative-type is 'mtp'")

        if self.fallback is not None:
            # The fallback overlays an always-up agentless remote on this entry.
            base = self.model_dump(by_alias=True, exclude_unset=True)
            base.pop("fallback", None)
            overlay = {**base, **self.fallback}
            if (
                overlay.get("backend", BACKEND_LLAMA) != BACKEND_VLLM_REMOTE
                or overlay.get("remote-agent-url") is not None
                or not valid_remote_base_url(overlay.get("remote-url"), allow_path=True)
            ):
                raise ValueError("'fallback' must give an agentless remote's fields, such as 'remote-url'")
            for wire in ("remote-api-key-env", "remote-session-header"):
                if wire in self.fallback and (
                    not isinstance(self.fallback[wire], str) or not self.fallback[wire]
                ):
                    raise ValueError(f"'fallback.{wire}' must be a non-empty string")

        if self.gpu_ids is not None:
            if len(self.gpu_ids) < 2:
                raise ValueError("'gpu-ids' must contain at least two GPU IDs")
            if any(gpu < 0 for gpu in self.gpu_ids):
                raise ValueError("'gpu-ids' must contain non-negative integers")
            if len(set(self.gpu_ids)) != len(self.gpu_ids):
                raise ValueError("'gpu-ids' must not contain duplicates")
            incompatible_gpu: list[str] = []
            if self.cpu_only:
                incompatible_gpu.append("cpu-only")
            if self.vram_budget_mib is not None:
                incompatible_gpu.append("vram-budget-mib")
            if incompatible_gpu:
                raise ValueError(f"'gpu-ids' is incompatible with {', '.join(incompatible_gpu)}")

        return self


class RegistryFile(BaseModel):
    """Top-level schema for models.json files."""

    model_config = ConfigDict(extra="allow")

    models: dict[str, ModelConfig] = Field(default_factory=dict)
    fixed: dict[str, StrictInt] = Field(default_factory=dict)
    default: StrictStr | None = None
    family_defaults: dict[str, dict[str, Any]] = Field(default_factory=dict)


def validate_gpu_placement(
    cfg: dict[str, Any],
    *,
    gpu_count: int | None = None,
    fixed_gpu: int | None = None,
    family_defaults_getter: Callable[[str], dict[str, Any]] | None = None,
) -> None:
    """Validate GPU pin, multi-GPU gpu-ids bounds/incompatibilities, and llama.cpp selectors."""
    backend = cfg.get("backend", BACKEND_LLAMA)
    if fixed_gpu is not None:
        if backend == BACKEND_VLLM_REMOTE:
            raise ValueError("Remote backend cannot use a grimoire GPU pin")
        if isinstance(fixed_gpu, bool) or not isinstance(fixed_gpu, int) or fixed_gpu < 0:
            raise ValueError(f"Invalid pinned GPU ID: {fixed_gpu}")
        if gpu_count is not None and fixed_gpu >= gpu_count:
            raise ValueError(f"Pinned GPU {fixed_gpu} is outside available range 0-{gpu_count - 1}")

    gpu_ids = cfg.get("gpu-ids")
    if gpu_ids is None:
        return
    if not isinstance(gpu_ids, list) or len(gpu_ids) < 2:
        raise ValueError("'gpu-ids' must contain at least two GPU IDs")
    if any(isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0 for gpu in gpu_ids):
        raise ValueError("'gpu-ids' must contain non-negative integers")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("'gpu-ids' must not contain duplicates")
    if gpu_count is not None and any(gpu >= gpu_count for gpu in gpu_ids):
        raise ValueError(f"'gpu-ids' contains a GPU outside range 0-{gpu_count - 1}")
    incompatible: list[str] = []
    if cfg.get("cpu-only"):
        incompatible.append("cpu-only")
    if cfg.get("vram-budget-mib") is not None:
        incompatible.append("vram-budget-mib")
    if incompatible:
        raise ValueError(f"'gpu-ids' is incompatible with {', '.join(incompatible)}")
    if fixed_gpu is not None and fixed_gpu != gpu_ids[0]:
        raise ValueError(f"Pinned GPU {fixed_gpu} must equal primary gpu-ids[0] ({gpu_ids[0]})")

    from grimoire.model_manager import GpuPlacement, validate_multi_gpu_selectors

    validate_multi_gpu_selectors(
        cfg,
        GpuPlacement(tuple(gpu_ids)),
        family_defaults_getter=family_defaults_getter,
    )


def validate_model_config(
    data: Any,
    *,
    gpu_count: int | None = None,
    fixed_gpu: int | None = None,
    family_defaults_getter: Callable[[str], dict[str, Any]] | None = None,
) -> ModelConfig:
    """Validate a model config dict with the canonical Pydantic schema and placement rules."""
    if not isinstance(data, dict):
        raise ValueError("Body must be a JSON object")
    try:
        parsed = ModelConfig.model_validate(data)
    except ValidationError as exc:
        raise ValueError(format_validation_error(exc)) from exc
    validate_gpu_placement(
        data,
        gpu_count=gpu_count,
        fixed_gpu=fixed_gpu,
        family_defaults_getter=family_defaults_getter,
    )
    return parsed
