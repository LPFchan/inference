"""Single model backend process and remote residency lifecycle (ActiveModel)."""

import asyncio
import ctypes
import hashlib
import logging
import os
import signal
import subprocess
from collections import OrderedDict
from datetime import datetime, timezone
from urllib.parse import quote

import httpx

from grimoire import config
from grimoire.registry import (
    BACKEND_LLAMA,
    BACKEND_VLLM_REMOTE,
    _looks_like_local_path,
    _strip_hf_prefix,
    resolve_path,
)
from grimoire.model_manager.placement import (
    GpuPlacement,
    _prepend_library_paths,
    build_cmd,
    configure_gpu_environment,
)

logger = logging.getLogger(__name__)


class LoadRefused(RuntimeError):
    """A load deliberately refused, e.g. it would push out another model."""


def _spawn_child_preexec():
    """Detach into a new session so killpg works, then ask the kernel to SIGTERM
    the child if grimoire dies — prevents orphan llama-server processes from
    holding GPU VRAM after a gateway crash."""
    os.setsid()
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(config.PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
    except Exception:
        pass


def _agent_detail(response):
    """The residency agent's refusal reason, for the caller's 409."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return detail if isinstance(detail, str) and detail else f"remote agent refused: HTTP {response.status_code}"


class ActiveModel:
    """Manage a running model backend process (llama-server)."""

    def __init__(self, name, cfg, port, gpu, *, registry=None):
        self.name = name
        self.cfg = cfg
        self.port = port
        self._registry = registry
        if isinstance(gpu, GpuPlacement):
            self.placement = gpu
        elif gpu is None:
            self.placement = None
        else:
            self.placement = GpuPlacement((gpu,))
        self.gpu = self.placement.primary if self.placement is not None else None
        self.gpus = list(self.placement.device_ids) if self.placement is not None else []
        self.process = None
        self.started = datetime.now(timezone.utc)
        self.backend_model_id = None
        self.status = config.MODEL_STATUS_LOADING
        # Chat requests this process is serving now; picks the least busy replica.
        self.inflight = 0
        # Set on a mirror-mode twin: the model this process is a copy of.
        self.twin_of = None
        self._unloading = False
        self._unload_token: object | None = None
        self.backend_type = cfg.get("backend", BACKEND_LLAMA)
        self.remote_running = False
        # A remote agent may stop other residents to fit this one; only
        # administrators may push other models out.
        self.allow_evict = True

        self.kv_cache_store = None
        self.snapshot_staging_slot: int = 7
        self._tokenizer = None
        self._qwen_prompt_block_cache = OrderedDict()

    def start(self):
        """Start the configured local or remote backend."""
        if getattr(self, "backend_type", BACKEND_LLAMA) == BACKEND_VLLM_REMOTE:
            return self._start_remote()
        return self._start_llama()

    @property
    def backend_base_url(self):
        if self.backend_type == BACKEND_VLLM_REMOTE:
            return self.cfg["remote-url"].rstrip("/")
        return f"http://127.0.0.1:{self.port}"

    def backend_url(self, path=""):
        return f"{self.backend_base_url}/{path.lstrip('/')}" if path else self.backend_base_url

    @property
    def hosted_remote(self):
        """True when the remote is a hosted API that needs a key, not our own vLLM."""
        return self.backend_type == BACKEND_VLLM_REMOTE and bool(self.cfg.get("remote-api-key-env"))

    @property
    def health_path(self):
        # Hosted APIs have no /health; an authenticated model list proves the key works.
        return "v1/models" if self.hosted_remote else "health"

    def remote_headers(self, client_headers=None, caller=None):
        """Headers a hosted remote needs: its key, a client name, a stable session id."""
        if not self.hosted_remote:
            return {}
        env = self.cfg["remote-api-key-env"]
        key = os.environ.get(env)
        if not key:
            raise RuntimeError(f"{self.name}: ${env} is not set")
        client_headers = client_headers or {}
        headers = {
            "authorization": f"Bearer {key}",
            "user-agent": client_headers.get("user-agent") or "grimoire/1.0",
            # Bodies are relayed raw without Content-Encoding, so ask for them uncompressed.
            "accept-encoding": "identity",
        }
        if self.cfg["remote-url"].startswith("https://api.anthropic.com"):
            # The Claude API refuses every route but chat/completions without it.
            headers["anthropic-version"] = client_headers.get("anthropic-version") or "2023-06-01"
        session_header = self.cfg.get("remote-session-header")
        if session_header:
            # Keep the caller's own session id; otherwise one id per caller.
            headers[session_header] = client_headers.get(session_header) or hashlib.sha256(
                f"{self.name}\0{caller or 'anonymous'}".encode()
            ).hexdigest()[:32]
        return headers

    @property
    def supports_kv_slots(self):
        return self.backend_type == BACKEND_LLAMA

    @property
    def remote_agent_url(self):
        """Residency agent origin, or None when the remote is kept running externally."""
        url = self.cfg.get("remote-agent-url")
        return url.rstrip("/") if url else None

    def _start_remote(self):
        # Without an agent the remote is kept running by its own host (systemd);
        # loading only claims it, and wait_ready proves its /health.
        if self.remote_agent_url is None:
            self.remote_running = True
            return {"status": "external"}
        model_id = quote(self.cfg["remote-model-id"], safe="")
        url = f"{self.remote_agent_url}/models/{model_id}/load"
        timeout = float(self.cfg.get("startup-timeout", config.DEFAULT_STARTUP_TIMEOUT)) + 5
        params = None if self.allow_evict else {"evict": "false"}
        with httpx.Client(timeout=timeout) as client:
            response = client.post(url, params=params)
            if response.status_code == 409:
                raise LoadRefused(_agent_detail(response))
            response.raise_for_status()
        self.remote_running = True
        return response.json()

    def _start_llama(self):
        """Start the llama-server process."""
        cmd = build_cmd(self.cfg, self.port, alias=self.name, registry=self._registry)
        env = os.environ.copy()
        if self.placement is not None:
            configure_gpu_environment(env, self.cfg, self.placement, registry=self._registry)
            # Put turboquant ggml libraries first for llama-server.
            _prepend_library_paths(
                env,
                [config.TURBOQUANT_LIB_DIR, config.TURBOQUANT_LIB64_DIR],
            )
        else:
            # CPU-only: hide GPUs entirely so llama-server's CUDA backend
            # doesn't try to init (and OOM) when VRAM is full.
            env["CUDA_VISIBLE_DEVICES"] = ""

        self.process = subprocess.Popen(cmd, env=env, preexec_fn=_spawn_child_preexec)
        return self.process

    async def wait_ready(self, timeout: float = config.DEFAULT_STARTUP_TIMEOUT):
        """Wait until the backend is ready."""
        deadline = asyncio.get_running_loop().time() + timeout
        url = self.backend_url(self.health_path)
        last_error = None

        async with httpx.AsyncClient(timeout=2.0, headers=self.remote_headers()) as client:
            while asyncio.get_running_loop().time() < deadline:
                if not self.is_running():
                    code = self.process.returncode if self.process else "unknown"
                    raise RuntimeError(f"{self.name} exited before becoming ready (code {code})")
                try:
                    response = await client.get(url)
                    if response.status_code == 200:
                        return
                except httpx.ConnectError as e:
                    # Nothing is listening. A model with a fallback should use it
                    # now rather than wait for a backend that may never start.
                    if self.cfg.get("fallback"):
                        raise
                    last_error = e
                except httpx.HTTPError as e:
                    last_error = e
                await asyncio.sleep(1)

        detail = f": {last_error}" if last_error else ""
        raise TimeoutError(f"Timed out waiting for {self.name} on port {self.port}{detail}")

    async def get_backend_model_id(self):
        """Resolve the backend model ID for core alias rewriting."""
        configured = self.cfg.get("backend-model-id")
        if configured:
            return configured
        if self.backend_model_id:
            return self.backend_model_id
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(self.backend_url("v1/models"))
            data = response.json()
            items = data.get("data") or data.get("models") or []
            if items:
                first = items[0]
                if isinstance(first, dict):
                    self.backend_model_id = first.get("id") or first.get("model") or first.get("name")
                elif isinstance(first, str):
                    self.backend_model_id = first
        except Exception as e:
            logger.info(f"Could not resolve backend model id for {self.name}: {e}")
        return self.backend_model_id or self.name

    async def probe_remote_health(self):
        """Return definitive remote health/loading, or None when it cannot be proven."""
        if self.backend_type != BACKEND_VLLM_REMOTE:
            return None

        if self.remote_agent_url is None:
            try:
                async with httpx.AsyncClient(
                    timeout=config.DEFAULT_REMOTE_HEALTH_TIMEOUT,
                    headers=self.remote_headers(),
                ) as client:
                    backend_response = await client.get(self.backend_url(self.health_path))
            except httpx.ConnectError:
                return False
            except httpx.HTTPError:
                return None
            return True if backend_response.status_code == 200 else None

        model_id = quote(self.cfg["remote-model-id"], safe="")
        agent_url = f"{self.remote_agent_url}/models/{model_id}/status"
        try:
            async with httpx.AsyncClient(
                timeout=config.DEFAULT_REMOTE_HEALTH_TIMEOUT
            ) as client:
                agent_response = await client.get(agent_url)
                agent_response.raise_for_status()
                agent_status = agent_response.json()
                if agent_status.get("resident") is False:
                    return False
                if agent_status.get("resident") is not True:
                    return None
                if agent_status.get("alive") is False:
                    return False
                if agent_status.get("alive") is not True:
                    return None
                if agent_status.get("status") == config.MODEL_STATUS_LOADING:
                    return config.MODEL_STATUS_LOADING

                backend_response = await client.get(self.backend_url("health"))
                if backend_response.status_code == 200:
                    return True
        except (httpx.HTTPError, ValueError, TypeError):
            return None
        return None

    def stop(self):
        """Stop the configured local or remote backend."""
        if getattr(self, "backend_type", BACKEND_LLAMA) == BACKEND_VLLM_REMOTE:
            self._stop_remote()
        else:
            self._stop_llama()
        # The server's KV slots die with the process. Clear the marker for the
        # conversation that was resident, or the next request for it sees a
        # match, skips the restore, and runs against an empty slot.
        self._current_conv_id = None

    def _stop_remote(self):
        if not self.remote_running:
            return
        if self.remote_agent_url is None:
            # Unloading releases the claim; the external service keeps running.
            self.remote_running = False
            return
        model_id = quote(self.cfg["remote-model-id"], safe="")
        url = f"{self.remote_agent_url}/models/{model_id}/unload"
        with httpx.Client(timeout=config.DEFAULT_REMOTE_STOP_TIMEOUT) as client:
            response = client.post(url)
            response.raise_for_status()
        self.remote_running = False
        logger.info("Stopped remote model %s", self.name)

    def _stop_llama(self):
        """Stop the llama-server process."""
        if not self.process:
            return
        if self.process.poll() is None:
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except Exception:
                    self.process.kill()
                self.process.wait()
        logger.info(f"Stopped {self.name}")
        self.process = None

    def is_running(self):
        """Check if the process is running."""
        if self.backend_type == BACKEND_VLLM_REMOTE:
            return self.remote_running
        return self.process is not None and self.process.poll() is None

    def get_tokenizer(self):
        """Get or load the tokenizer for this model.

        Reads `tokenizer` from the model config. Values containing a path
        separator (or starting with `.`) are treated as local paths under
        MODELS_DIR; everything else is loaded as a Hugging Face repo id.
        Raises RuntimeError if no tokenizer is configured or loading fails.
        """
        if self._tokenizer is not None:
            return self._tokenizer
        spec = self.cfg.get("tokenizer")
        if not spec:
            raise RuntimeError(
                f"Model '{self.name}' has no 'tokenizer' configured; "
                "an explicit tokenizer (HF repo id or local path) is required"
            )
        from transformers import AutoTokenizer
        resolved_source = resolve_path(self.cfg, "tokenizer") if _looks_like_local_path(spec) else spec
        source = _strip_hf_prefix(str(resolved_source))
        trust_remote = bool(self.cfg.get("tokenizer-trust-remote-code", False))
        self._tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=trust_remote)
        return self._tokenizer
