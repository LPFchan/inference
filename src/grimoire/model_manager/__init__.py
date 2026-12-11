"""Model backend lifecycle management — ActiveModel and ModelManager."""

import asyncio
import httpx

from grimoire.proxy.routes_table import publish as _publish_route_table
from grimoire.registry import MODELS_DIR, registry

from grimoire.model_manager.placement import (
    GpuPlacement,
    MIRROR_SUFFIX,
    RuntimeModelOverride,
    _PIN_INHERIT,
    _PIN_UNPINNED,
    _SELECTOR_ENV_VARS,
    _SELECTOR_FLAGS,
    _UNSAFE_MULTI_DEVICE_FLAGS,
    _extend_optional_arg,
    _prepend_library_paths,
    _resolve_config_path,
    build_cmd,
    configure_gpu_environment,
    detect_gpu_count,
    effective_extra_args,
    mirror_twin_name,
    runtime_command_signature,
    validate_multi_gpu_selectors,
)
from grimoire.model_manager.active_model import (
    ActiveModel,
    LoadRefused,
    _agent_detail,
    _spawn_child_preexec,
)
from grimoire.model_manager.manager import ModelManager

__all__ = [
    "ActiveModel",
    "GpuPlacement",
    "LoadRefused",
    "MIRROR_SUFFIX",
    "ModelManager",
    "RuntimeModelOverride",
    "build_cmd",
    "configure_gpu_environment",
    "detect_gpu_count",
    "effective_extra_args",
    "mirror_twin_name",
    "runtime_command_signature",
    "validate_multi_gpu_selectors",
]
