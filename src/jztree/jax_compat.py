"""Opt-in environment workarounds; call before JAX backend initialization."""
import os
import shlex

import jax
from jax._src import xla_bridge


def fix_jax_environment():
    """Apply the tested GPU communication settings for JAX 0.11/0.12.

    Like DISCO-DJ's environment helper, select flags by JAX version without
    querying devices. Unlike its advisory helper, reject conflicting explicit
    settings so --jax-fixes cannot silently leave a known problematic value.
    Unrelated flags are preserved. Other JAX versions are left unchanged.
    """
    if xla_bridge.backends_are_initialized():
        raise RuntimeError("Apply JAX fixes before backend initialization")
    version = tuple(jax.__version_info__[:2])
    if version not in ((0, 11), (0, 12)):
        return {}
    selected = {
        "xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl": "false",
        "xla_gpu_allow_ragged_all_to_all_nccl_send_recv_fallback": "true",
        # Conservative compatibility settings for older CUDA/driver stacks.
        "xla_gpu_enable_command_buffer": "",
    }
    if version == (0, 12):
        selected["xla_gpu_unsupported_enable_ragged_all_to_all_multi_host_decomposer"] = "false"
    existing = {}
    for token in shlex.split(os.environ.get("XLA_FLAGS", "")):
        if token.startswith("--"):
            key, sep, value = token[2:].partition("=")
            value = value.lower() if sep else "true"
            if key in selected and value != selected[key]:
                raise RuntimeError(f"Conflicting XLA flag: {token}; expected {selected[key]!r}")
            existing[key] = value
    if os.environ.get("NCCL_CUMEM_ENABLE") not in (None, "0"):
        raise RuntimeError("Conflicting NCCL_CUMEM_ENABLE; expected 0")
    added = {key: value for key, value in selected.items() if key not in existing}
    suffix = " ".join(f"--{key}={value}" for key, value in added.items())
    if suffix:
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + suffix).strip()
    os.environ["NCCL_CUMEM_ENABLE"] = "0"
    return added
