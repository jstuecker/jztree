"""Runtime checks inside jitted code that raise catchable errors, and automatic config fixes.

:func:`raise_if` stops a jitted program before operations that depend on its result run (e.g.
kernels that would overflow an allocation) and raises a ``jax.errors.JaxRuntimeError`` (a
``RuntimeError``) with the values involved. JAX dispatches asynchronously, so the error surfaces
when results are used or awaited, e.g. at ``block_until_ready()``.

Checks name the config field that controls the failing allocation (``fix="alloc_fac_ilist"``) or
``"padding"``. :func:`apply_fix` then increases it, :func:`run_with_fixes` retries until a function
succeeds, and :meth:`CheckInfo.suggest_fixes` returns the factors (see :func:`check_info`).

Set the environment variable ``JZ_SKIP_CHECKS=1`` to remove all checks.
"""
from __future__ import annotations

import dataclasses
import functools
import inspect
import linecache
import math
import os
import re
import string
import sysconfig
from typing import Any, Callable, TypeVar

import numpy as np
import jax
import jax.numpy as jnp
from jztree_cuda import ffi_errors

from .jax_ext import get_vma, pcast_vma, pcast_like

jax.ffi.register_ffi_target("RuntimeCheck", ffi_errors.RuntimeCheck(), platform="CUDA")
jax.ffi.register_ffi_target("RuntimeCheck", ffi_errors.RuntimeCheckCpu(), platform="cpu")

_Config = TypeVar("_Config")

# Read at trace time, so changing it requires retracing (e.g. jax.clear_caches()).
_skip_checks = os.environ.get("JZ_SKIP_CHECKS", "0").lower() not in ("0", "false", "")

def set_skip_checks(skip: bool):
    """Programmatic version of JZ_SKIP_CHECKS. Only affects functions traced afterwards."""
    global _skip_checks
    _skip_checks = bool(skip)

# ------------------------------------------------------------------------------------------------ #
#                                      Trace-time call chain                                       #
# ------------------------------------------------------------------------------------------------ #

# Frames of JAX, the standard library (but not installed packages) and this module are hidden
_jax_dir = os.path.realpath(os.path.dirname(jax.__file__))
_jax_dirs = (_jax_dir + os.sep, _jax_dir + "lib" + os.sep)  # jax/ and jaxlib/
_stdlib_dir = os.path.realpath(sysconfig.get_paths()["stdlib"]) + os.sep
_site_packages = re.compile(r"[/\\](site|dist)-packages[/\\]")

@functools.lru_cache(maxsize=4096)
def _is_hidden_frame(filename):
    path = os.path.realpath(filename)
    return (filename.startswith("<frozen") or path == os.path.realpath(__file__)
            or path.startswith(_jax_dirs)
            or (path.startswith(_stdlib_dir) and _site_packages.search(path) is None))

def _capture_trace(max_depth):
    """(callsite, lines) of the innermost max_depth visible frames, most recent call last."""
    frames = []
    frame = inspect.currentframe()
    while frame is not None and len(frames) < max_depth:
        code = frame.f_code
        if not _is_hidden_frame(code.co_filename):
            frames.append((code.co_filename, frame.f_lineno, code.co_name))
        frame = frame.f_back
    del frame
    if not frames:
        return "<unknown>:0", []
    lines = []
    for filename, lineno, name in reversed(frames):
        lines.append(f'  File "{filename}", line {lineno}, in {name}')
        source = linecache.getline(filename, lineno).strip()
        if source:
            lines.append(f"    {source}")
    return f"{frames[0][0]}:{frames[0][1]}", lines

# ------------------------------------------------------------------------------------------------ #
#                                             raise_if                                             #
# ------------------------------------------------------------------------------------------------ #

# Trace-time information about each check, indexed by check_id
_checks: list[dict] = []
_check_ids: dict[tuple, int] = {}
_check_regex = re.compile(r"\[jztree-check (\d+):([^\]]*)\]")
_message_header = "\nCheckFailed: "

# XLA FFI dtype codes (xla/ffi/api/c_api.h) of the scalar types passed to RuntimeCheck
_ffi_dtype_codes = {
    np.dtype(np.bool_): 1, np.dtype(np.int32): 4, np.dtype(np.int64): 5, np.dtype(np.uint32): 8,
    np.dtype(np.uint64): 9, np.dtype(np.float32): 11, np.dtype(np.float64): 12,
}

def _encode_template(msg, names):
    """Mark the {name} / {} / {0} placeholders of msg for the C++ handler, which fills them in.

    A placeholder becomes SEP index SEP printf-spec SEP with SEP = \\x1f (see ffi_errors.cu); only
    the internal ratio uses a printf spec."""
    out, auto = [], 0
    for literal, field, spec, _ in string.Formatter().parse(msg):
        out.append(literal)
        if field is None:
            continue
        if spec:
            raise ValueError("raise_if messages do not support format specs: {" + field + ":" + spec + "}")
        if field == "":
            idx, auto = auto, auto + 1
        elif field.isdigit():
            idx = int(field)
        else:
            idx = names.index(field)
        out.append(f"\x1f{idx}\x1f{'%.3g' if field == '__ratio__' else ''}\x1f")
    return "".join(out)

def _scalar(v):
    """First element of v, widened to a dtype supported by RuntimeCheck."""
    v = jnp.ravel(jnp.asarray(v))[0]
    if v.dtype.kind in "iub" and v.dtype.itemsize < 4:
        v = v.astype(jnp.uint32 if v.dtype.kind == "u" else jnp.int32)
    elif v.dtype.kind == "f" and v.dtype.itemsize < 4:
        v = v.astype(jnp.float32)
    return v

def _to_bytes(x):
    if x.dtype == jnp.bool_:
        x = x.astype(jnp.uint8)
    return jax.lax.bitcast_convert_type(x, jnp.uint8).reshape(-1)

def _reduce_over_ranks(packed, axes, ratio_offset):
    """Make a packed check identical on all ranks with one all_gather.

    Keeps the values of the failing rank with the largest ratio (float32 at byte ratio_offset), or
    of the first failing rank. Returns the bytes of [any failed, values, rank, number failed]."""
    missing = set(axes) - set(get_vma(packed))
    if missing:
        packed = pcast_vma(packed, missing)
    gathered = jax.lax.all_gather(packed, axes, tiled=False).reshape(-1, packed.shape[0])
    failed = gathered[:, 0] != 0
    score = failed.astype(jnp.float32)
    if ratio_offset is not None:
        ratio = jax.lax.bitcast_convert_type(gathered[:, ratio_offset:ratio_offset + 4], jnp.float32)
        score = jnp.where(failed, ratio, -jnp.inf)
    # explicit int32: raise_if may be traced inside jax.enable_x64()
    rank = jax.lax.argmax(score, 0, jnp.int32)
    nfailed = jnp.sum(failed, dtype=jnp.int32)
    return jnp.concatenate([
        _to_bytes(jnp.any(failed)), gathered[rank, 1:], _to_bytes(rank), _to_bytes(nfailed)
    ])

def raise_if(pred, msg, *fmt_args, fix: str | None = None, max_trace_depth=8, **fmt_kwargs):
    """Stop the program with a readable error if pred is True.

    Returns an int32 zero; adding it to an input of the operations that must not run after a
    failure (e.g. ``ispl = ispl + raise_if(...)``) guarantees that they are not launched.

    Args:
        pred: boolean, the check fails if any element is true (the values shown in the message
            are their first elements). A Python/NumPy False creates no check.
        msg: message with ``{name}`` (or ``{}``) placeholders for fmt_args / fmt_kwargs
        fix: name of the config field that controls the allocation (e.g. ``"alloc_fac_ilist"``),
            or ``"padding"``. Requires ``need`` and ``have`` in fmt_kwargs.
        max_trace_depth: frames of the trace-time call chain in the message

    Under shard_map, the check is reduced over all ranks first, so that every rank raises the same
    error. Kernels inside CUDA graphs must not fail, so check their sizes with raise_if first.
    """
    if _skip_checks or (isinstance(pred, (bool, np.bool_)) and not pred):
        return jnp.int32(0)

    callsite, trace_lines = _capture_trace(max_trace_depth)
    names = [str(i) for i in range(len(fmt_args))] + list(fmt_kwargs)
    values = [_scalar(v) for v in (*fmt_args, *fmt_kwargs.values())]
    pred = jnp.any(jnp.asarray(pred))

    ratio_offset = None
    if fix is not None:
        need, have = (values[names.index(k)].astype(jnp.float32) for k in ("need", "have"))
        ratio_offset = 1 + sum(v.dtype.itemsize for v in values)
        values.append(need / jnp.maximum(have, 1.))
        names.append("__ratio__")
        if fix == "padding":
            msg += ("\nFix: increase the length of the particle arrays per rank by a factor >= "
                    "{__ratio__}: pad the input particles more, or set extra_pad_fac on the config "
                    "of the called function (jz.apply_fix(cfg, error))")
        else:
            msg += f"\nFix: increase {fix} by a factor >= {{__ratio__}} (jz.apply_fix(cfg, error))"

    # A single buffer, so that the handler needs only one device-to-host copy
    packed = jnp.concatenate([_to_bytes(x) for x in (pred, *values)])
    dtypes = [np.dtype(x.dtype) for x in (pred, *values)]

    mesh = jax.sharding.get_abstract_mesh()
    axes = tuple(getattr(mesh, "manual_axes", mesh.axis_names))
    if axes:
        packed = _reduce_over_ranks(packed, axes, ratio_offset)
        dtypes += [np.dtype(np.int32)] * 2
        names += ["__rank__", "__nfailed__"]
        nranks = math.prod(mesh.shape[a] for a in axes)
        msg += f"\n(on rank {{__rank__}}; {{__nfailed__}} of {nranks} ranks failed)"

    info = dict(msg=msg, names=names, nargs=len(fmt_args), callsite=callsite, fix=fix,
                trace=trace_lines, kinds="".join(d.kind for d in dtypes[1:]))
    key = (callsite, msg, tuple(names), tuple(trace_lines), info["kinds"], fix)
    if key not in _check_ids:
        _check_ids[key] = len(_checks)
        _checks.append(info)

    # Python-traceback-like layout: call chain first, the message (filled in by the handler) last
    template = ("Check failed (trace-time call chain, most recent call last):\n"
                + "\n".join(trace_lines) + _message_header + _encode_template(msg, names))
    # Under vmap, every batch element is checked separately
    token = jax.ffi.ffi_call("RuntimeCheck", jax.ShapeDtypeStruct((), jnp.int32),
                             vmap_method="sequential")(
        packed, check_id=np.int64(_check_ids[key]), msg=template,
        types=np.array([_ffi_dtype_codes[d] for d in dtypes], np.int64),
    )
    return pcast_like(token, pred)

# ------------------------------------------------------------------------------------------------ #
#                                       Inspecting and fixing                                      #
# ------------------------------------------------------------------------------------------------ #

@dataclasses.dataclass
class CheckInfo:
    """Details of a failed check, see :func:`check_info`."""
    message: str
    values: dict          # formatting arguments of raise_if (positional ones by index)
    fix: str | None       # config field name or "padding"
    ratio: float | None   # need / have
    rank: int | None      # failing rank with the largest ratio (multi-GPU)
    nfailed: int | None   # number of failed ranks (multi-GPU)
    callsite: str
    trace: str

    def suggest_fixes(self, margin: float = 0.1) -> dict[str, float]:
        """Factors by which to increase quantities, e.g. ``{"alloc_fac_ilist": 1.3}``.

        For "padding" the factor applies to the length of the particle arrays per rank. Raises
        ValueError if the check has no automatic fix."""
        if self.fix is None:
            raise ValueError("This check has no automatic fix; see the message:\n" + self.message)
        return {self.fix: self.ratio * (1. + margin)}

def check_info(error: BaseException) -> CheckInfo | None:
    """Details of the failed check that caused error, or None for other errors."""
    m = _check_regex.search(str(error))
    if m is None or int(m.group(1)) >= len(_checks):
        return None
    info = _checks[int(m.group(1))]
    raw = [(s.strip() != "0") if k == "b" else int(s) if k in "iu" else float(s)
           for s, k in zip(m.group(2).split(","), info["kinds"])]
    values = dict(zip(info["names"], raw))
    text = str(error)[:m.start()].rstrip("\n")
    return CheckInfo(
        message=text[text.rfind(_message_header) + len(_message_header):],
        values={(int(k) if k.isdigit() else k): v for k, v in values.items()
                if not k.startswith("__")},
        fix=info["fix"], ratio=values.get("__ratio__"), rank=values.get("__rank__"),
        nfailed=values.get("__nfailed__"), callsite=info["callsite"], trace="\n".join(info["trace"]),
    )

def _find_fields(cfg, name, path="cfg"):
    """All (path, config) of the (nested) dataclass cfg that have a field called name."""
    if not dataclasses.is_dataclass(cfg) or isinstance(cfg, type):
        return []
    fields = dataclasses.fields(cfg)
    found = [(path, cfg)] if any(f.name == name for f in fields) else []
    for f in fields:
        found += _find_fields(getattr(cfg, f.name), name, f"{path}.{f.name}")
    return found

def _replace_at(cfg, path, name, value):
    """Copy of cfg with field name of the nested config at path (e.g. "cfg.tree") set to value."""
    parts = path.split(".")[1:]
    if not parts:
        return dataclasses.replace(cfg, **{name: value})
    child = _replace_at(getattr(cfg, parts[0]), ".".join(["cfg"] + parts[1:]), name, value)
    return dataclasses.replace(cfg, **{parts[0]: child})

def apply_fix(cfg: _Config, error: BaseException, margin: float = 0.1,
              verbose: bool = True) -> _Config:
    """Return a copy of cfg with the field that caused error increased by need/have * (1+margin).

    The field is searched by name in cfg and its nested configs. Too little padding increases
    ``extra_pad_fac`` (kNN, FoF), which pads the inputs internally. Raises error again if it is
    not a failed check, and ValueError if the check cannot be fixed in cfg.
    """
    info = check_info(error)
    if info is None:
        raise error
    fac = info.suggest_fixes(margin)[info.fix]
    need, have = info.values["need"], info.values["have"]
    where = "" if info.rank is None else f", rank {info.rank}"
    field = "extra_pad_fac" if info.fix == "padding" else info.fix
    found = _find_fields(cfg, field)
    if info.fix == "padding":
        found = [(p, c) for p, c in found if getattr(c, field) is not None]  # None: no padding
        if not found:
            raise ValueError(
                f"The particle arrays are too small (need {need}, have {have} per rank{where}). "
                f"Pad the input particles to a length >= {math.ceil(have * fac)} per rank, or "
                f"set extra_pad_fac (e.g. 0.1) on the config of the called function (kNN, FoF)."
            ) from error
    if len(found) != 1:
        raise ValueError(
            f"The check requires an increase of {info.fix} by a factor {fac:.4g}, but the given "
            f"config ({type(cfg).__name__}) has {len(found) or 'no'} such fields."
        ) from error

    path, c = found[0]
    old = getattr(c, field)
    new = (1. + old) * fac - 1. if info.fix == "padding" else old * fac
    if verbose:
        print(f"jztree: {path}.{field}: {old:.4g} -> {new:.4g} (need {need}, have {have}{where})")
    return _replace_at(cfg, path, field, new)

def run_with_fixes(f: Callable[[_Config], Any], cfg: _Config, max_tries: int = 10,
                   margin: float = 0.1, verbose: bool = True) -> tuple[Any, _Config]:
    """Call f(cfg), increasing allocations with :func:`apply_fix` until it succeeds.

    Returns (result, cfg) with the config that worked. Errors that are not failed checks (or
    cannot be fixed in cfg) are raised.
    """
    for _ in range(max_tries - 1):
        try:
            return jax.block_until_ready(f(cfg)), cfg
        except (jax.errors.JaxRuntimeError, ValueError) as e:
            # On CPU, calling an already compiled function again raises a ValueError instead
            new = apply_fix(cfg, e, margin=margin, verbose=verbose)
            if new == cfg:
                raise RuntimeError("apply_fix did not change the config") from e
            cfg = new
    return jax.block_until_ready(f(cfg)), cfg
