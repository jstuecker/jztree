"""Opt-in process termination at distributed application boundaries.

Use only with a launcher that terminates peers on a nonzero rank exit. No JAX
calls, collectives or distributed shutdown are performed on the failure path.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
import traceback
import uuid


def configure_distributed_fail_fast():
    """Disable JAX cooperative preemption before distributed initialization.

    JAX's preemption service can consume the launcher's SIGTERM instead of
    terminating a blocked peer. This explicit policy chooses prompt termination
    over cooperative preemption/checkpoint handling. Call on every rank before
    ``jax.distributed.initialize``; it does not install signal handlers itself.
    """
    import jax

    if jax.distributed.is_initialized():
        raise RuntimeError("Configure fail-fast before jax.distributed.initialize")
    try:
        jax.config.update("jax_enable_preemption_service", False)
    except AttributeError as error:
        raise RuntimeError("This JAX version does not expose preemption service configuration") from error


def abort_distributed(message, *, rank=None, failure_dir=None, exit_code=1):
    """Record a fatal error, then exit without running Python cleanup handlers.

    Reporting is best effort. An external job timeout is still required for a
    blocked runtime or filesystem. This does not itself terminate other ranks.
    ``failure_dir`` should be an existing writable diagnostic directory.
    """
    if not isinstance(exit_code, int) or not 1 <= exit_code <= 255:
        raise ValueError("exit_code must be between 1 and 255")
    if rank is None:
        rank = os.environ.get("SLURM_PROCID", os.environ.get("JAX_PROCESS_INDEX", "unknown"))
    record = dict(rank=str(rank), pid=os.getpid(), time=time.time(),
                  exit_code=exit_code, message=str(message))
    try:
        # Bypass pytest capture and Python's buffered stderr; preserve traceback.
        os.write(2, ("FATAL_DISTRIBUTED_ERROR " + json.dumps(record) + "\n").encode())
        if failure_dir is not None:
            # UUID also avoids collisions between equal PIDs on different nodes.
            path = Path(failure_dir) / f"fatal-{os.getpid()}-{uuid.uuid4().hex}.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, indent=2) + "\n")
            os.replace(temporary, path)
    except BaseException:
        # A reporting failure must not turn a fatal error into normal shutdown.
        pass
    finally:
        os._exit(exit_code)


@contextmanager
def fatal_distributed_errors(*, rank=None, failure_dir=None):
    """Terminate this rank on an escaping exception, including interrupts.

    Place initialization, execution and final ``jax.block_until_ready`` inside
    the context. Successful execution and ``SystemExit(0)`` are unchanged.
    Exceptions intentionally caught inside the context remain recoverable.
    """
    try:
        yield
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            raise
        abort_distributed(traceback.format_exc(), rank=rank, failure_dir=failure_dir)
