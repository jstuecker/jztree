"""Deliberately fail: run only as isolated bounded distributed diagnostic steps."""
import time
import jax
import jax.numpy as jnp
import pytest
from jax.sharding import PartitionSpec as P
from jztree.jax_ext import raise_if
from jztree.distributed import fatal_distributed_errors


def collective():
    if jax.process_count() < 2:
        pytest.skip('Requires multiple processes')
    mesh = jax.sharding.Mesh(jax.devices(), ('gpus',),
                             axis_types=(jax.sharding.AxisType.Auto,))
    x = jnp.ones((jax.device_count(),), dtype=jnp.int32)
    operation = jax.jit(jax.shard_map(lambda a: jax.lax.psum(a, 'gpus'),
        mesh=mesh, in_specs=P('gpus'), out_specs=P(), check_vma=False))
    jax.block_until_ready(operation(x))
    print(f'FAILFAST_READY rank={jax.process_index()} time={time.time():.6f}', flush=True)
    return mesh, x, operation


def python_failure(label):
    mesh, x, operation = collective()
    if jax.process_index() == jax.process_count() - 1:
        raise RuntimeError(f'INTENTIONAL_FAILFAST_{label}')
    jax.block_until_ready(operation(x))
    # A collective may return before the failed rank is needed. Stay alive so
    # this probe measures launcher peer termination, not ordinary pytest exit.
    time.sleep(180)
    pytest.fail('Peer termination did not arrive')


def test_python_call():
    python_failure('CALL')


@pytest.fixture
def failing_setup():
    python_failure('SETUP')


def test_python_setup(failing_setup):
    pytest.fail('Setup failure did not occur')


@pytest.fixture
def failing_teardown():
    collective()
    yield
    python_failure('TEARDOWN')


def test_python_teardown(failing_teardown):
    pass


def test_application_context():
    with fatal_distributed_errors(rank=jax.process_index()):
        python_failure('APPLICATION')


def callback_failure(failing_rank):
    mesh, x, _ = collective()
    def fail(a):
        token = raise_if(jax.lax.axis_index('gpus') == failing_rank,
                        'INTENTIONAL_FAILFAST_CALLBACK')
        return jax.lax.psum(a + token, 'gpus')
    operation = jax.jit(jax.shard_map(fail, mesh=mesh, in_specs=P('gpus'),
                                    out_specs=P(), check_vma=False))
    executable = operation.lower(x).compile()
    print(f'FAILFAST_EXECUTE rank={jax.process_index()} time={time.time():.6f}', flush=True)
    jax.block_until_ready(executable(x))
    pytest.fail('Callback failure did not occur')


def test_callback():
    callback_failure(0)


def test_callback_worker():
    callback_failure(jax.device_count() - 1)


def test_external_timeout():
    collective()
    # No exception reaches Python: only the external phase timeout can stop it.
    print(f'FAILFAST_HANG rank={jax.process_index()} time={time.time():.6f}', flush=True)
    time.sleep(600)
    pytest.fail('External timeout did not terminate this process')
