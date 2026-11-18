pytest_plugins = ["failfast_plugin"]

import jax
import jax.numpy as jnp
import pytest
import json
from jztree.jax_compat import fix_jax_environment
from jztree.config import TreeConfig
from jztree.data import PosMass
from jztree.tree import zsort, build_tree_hierarchy
from jztree.comm import should_init_jax_distributed
import sys
import os

# ------------------------------------------------------------------------------------------------ #
#                                         Configure pytest                                         #
# ------------------------------------------------------------------------------------------------ #

def pytest_addoption(parser):
    parser.addoption("--run-cosmo-fof-validation", action="store_true",
                     help="Run the 512^3 multi-host one-versus-eight GPU FoF membership test")
    parser.addoption("--camels", action="store_true",
                     help="Run optional FoF validation using the CAMELS snapshot and hfof")
    parser.addoption("--jax-fixes", action="store_true",
                     help="Apply version-specific GPU environment workarounds before JAX initialization")
    parser.addoption( "--quick", action="store_true", default=False,
        help="Quick mode: deselect slow tests and reduce parametrized tests to first case.",
    )

def pytest_runtest_setup(item):
    if item.config.getoption("--quick"):
        if item.get_closest_marker("skip_in_quick") or item.get_closest_marker("slow"):
            pytest.skip("Skipped in --quick mode")

def pytest_configure(config):
    config.addinivalue_line("markers", "slow: skip the whole test in --quick mode")
    config.addinivalue_line("markers", "skip_in_quick: skip the whole test in --quick mode")
    config.addinivalue_line( "markers",
        "shrink_in_quick(keep_index=0): in --quick mode, keep only the parametrized at index",
    )
    if config.getoption("--jax-fixes"):
        fix_jax_environment()
    print("JAX_ENV " + json.dumps({
        "jax": jax.__version__, "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
        "NCCL_CUMEM_ENABLE": os.environ.get("NCCL_CUMEM_ENABLE"),
    }), flush=True)
    if config.getoption("distributed_fail_fast"):
        from jztree.distributed import configure_distributed_fail_fast
        configure_distributed_fail_fast()
        print("FAILFAST_PREEMPTION disabled", flush=True)
    if should_init_jax_distributed():
        jax.distributed.initialize(
            heartbeat_timeout_seconds=30,
            shutdown_timeout_seconds=60
        )
    else:
        print("Using single-host mode")

    if jax.process_index() != 0:
        # 1. Standard "Quiet" flags
        config.option.quiet = 3
        config.option.no_header = True
        config.option.no_summary = True
        config.option.verbose = -1
        config.option.show_capture = "no"

def pytest_report_teststatus(report, config):
    """Eliminates the 's.sss' dots for non-zero ranks."""
    if jax.process_index() != 0:
        # Returning an empty string for the 'short' status 
        # stops the 's' or '.' from being printed.
        return report.outcome, "", ""

@pytest.hookimpl(tryfirst=True)
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if jax.process_index() != 0:
        # Removes the 'N passed, M skipped in X.XXs' footer
        terminalreporter.stats = {}
        terminalreporter.summary_stats = lambda: None

def _keep_index_from_marker(item) -> int | None:
    """
    Returns the per-test keep index from @pytest.mark.shrink_in_quick(index=...)
    (or @pytest.mark.shrink_in_quick(<int>)), or None if marker not present.
    """
    m = item.get_closest_marker("shrink_in_quick")
    if m is None:
        return None

    if "keep_index" in m.kwargs:
        return int(m.kwargs["keep_index"])
    if m.args:
        return int(m.args[0])
    return 0

def pytest_runtest_setup(item):
    if not item.config.getoption("--quick"):
        return

    # Skip whole tests marked slow
    if item.get_closest_marker("slow") or item.get_closest_marker("skip_in_quick"):
        pytest.skip("Skipped in --quick mode (slow / skip_in_quick)")

    # Shrink parametrized tests that opt in
    keep = _keep_index_from_marker(item)
    if keep is None:
        return

    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return  # not parametrized

    indices = getattr(callspec, "indices", {}) or {}
    if indices and any(i != keep for i in indices.values()):
        pytest.skip(f"Skipped in --quick mode (keep={keep})")

def _silence_process_output() -> None:
    """
    Redirect stdout/stderr to /dev/null at the OS FD level.
    Also rebind sys.stdout/sys.stderr to avoid some Python-level oddities.
    """
    # Make Python less likely to buffer weirdly
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass

    # Redirect low-level file descriptors (covers most output sources)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 1)  # stdout
    os.dup2(devnull_fd, 2)  # stderr
    os.close(devnull_fd)

    # Rebind Python-level streams (some libs write to these objects directly)
    sys.stdout = open(os.devnull, "w")
    sys.stderr = open(os.devnull, "w")

def pytest_unconfigure(config):
    if jax.process_count() > 1: 
        # jax's distributed mode always ends in many warning messages at the end
        # We'll simply silence all output at the end of the session to get rid of them
        _silence_process_output()

# ------------------------------------------------------------------------------------------------ #
#                                             Fixtures                                             #
# ------------------------------------------------------------------------------------------------ #

@pytest.fixture
def npart(request):    
    return getattr(request, "param", 1024*1024)

@pytest.fixture
def pos(npart):
    # pos = jax.random.normal(jax.random.PRNGKey(0), (npart,3), dtype=jnp.float32)
    pos = jax.random.uniform(jax.random.PRNGKey(0), (npart,3), dtype=jnp.float32)
    return jax.block_until_ready(pos)

@pytest.fixture
def pos_z(pos):
    posz, isort = zsort(pos)
    return posz

@pytest.fixture
def pos_mass_z(npart):
    pos0 = jax.random.normal(jax.random.PRNGKey(0), (npart,3))
    posz, isort = zsort(pos0)
    return PosMass(pos=posz, mass=jnp.ones(posz.shape[0]))

@pytest.fixture
def tree_hierarchy(pos_mass_z):
    th = jax.block_until_ready(build_tree_hierarchy.jit(pos_mass_z, cfg_tree=TreeConfig()))
    return th

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    if os.environ.get("CLUSTER_TEST_EXPECTED_GPUS"):
        print(f"CLUSTER_TEST_START rank={jax.process_index()} {item.nodeid}", flush=True)
    yield
    if os.environ.get("CLUSTER_TEST_EXPECTED_GPUS"):
        print(f"CLUSTER_TEST_END rank={jax.process_index()} {item.nodeid}", flush=True)


def pytest_runtest_logreport(report):
    if report.failed and os.environ.get("CLUSTER_TEST_EXPECTED_GPUS"):
        print(f"CLUSTER_TEST_FAILURE {report.nodeid} ({report.when})\n{report.longrepr}", flush=True)
