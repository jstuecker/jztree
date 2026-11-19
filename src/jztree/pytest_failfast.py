"""Explicit pytest opt-in; no private pytest/JUnit implementation dependencies."""
from pathlib import Path
import pytest
from jztree.distributed import abort_distributed


def pytest_addoption(parser):
    parser.addoption('--distributed-fail-fast', action='store_true',
                     help='Exit this rank immediately if pytest itself fails (collection, internal '
                          'error, interrupt); requires peer-killing launcher')
    parser.addoption('--multi-gpu', action='store_true', help='Distributed cluster test selection')


class DistributedFailFast:
    def __init__(self, config):
        self.config = config

    def abort(self, message):
        if not self.config.getoption('distributed_fail_fast'):
            return
        xmlpath = self.config.getoption('xmlpath', default=None)
        directory = Path(xmlpath).resolve().parent if xmlpath else None
        abort_distributed(message, failure_dir=directory)

    # Failed tests do not abort: allocation checks fail identically on all ranks, and most tests
    # compare results after their last collective, so all ranks continue with the next test.
    # Crashes still stop the job through the launcher (srun --kill-on-bad-exit).

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_collectreport(self, report):
        yield
        if report.failed:
            self.abort(f'{report.nodeid} (collection)\n{report.longrepr}')

    def pytest_internalerror(self, excrepr, excinfo):
        self.abort(f'pytest internal error\n{excrepr}')

    def pytest_keyboard_interrupt(self, excinfo):
        self.abort(f'pytest interrupted\n{excinfo.getrepr()}')


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    config.pluginmanager.register(DistributedFailFast(config), 'jztree-distributed-fail-fast')
