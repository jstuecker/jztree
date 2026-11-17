"""Selecting this diagnostic directory explicitly opts into fatal failures.

The listener accepts only a fixed argument allowlist; select these probes rather
than modifying the listener to accept a new flag. Never collected by default.
"""
import pytest

@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    config.option.distributed_fail_fast = True
