"""CPU subprocess tests; run directly with Python (no CUDA imports required)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BOOT = f'''
import sys, types
package = types.ModuleType('jztree')
package.__path__ = [{str(ROOT / 'src/jztree')!r}]
sys.modules['jztree'] = package
sys.path.insert(0, {str(ROOT / 'checks')!r})
'''


class FailFastTests(unittest.TestCase):
    def run_child(self, code, files=None):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for name, content in (files or {}).items():
                (directory / name).write_text(content)
            env = dict(os.environ, SLURM_PROCID='3', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
            result = subprocess.run([sys.executable, '-c', BOOT + code], cwd=temp,
                                    env=env, capture_output=True, text=True, timeout=15)
            saved = {p.name:p.read_text() for p in directory.glob('fatal-*.json')}
            return result, saved

    def test_preemption_policy_and_late_configuration_guard(self):
        result, _ = self.run_child('''
import jax
from unittest.mock import patch
from jztree.distributed import configure_distributed_fail_fast
jax.config.update('jax_enable_preemption_service', True)
configure_distributed_fail_fast()
assert not jax.config.jax_enable_preemption_service
with patch.object(jax.distributed, 'is_initialized', return_value=True):
    try:
        configure_distributed_fail_fast()
    except RuntimeError as error:
        assert 'before' in str(error)
    else:
        raise AssertionError('Late configuration was silently accepted')
''')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_context_failure_preserves_traceback_and_bypasses_cleanup(self):
        result, records = self.run_child('''
import atexit
from jztree.distributed import fatal_distributed_errors
atexit.register(lambda: print('UNWANTED_CLEANUP'))
with fatal_distributed_errors(failure_dir='.'):
    raise RuntimeError('unique original failure')
''')
        self.assertEqual(result.returncode, 1)
        self.assertNotIn('UNWANTED_CLEANUP', result.stdout)
        record = json.loads(next(iter(records.values())))
        self.assertEqual(record['rank'], '3')
        self.assertIn('RuntimeError: unique original failure', record['message'])
        self.assertIn('Traceback', result.stderr)

    def test_context_success_and_caught_error_keep_cleanup(self):
        result, records = self.run_child('''
import atexit
from jztree.distributed import fatal_distributed_errors
atexit.register(lambda: print('NORMAL_CLEANUP'))
with fatal_distributed_errors():
    try: raise ValueError('recoverable')
    except ValueError: pass
''')
        self.assertEqual(result.returncode, 0)
        self.assertIn('NORMAL_CLEANUP', result.stdout)
        self.assertFalse(records)

    def test_system_exit_zero_unchanged(self):
        result, _ = self.run_child('''
from jztree.distributed import fatal_distributed_errors
with fatal_distributed_errors(): raise SystemExit(0)
''')
        self.assertEqual(result.returncode, 0)
        self.assertNotIn('FATAL', result.stderr)

    def test_reporting_error_still_exits(self):
        result, _ = self.run_child('''
from jztree.distributed import fatal_distributed_errors
with fatal_distributed_errors(failure_dir='/no/such/path'):
    raise ValueError('original error')
''')
        self.assertEqual(result.returncode, 1)
        self.assertIn('original error', result.stderr)

    def test_pytest_failures(self):
        cases = {
            'call': 'def test_bad(): raise ValueError("probe call")',
            'setup': 'import pytest\n@pytest.fixture\ndef bad(): raise ValueError("probe setup")\ndef test_bad(bad): pass',
            'teardown': 'import pytest\n@pytest.fixture\ndef bad():\n yield\n raise ValueError("probe teardown")\ndef test_bad(bad): pass',
            'collection': 'raise ValueError("probe collection")',
        }
        for stage, source in cases.items():
            with self.subTest(stage=stage):
                result, records = self.run_child('''
import pytest, atexit
atexit.register(lambda: print('UNWANTED_CLEANUP'))
raise SystemExit(pytest.main(['-p', 'failfast_plugin', '--distributed-fail-fast', '--junitxml=rank.xml', '-q', 'test_probe.py']))
''', {'test_probe.py':source})
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertNotIn('UNWANTED_CLEANUP', result.stdout)
                record = json.loads(next(iter(records.values())))
                self.assertIn('probe '+stage, record['message'])

    def test_pytest_default_and_success(self):
        for option, source, code in [([], 'def test_bad(): assert False', 1),
                                     (['--distributed-fail-fast'], 'def test_ok(): pass', 0),
                                     (['--distributed-fail-fast'], 'import pytest\n@pytest.mark.xfail\ndef test_expected(): assert False', 0)]:
            with self.subTest(option=option, source=source):
                result, records = self.run_child(f'''
import pytest, atexit
atexit.register(lambda: print('NORMAL_CLEANUP'))
raise SystemExit(pytest.main(['-p', 'failfast_plugin', '-q', 'test_probe.py'] + {option!r}))
''', {'test_probe.py':source})
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertIn('NORMAL_CLEANUP', result.stdout)
                self.assertFalse(records)

if __name__ == '__main__': unittest.main(verbosity=2)
