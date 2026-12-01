"""Run selected documentation examples from the checkout using its installed backend."""
import argparse
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('example', choices=['kde', 'multi-gpu-kde', 'reductions', 'quickstart-timings'])
parser.add_argument('--jax-fixes', action='store_true', help='Apply opt-in JAX communication workarounds before initialization')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
import jztree as jz
if args.jax_fixes:
    from jztree.jax_compat import fix_jax_environment
    fix_jax_environment()
import jax
import jaxlib
import numpy as np
import jax.numpy as jnp
import time

print('revision:', subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip())
print('package:', jz.__file__)
print('JAX:', jax.__version__, 'jaxlib:', jaxlib.__version__, 'NumPy:', np.__version__)
print('devices:', jax.devices())
if not any(d.platform == 'gpu' for d in jax.devices()):
    raise RuntimeError('These examples require a CUDA GPU')


def blocks(page, section=None):
    text = (root / 'docs' / page).read_text()
    if section:
        text = text.split('## ' + section + '\n', 1)[1].split('\n## ', 1)[0]
    return re.findall(r'```python\n(.*?)```', text, re.S)


def run(block):
    exec(compile(block, '<documentation example>', 'exec'), globals())


if args.example == 'kde':
    for block in blocks('kde.md'):
        run(block)
    jax.block_until_ready((rho, rho_adaptive, rho_query, rho_source, rho_gaussian, fields, loss, grad_pos, grad_mass))
    for name in ('rho', 'rho_adaptive', 'rho_query', 'rho_source', 'rho_gaussian', 'fields', 'loss', 'grad_pos', 'grad_mass'):
        value = np.asarray(globals()[name])
        assert np.isfinite(value).all(), name
        print(name, value.shape, 'finite')
elif args.example == 'multi-gpu-kde':
    for block in blocks('multi_gpu_guide.md', 'Distributed KDE'):
        run(block)
    valid = np.arange(part.pos.shape[-2])[None, :] < np.asarray(part.num)[:, None]
    assert np.isfinite(np.asarray(adaptive)[valid]).all()
    assert np.isfinite(np.asarray(fixed)[valid]).all()
    print('Valid density rows are finite; devices:', jax.device_count())
elif args.example == 'reductions':
    run(blocks('custom_knn_reductions.md', 'Start with a JAX reference')[0])
    from jztree.neighbour_reductions import GaussianKDE
    for mode in ('gather', 'scatter'):
        value = jz.knn.knn_reduction.jit(pos, k=128, reduction_type=GaussianKDE(mode=mode))
        np.testing.assert_allclose(value, reference_jit(pos, mode=mode), rtol=5e-5)
    run(blocks('custom_knn_reductions.md', 'Compare memory and runtime')[0])
    print('Memory is compiled-executable peak memory, not observed physical GPU peak.')
else:
    for block in blocks('quickstart.md'):
        if any(marker in block for marker in ('def myneighbours(', 'from scipy.spatial import KDTree', 'import hfof')):
            run(block)
print('Completed', args.example)
