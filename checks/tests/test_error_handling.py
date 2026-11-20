"""Runtime checks (jztree.checks) on a single device: messages, ordering and automatic fixes."""
import dataclasses
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import io_callback

import jztree as jz
from jztree.checks import raise_if, check_info, apply_fix, set_skip_checks
from jztree.config import KNNConfig, FofConfig, TreeConfig
from jztree.config_utils import config_dataclass, static_field

on_gpu = jax.default_backend() == "gpu"

@config_dataclass(slots=True)
class ToyConfig:
    alloc_fac: float = static_field(default=1.0)
    tree: TreeConfig = dataclasses.field(default_factory=TreeConfig)

def toy(n, cfg):
    """A computation whose allocation (10*alloc_fac) must hold n elements."""
    have = int(10 * cfg.alloc_fac)
    tok = raise_if(n > have, "Toy allocation too small (need: {need}, have: {have})",
                   need=n, have=have, fix="alloc_fac")
    return jnp.sum(jnp.arange(have) < n).astype(jnp.int32) + tok
toy_jit = jax.jit(toy)

def test_message_and_info():
    with pytest.raises(RuntimeError) as err:
        toy_jit(jnp.int32(25), ToyConfig()).block_until_ready()
    text = str(err.value)
    assert "Toy allocation too small (need: 25, have: 10)" in text
    assert "Fix: increase alloc_fac by a factor >= 2.5" in text
    assert "in test_message_and_info" in text  # trace-time call chain

    info = check_info(err.value)
    assert info.values == {"need": 25, "have": 10}
    assert info.fix == "alloc_fac" and info.ratio == pytest.approx(2.5)
    assert info.rank is None and "test_error_handling.py:" in info.callsite
    assert info.suggest_fixes(margin=0.1) == {"alloc_fac": pytest.approx(2.75)}
    assert check_info(RuntimeError("unrelated")) is None

def test_cpu_handler():
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        with pytest.raises(RuntimeError, match=r"need: 25, have: 10"):
            toy_jit(jnp.int32(25), ToyConfig()).block_until_ready()
        assert int(toy_jit(jnp.int32(5), ToyConfig())) == 5

def test_dependent_operations_do_not_run():
    calls = []
    def marker(tok, i):
        calls.append(int(i))
        return np.int32(0)

    @jax.jit
    def loop(fail_at):
        def body(i, acc):
            tok = raise_if(i >= fail_at, "fail at {i}", i=i)
            # unordered: an ordered callback would keep the failed token until exit
            return acc + io_callback(marker, jax.ShapeDtypeStruct((), jnp.int32), tok, i)
        return jax.lax.fori_loop(0, 10, body, jnp.int32(0))

    with pytest.raises(RuntimeError, match="fail at 5"):
        loop(jnp.int32(5)).block_until_ready()
    assert calls == [0, 1, 2, 3, 4]

    # The device stays usable; a successful run also replaces JAX's failed effect token, which
    # would otherwise be reported again at exit
    calls.clear()
    loop(jnp.int32(100)).block_until_ready()
    assert calls == list(range(10))

@config_dataclass(slots=True)
class TwoTrees:
    a: TreeConfig = dataclasses.field(default_factory=TreeConfig)
    b: TreeConfig = dataclasses.field(default_factory=TreeConfig)

def test_apply_fix():
    with pytest.raises(RuntimeError) as err:
        toy_jit(jnp.int32(25), ToyConfig(alloc_fac=1.0)).block_until_ready()
    new = apply_fix(ToyConfig(alloc_fac=1.0), err.value, margin=0.1, verbose=False)
    assert new.alloc_fac == pytest.approx(2.75)
    toy_jit(jnp.int32(25), new).block_until_ready()
    with pytest.raises(ValueError, match="has no such fields"):
        apply_fix(KNNConfig(), err.value)

    # Fields are found by name in nested configs (e.g. the tree config of kNN and FoF);
    # ambiguous names are not guessed
    with pytest.raises(RuntimeError) as err:
        jax.jit(lambda n: raise_if(n > 10, "nodes (need: {need}, have: {have})",
                                   need=n, have=10, fix="alloc_fac_nodes"))(jnp.int32(20)).block_until_ready()
    for cfg in (KNNConfig(), FofConfig(), TreeConfig()):
        new = apply_fix(cfg, err.value, margin=0., verbose=False)
        old_tree, new_tree = (cfg, new) if isinstance(cfg, TreeConfig) else (cfg.tree, new.tree)
        assert new_tree.alloc_fac_nodes == pytest.approx(2 * old_tree.alloc_fac_nodes)
    with pytest.raises(ValueError, match="has 2 such fields"):
        apply_fix(TwoTrees(), err.value)

    # Checks without a fix target, and other errors
    with pytest.raises(RuntimeError) as err:
        jax.jit(lambda n: raise_if(n > 1, "no fix {n}", n=n))(jnp.int32(2)).block_until_ready()
    with pytest.raises(ValueError, match="no automatic fix"):
        apply_fix(KNNConfig(), err.value)
    with pytest.raises(KeyError):  # not a check: raised again unchanged
        apply_fix(KNNConfig(), KeyError("other"))

def test_padding_fix():
    with pytest.raises(RuntimeError) as err:
        jax.jit(lambda n: raise_if(n > 100, "particles (need: {need}, have: {have})",
                                   need=n, have=100, fix="padding"))(jnp.int32(150)).block_until_ready()
    assert "pad the input particles more, or set extra_pad_fac" in str(err.value)
    assert check_info(err.value).suggest_fixes(margin=0.) == {"padding": pytest.approx(1.5)}

    # Without internal padding, the user is told what to do
    for cfg in (KNNConfig(), FofConfig(), TreeConfig()):
        with pytest.raises(ValueError, match="length >= 165 per rank, or set extra_pad_fac"):
            apply_fix(cfg, err.value, margin=0.1)
    # With internal padding, the array length (1 + extra_pad_fac) grows by the factor
    new = apply_fix(KNNConfig(extra_pad_fac=0.2), err.value, margin=0., verbose=False)
    assert new.extra_pad_fac == pytest.approx(1.2 * 1.5 - 1)

def test_vector_predicate_and_vmap():
    """Any true element fails the check, also per batch element under vmap."""
    def check(p, n):
        return jnp.zeros(3, jnp.int32) + raise_if(p, "vector check (n: {n})", n=n)

    with pytest.raises(RuntimeError, match=r"vector check \(n: 7\)"):
        jax.jit(check)(jnp.array([False, True, False]), jnp.int32(7)).block_until_ready()

    batched = jax.jit(jax.vmap(lambda p, n: check(p, n)))
    ns = jnp.arange(3, dtype=jnp.int32)
    batched(jnp.zeros(3, bool), ns).block_until_ready()  # nothing fails
    # (on CPU, calling the compiled function again raises a ValueError)
    with pytest.raises((RuntimeError, ValueError), match=r"vector check \(n: 1\)"):
        batched(jnp.array([False, True, False]), ns).block_until_ready()

def test_run_with_fixes():
    calls = []
    def f(cfg):
        calls.append(cfg.alloc_fac)
        return toy_jit(jnp.int32(25), cfg)
    out, cfg = jz.run_with_fixes(f, ToyConfig(alloc_fac=0.5), verbose=False)
    assert int(out) == 25 and cfg.alloc_fac >= 2.5 and len(calls) == 2  # 10*alloc_fac >= 25

    # The first attempt may run an already compiled function (on CPU, JAX then raises a ValueError)
    cfg = ToyConfig(alloc_fac=1.5)
    toy_jit(jnp.int32(5), cfg)
    out, cfg = jz.run_with_fixes(lambda c: toy_jit(jnp.int32(25), c), cfg, verbose=False)
    assert int(out) == 25
    with pytest.raises(ValueError, match="unrelated"):  # other errors are not swallowed
        jz.run_with_fixes(lambda c: (_ for _ in ()).throw(ValueError("unrelated")), cfg)

def test_skip_checks_and_static_predicates():
    set_skip_checks(True)
    jax.clear_caches()
    try:
        toy_jit(jnp.int32(25), ToyConfig()).block_until_ready()  # no error
    finally:
        set_skip_checks(False)
        jax.clear_caches()

    # A predicate known to be False at trace time (e.g. static sizes) costs nothing at runtime
    hlo = jax.jit(lambda x: x + raise_if(False, "never")).lower(jnp.int32(1)).as_text()
    assert "RuntimeCheck" not in hlo
    hlo = jax.jit(lambda x: x + raise_if(x > 1, "maybe")).lower(jnp.int32(1)).as_text()
    assert "RuntimeCheck" in hlo

@pytest.mark.skipif(not on_gpu, reason="kNN and FoF need a GPU")
def test_knn_fof_from_tiny_allocations():
    """From tiny allocations, only (fixable) checks may fail, never a kernel, until the results
    match the defaults. Kernels may run inside CUDA graphs, where an error would leave the
    compiled program unusable for later calls."""
    x = jax.random.uniform(jax.random.key(0), (20000, 3))
    cfg = KNNConfig(alloc_fac_ilist=0.001)
    cfg.tree.alloc_fac_nodes = 0.3
    (rnn, inn), _ = jz.run_with_fixes(lambda c: jz.knn.knn.jit(x, 4, cfg=c), cfg, verbose=False)
    assert jnp.all(inn == jz.knn.knn.jit(x, 4)[1])

    rlink = 0.5 * 20000 ** (-1/3)
    cfg = FofConfig(alloc_fac_ilist=0.001)
    cfg.tree.alloc_fac_nodes = 0.3
    (_, igroup), _ = jz.run_with_fixes(
        lambda c: jz.fof.fof_labels.jit(x, rlink=rlink, cfg=c), cfg, verbose=False
    )
    assert jnp.all(igroup == jz.fof.fof_labels.jit(x, rlink=rlink)[1])
