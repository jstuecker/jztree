import pytest
import jax
import jax.numpy as jnp
import jztree as jz

import importlib
has_jaxkd = (importlib.util.find_spec("jaxkd") is not None) and (importlib.util.find_spec("jaxkd_cuda") is not None)

@pytest.mark.shrink_in_quick(keep_index=1)
# The 3e7 case exceeds the memory budget on an 8 GiB GPU.
@pytest.mark.parametrize("npart", [int(1e5), int(1e6), int(3e6)])
def bench_knn_steps(jax_bench, pos):
    k = 16
    cfg = jz.config.KNNConfig()

    jb = jax_bench(jit_rounds=40, jit_warmup=10)

    posz, idz = jb.measure(fn_jit=jz.tree.zsort.jit, pos=pos, tag="zsort")[1]
    th = jb.measure(fn_jit=jz.tree.build_tree_hierarchy.jit, tag="tree",
                    partz=posz, cfg_tree=cfg.tree)[1]
    
    ilist = jb.measure(fn_jit=jz.knn._knn_dual_walk.jit, tag="treewalk",
                       th=th, k=k, alloc_fac_ilist=cfg.alloc_fac_ilist)[1]
    
    jb.measure(fn_jit=jz.knn._segment_sort.jit, tag="ilist_sort",
               spl=ilist.ispl, key=ilist.rad2, val=ilist.isrc)[1]

    rnn, inn = jb.measure(fn_jit=jz.knn._knn_leaf2leaf.jit, tag="leaf2leaf",
                          ilist=ilist, splT=th.splits_leaf_to_part(), xT=posz, k=k)[1]
    inverse = jnp.zeros_like(idz).at[idz].set(jnp.arange(len(idz)))
    def reorder(rnn, inn):
        return jax.tree.map(lambda x: x[inverse], (rnn, inn))
    jb.measure(fn_jit=jax.jit(reorder), tag="reorder", rnn=rnn, inn=inn)
    
    jb.measure(fn_jit=jz.knn.knn.jit, tag="total_z", part=posz, k=k, th=th)
    jb.measure(fn_jit=jz.knn.knn.jit, tag="total", part=pos, k=k)

@pytest.mark.shrink_in_quick(keep_index=1)
@pytest.mark.parametrize("npart", [int(1e5), int(1e6), int(3e6)])
@pytest.mark.parametrize("k", [4, 16, 32, 64])
def bench_knn_sort_ilist(jax_bench, pos, k):
    """A/B comparison: interaction lists sorted by distance (searches stop at the first far
    interaction) versus kept in insertion order (all interactions are checked)."""
    jb = jax_bench(jit_rounds=20, jit_warmup=20)  # longer warmup: laptop GPUs clock down while compiling

    posz, _ = jz.tree.zsort.jit(pos)
    for sort_ilist in (True, False):
        cfg = jz.config.KNNConfig(sort_ilist=sort_ilist)
        name = "sorted" if sort_ilist else "unsorted"
        th = jz.tree.build_tree_hierarchy.jit(posz, cfg_tree=cfg.tree)
        ilist = jb.measure(fn_jit=jz.knn._knn_dual_walk.jit, tag=f"treewalk_{name}",
                           th=th, k=k, alloc_fac_ilist=cfg.alloc_fac_ilist, sort_ilist=sort_ilist)[1]
        jb.measure(fn_jit=jz.knn._knn_leaf2leaf.jit, tag=f"leaf2leaf_{name}", ilist=ilist,
                   splT=th.splits_leaf_to_part(), xT=posz, k=k, sort_ilist=sort_ilist)
        jb.measure(fn_jit=jz.knn.knn.jit, tag=f"total_{name}", part=pos, k=k, cfg=cfg)

@pytest.mark.shrink_in_quick(keep_index=5)
@pytest.mark.parametrize("k", [2,8,12,23,32,64,128,220])
def bench_knn_k(jax_bench, pos, k):
    jb = jax_bench(jit_rounds=10, jit_warmup=5)

    jb.measure(fn_jit=jz.knn.knn.jit, part=pos, k=k)

@pytest.mark.shrink_in_quick(keep_index=2)
@pytest.mark.parametrize("N", [1e5,3e5,1e6,3e6,1e7])
def bench_knn_N(jax_bench, N):
    jb = jax_bench(jit_rounds=5, jit_loops=5, jit_warmup=1)

    pos = jax.random.uniform(jax.random.key(0), (int(N), 3), dtype=jnp.float32)

    jb.measure(fn_jit=jz.knn.knn.jit, part=pos, k=4, tag="jztree_k4")
    jb.measure(fn_jit=jz.knn.knn.jit, part=pos, k=16, tag="jztree_k16")

    if has_jaxkd:
        import jaxkd

        def f(pos, k):
            return jaxkd.build_and_query(pos, pos, k=k, cuda=True)
        f.jit = jax.jit(f, static_argnames=["k"])

        jb.measure(fn_jit=f.jit, pos=pos, k=4, tag="jaxkd_cuda_k4")
        jb.measure(fn_jit=f.jit, pos=pos, k=16, tag="jaxkd_cuda_k16")

@pytest.mark.shrink_in_quick(keep_index=1)
@pytest.mark.parametrize("query_frac", [0.2,1.0,5.0])
def bench_knn_query(jax_bench, query_frac):
    N = int(1e6)
    jb = jax_bench(jit_rounds=5, jit_loops=5, jit_warmup=1)

    cfg = jz.config.KNNConfig(alloc_fac_ilist=300.)

    pos = jax.random.uniform(jax.random.key(0), (int(N), 3), dtype=jnp.float32)
    posq = jax.random.uniform(jax.random.key(0), (int(N*query_frac), 3), dtype=jnp.float32)

    jb.measure(fn_jit=jz.knn.knn.jit, part=pos, part_query=posq, k=16, cfg=cfg, tag="equal_distr")

    posq = jax.random.uniform(
        jax.random.key(0), (int(N*query_frac), 3), dtype=jnp.float32, minval=0.3, maxval=0.8
    )
    jb.measure(fn_jit=jz.knn.knn.jit, part=pos, part_query=posq, k=16, cfg=cfg, tag="diff_distr")

def bench_knn_setup(jax_bench):
    N = 1e6
    jb = jax_bench(jit_rounds=5, jit_loops=5, jit_warmup=1)

    cfg = jz.config.KNNConfig()
    cfg.tree.regularization = None

    print("\nUniform:")
    with jz.stats.statistics() as st:
        pos = jax.random.uniform(jax.random.key(0), (int(N), 3), dtype=jnp.float32)
        jb.measure(fn_jit=jz.knn.knn.jit, part=pos, k=16, tag="uniform")
        st.print_suggestions(cfg)

    print("\nGaus:")
    with jz.stats.statistics() as st:
        pos = jax.random.normal(jax.random.key(0), (int(N), 3), dtype=jnp.float32)
        jb.measure(fn_jit=jz.knn.knn.jit, part=pos, k=16, tag="gaus")
        st.print_suggestions(cfg)

    print("\nGaus (regularized):")
    cfg.tree.regularization = jz.config.RegularizationConfig()
    with jz.stats.statistics() as st:
        pos = jax.random.normal(jax.random.key(0), (int(N), 3), dtype=jnp.float32)
        jb.measure(fn_jit=jz.knn.knn.jit, part=pos, k=16,  tag="gaus(reg)")
        st.print_suggestions(cfg)

@pytest.mark.parametrize("dim", [2,3])
def bench_knn_dtype_dim(jax_bench, dim):
    jb = jax_bench(jit_rounds=5, jit_loops=4, jit_warmup=1)

    N = int(1e6)
    k = 16

    pos = jax.random.uniform(jax.random.key(0), (N,dim))
    jb.measure(fn_jit=jz.knn.knn.jit, part=pos, k=16, tag="float")

    with jax.enable_x64():
        pos = jax.random.uniform(jax.random.key(0), (N,dim), dtype=jnp.float64)
        jb.measure(fn_jit=jz.knn.knn.jit, part=pos, k=16, tag="double")


def density_dispersion(moments):
    rho = moments[:, 0]
    mean = moments[:, 1:4] / rho[:, None]
    variance = moments[:, 4] / rho - (mean*mean).sum(axis=1)
    return jnp.stack((rho, jnp.maximum(variance, 0)), axis=1)


def density_dispersion_reference(part, fields, k=64, mode='gather'):
    """Explicit-neighbour reference using five mass-weighted velocity moments."""
    rad, ids = jz.knn.knn(part, k=k)
    h = rad[:, -1:]
    q = rad / h
    shape = jnp.where(q < .5, 1-6*q*q+6*q*q*q, 2*(1-q)**3)
    w = jnp.where(q < 1., shape, 0.) * (8/jnp.pi) / h**3
    if mode == 'gather':
        moments = (w[..., None] * fields[ids]).sum(axis=1)
    else:
        moments = jnp.zeros_like(fields).at[ids.reshape(-1)].add(
            (w[..., None]*fields[:, None]).reshape(-1, fields.shape[1]))
    return density_dispersion(moments)


def density_dispersion_cuda(part, fields, k=64, mode='gather'):
    from jztree.neighbour_reductions import PolynomialKDE
    return density_dispersion(jz.knn.knn_reduction(part, k=k,
        reduction_type=PolynomialKDE(mode=mode), **{'query_fields' if mode == 'scatter' else 'source_fields': fields}))


@pytest.mark.skip_in_quick
@pytest.mark.parametrize('mode', ['gather', 'scatter'])
def bench_knn_reduction(jax_bench, mode):
    npart = 1_000_000
    pos = jax.random.uniform(jax.random.key(13), (npart, 3), dtype=jnp.float32)
    vel = jax.random.normal(jax.random.key(14), (npart, 3), dtype=jnp.float32)
    fields = jnp.concatenate((jnp.ones((npart, 1)), vel, (vel*vel).sum(axis=1, keepdims=True)), axis=1) / npart
    jb = jax_bench(jit_rounds=20, jit_warmup=3)
    for tag, fn in [('jax_neighbours', density_dispersion_reference), ('cuda_reduction', density_dispersion_cuda)]:
        jb.measure(fn_jit=jax.jit(fn, static_argnames=('k', 'mode')),
                   part=pos, fields=fields, k=64, mode=mode, tag=tag)


@pytest.mark.shrink_in_quick(keep_index=1)
@pytest.mark.parametrize("k", [16, 32, 64])
def bench_query_ball(jax_bench, pos, k):
    """Radius queries with a radius enclosing ~k neighbours on average (uniform positions)."""
    from jztree.neighbour_reductions import GaussianKDE
    radius = float((3*k / (4*jnp.pi*len(pos)))**(1/3))
    jb = jax_bench(jit_rounds=20, jit_warmup=10)
    jb.measure(fn_jit=jz.knn.query_ball.jit, part=pos, radius=radius,
               cfg=jz.config.QueryBallConfig(alloc_fac_neighbours=4.*k), tag="lists")
    jb.measure(fn_jit=jz.knn.query_ball_reduction.jit, part=pos, radius=radius,
               reduction_type=GaussianKDE(), tag="gaussian_kde")
