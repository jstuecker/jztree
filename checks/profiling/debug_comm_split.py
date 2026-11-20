"""Diagnostic: where do reductions with internal padding lose contributions on many ranks?"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
import numpy as np, jax, jax.numpy as jnp
import jztree as jz
import test_distr_knn as T
from jztree import knn
from jztree.config import KNNConfig, QueryBallConfig
from jztree.data import squeeze_any
from jztree.neighbour_reductions import GaussianKDE

def run(kind, mode, p, q, cfg):
    fields = p.pos[..., :1] if mode == "gather" else q.pos[..., :1]
    kw = {"source_fields": fields} if mode == "gather" else {"query_fields": fields}
    if kind == "knn":
        return knn.knn_reduction.smap(T.mesh, jit=True)(p, 17, GaussianKDE(mode=mode), part_query=q, cfg=cfg, **kw)
    radius = jnp.full(q.pos.shape[:2], .06, q.pos.dtype)
    return knn.query_ball_reduction.smap(T.mesh, jit=True)(p, radius, GaussianKDE(mode=mode), part_query=q, cfg=cfg, **kw)

def test_debug_comm_split():
    nd = jax.device_count()
    ref_part, ref_query = T._generous()
    part, query = T._particles(T.NPAD_SMALL)
    def cfg_of(kind, nodes, parts, pad):
        return (KNNConfig if kind == "knn" else QueryBallConfig)(extra_pad_fac=pad, alloc_fac_comm_nodes=nodes, alloc_fac_comm_particles=parts)
    cases = {"A_default_pad.001": (1.5, 1.25, 0.001), "D_both16_pad.001": (2.*nd, 2.*nd, 0.001),
             "H_default_pad.3": (1.5, 1.25, 0.3), "E_both16_pad1.0": (2.*nd, 2.*nd, 1.0)}
    for kind, mode in (("ball", "scatter"), ("knn", "scatter"), ("ball", "gather")):
        ref = run(kind, mode, ref_part, ref_query, cfg_of(kind, 2.*nd, 2.*nd, None))
        recv_ref = ref_part if mode == "scatter" else ref_query
        refv = T._fetch(squeeze_any(ref, ref.shape[1], recv_ref.num, recv_ref.num_total))
        recv = part if mode == "scatter" else query
        for name, (n, p, pad) in cases.items():
            rec = {"kind": kind, "mode": mode, "case": name, "ndev": nd}
            try:
                res, fixed = jz.run_with_fixes(lambda c: run(kind, mode, part, query, c), cfg_of(kind, n, p, pad), verbose=False)
                v = T._fetch(squeeze_any(res, res.shape[1], recv.num, recv.num_total))
                bad = ~np.isclose(v, refv, rtol=2e-4, atol=1e-3)
                rec.update(ok=not bool(bad.any()), nbad=int(bad.sum()), nnan=int(np.isnan(v).sum()),
                           n_zero_vs_ref=int(((v == 0) & (refv != 0)).sum()),
                           final=dict(pad=fixed.extra_pad_fac, nodes=fixed.alloc_fac_comm_nodes, parts=fixed.alloc_fac_comm_particles))
            except Exception as e:
                rec["error"] = type(e).__name__ + str(e)[:200]
            if jax.process_index() == 0:
                print("DEBUGCOMM " + json.dumps(rec), flush=True)
