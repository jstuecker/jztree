"""Diagnostic: which comm buffer breaks knn_reduction with internal padding on many ranks?"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
import numpy as np, jax, jax.numpy as jnp
import test_distr_knn as T
from jztree import knn
from jztree.config import KNNConfig
from jztree.data import squeeze_any
from jztree.neighbour_reductions import GaussianKDE

def run(p, q, cfg, mode="gather"):
    fields = p.pos[..., :1] if mode == "gather" else q.pos[..., :1]
    kw = {"source_fields": fields} if mode == "gather" else {"query_fields": fields}
    return knn.knn_reduction.smap(T.mesh, jit=True)(p, 17, GaussianKDE(mode=mode), part_query=q, cfg=cfg, **kw)

def test_debug_comm_split():
    nd = jax.device_count()
    ref_part, ref_query = T._generous()
    part, query = T._particles(T.NPAD_SMALL)
    out = []
    def cfg_of(nodes, parts, pad, nfac=None):
        c = KNNConfig(extra_pad_fac=pad, alloc_fac_comm_nodes=nodes, alloc_fac_comm_particles=parts)
        if nfac: c.tree.alloc_fac_nodes = nfac
        return c
    ref = run(ref_part, ref_query, cfg_of(2.*nd, 2.*nd, None))
    refv = T._fetch(squeeze_any(ref, ref.shape[1], ref_query.num, ref_query.num_total))
    cases = {
      "A_default": (1.5, 1.25, 0.001, None),
      "B_nodes16_parts1.25": (2.*nd, 1.25, 0.001, None),
      "C_nodes1.5_parts16": (1.5, 2.*nd, 0.001, None),
      "D_both16": (2.*nd, 2.*nd, 0.001, None),
      "E_both16_pad1.0": (2.*nd, 2.*nd, 1.0, None),
      "F_oldstyle_nfac16_comm1": (1.0, 1.0, 0.001, 2.*nd),
      "G_both2": (2., 2., 0.001, None),
    }
    for name, (n, p, pad, nfac) in cases.items():
        rec = {"case": name, "ndev": nd}
        try:
            res, fixed = __import__("jztree").run_with_fixes(lambda c: run(part, query, c), cfg_of(n, p, pad, nfac), verbose=False)
            v = T._fetch(squeeze_any(res, res.shape[1], query.num, query.num_total))
            bad = ~np.isclose(v, refv, rtol=2e-4, atol=1e-3, equal_nan=False)
            rec.update(ok=not bool(bad.any()), nbad=int(bad.sum()), nnan=int(np.isnan(v).sum()), nnan_ref=int(np.isnan(refv).sum()),
                       final=dict(pad=fixed.extra_pad_fac, nodes=fixed.alloc_fac_comm_nodes, parts=fixed.alloc_fac_comm_particles, nfac=fixed.tree.alloc_fac_nodes))
        except Exception as e:
            rec["error"] = type(e).__name__ + str(e)[:200]
        if jax.process_index() == 0:
            print("DEBUGCOMM " + json.dumps(rec), flush=True)
