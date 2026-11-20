from jztree.jax_ext import jitable
from typing import Literal
from dataclasses import replace
import numpy as np
from typing import Any, Callable, Tuple, NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from .config import KNNConfig
from .data import KnnNodeData, InteractionList, PosId, TreeHierarchy, RankIdx
from .data import Pos, RankIdx, get_pos, get_num, get_num_total, pad_particles_by_fraction
from .tree import grouped_dense_interaction_list, zsort_and_tree_multi_type
from .tree import distr_grouped_dense_interaction_list, simplify_interaction_list, zsort_and_tree
from .tools import masked_inverse
from .jax_ext import pcast_vma, pcast_like, tree_map_by_len
from .checks import raise_if
from .comm import get_rank_info, in_shard_map_context, all_to_all_request_children, all_to_all_with_irank
from .stats import stats_callback, AllocStats, InteractionStats

from jztree_cuda import ffi_knn
jax.ffi.register_ffi_target("KnnLeaf2Leaf", ffi_knn.KnnLeaf2Leaf(), platform="CUDA")
jax.ffi.register_ffi_target("KnnNode2NodeCount", ffi_knn.KnnNode2NodeCount(), platform="CUDA")
jax.ffi.register_ffi_target("KnnNode2NodeInsert", ffi_knn.KnnNode2NodeInsert(), platform="CUDA")
jax.ffi.register_ffi_target("SegmentSort", ffi_knn.SegmentSort(), platform="CUDA")

# ------------------------------------------------------------------------------------------------ #
#                                             FFI Calls                                            #
# ------------------------------------------------------------------------------------------------ #

@jitable(static_argnames=('k', 'boxsize', 'return_rad', 'return_idx', 'kth_only', 'sort_ilist'))
def _knn_leaf2leaf(ilist: InteractionList, splT, xT, splQ=None, xQ=None, k=32, boxsize=0.,
                   return_rad=True, return_idx=True, kth_only=False, sort_ilist=True):
    """Finds the k nearest neighbors of xfind in the z-sorted positions xzsort

    sort_ilist must match the setting used to build the interaction list: if it is sorted by
    distance, the search stops at the first interaction beyond the current kth radius.
    """
    if xQ is None: xQ = xT
    if splQ is None: splQ = splT

    assert ilist.rad2.shape == ilist.isrc.shape, "rilist must have the same shape as ilist"

    assert xT.dtype == xQ.dtype
    assert xT.shape[-1] == xQ.shape[-1]
    ilist_ispl = jnp.asarray(ilist.ispl, dtype=jnp.int32)
    ilist_isrc = jnp.asarray(ilist.isrc, dtype=jnp.int32)
    splT = jnp.asarray(splT, dtype=jnp.int32)
    splQ = jnp.asarray(splQ, dtype=jnp.int32)
    assert len(ilist.ispl) == len(splQ)

    dtype = xT.dtype

    if k > 32:
        # RminInfo contains a distance and int, padded to the distance alignment.
        tmp_buf = jax.ShapeDtypeStruct((xQ.shape[0], 2 * dtype.itemsize), jnp.uint8)
    else:
        tmp_buf = jax.ShapeDtypeStruct((), jnp.uint4)

    shape = (xQ.shape[0],) if kth_only else (xQ.shape[0], k)
    outputs = (
        jax.ShapeDtypeStruct(shape if return_rad else (0,), xT.dtype),
        jax.ShapeDtypeStruct(shape if return_idx else (0,), jnp.int32),
        tmp_buf
    )

    rnn, inn = jax.ffi.ffi_call("KnnLeaf2Leaf", outputs)(
        ilist_ispl, ilist_isrc, ilist.rad2, splT, xT, splQ, xQ,
        boxsize=np.float32(boxsize), k=np.int32(k), kth_only=kth_only, sort_ilist=sort_ilist
    )[0:2]
    return rnn, inn

@jitable(static_argnames=('k', 'boxsize', 'sort_ilist'))
def _knn_node2node_ilist(
        ilist: InteractionList,
        spl_parent: jax.Array,
        node_data: KnnNodeData,
        k: int = 32,
        boxsize: float = 0.,
        sort_ilist: bool = True) -> InteractionList:
    boxsize = 0. if boxsize is None else boxsize

    dtype = node_data.bounds.dtype
    assert dtype in (jnp.float32, jnp.float64)

    assert ilist.ispl.shape[0] == spl_parent.shape[0], "Should both correspond to no. of nodes+1"
    assert ilist.isrc.shape == ilist.rad2.shape, "node_ilist and node_ir2list must have the same shape"
    assert ilist.size() < 2**31, f"Ilist allocation is in overflow danger {ilist.size()/2**31}"
    ilist_ispl = jnp.asarray(ilist.ispl, dtype=jnp.int32)
    ilist_isrc = jnp.asarray(ilist.isrc, dtype=jnp.int32)
    spl_parent = jnp.asarray(spl_parent, dtype=jnp.int32)
    nodes_npart = jnp.asarray(node_data.npart, dtype=jnp.int32)

    size = len(node_data.bounds)

    # Two kernels: count the interactions per node, then insert them at the offsets of a prefix
    # sum in JAX. The allocation is checked in between, so no kernel can run out of space.
    dim = np.int32(node_data.bounds.shape[-1] // 2)
    radii, counts = jax.ffi.ffi_call("KnnNode2NodeCount", (
        jax.ShapeDtypeStruct((size,), jnp.float32), # radii buffer (temporary)
        jax.ShapeDtypeStruct((size+1,), jnp.int32), # interactions per node (shifted by one)
    ))(
        ilist_ispl, ilist_isrc, ilist.rad2, spl_parent, node_data.bounds, nodes_npart,
        k=np.int32(k), blocksize_fill=np.uint64(32), boxsize=np.float32(boxsize),
        sort_ilist=sort_ilist, dim=dim
    )
    # Mark as varying per process if input is varying
    radii, counts = jax.tree.map(lambda x: pcast_like(x, spl_parent), (radii, counts))
    ispl = jnp.cumsum(counts, dtype=jnp.int32)

    ispl = ispl + raise_if(ispl[-1] > ilist.size(),
        "The interaction list allocation is too small (need: {need}, have: {have})",
        need=ispl[-1], have=ilist.size(), fix="alloc_fac_ilist"
    )
    il, ilr2 = jax.ffi.ffi_call("KnnNode2NodeInsert", (
        jax.ShapeDtypeStruct((ilist.size(),), jnp.int32), # ilist
        jax.ShapeDtypeStruct((ilist.size(),), jnp.float32) # ilist radii
    ))(
        ilist_ispl, ilist_isrc, ilist.rad2, spl_parent, node_data.bounds, radii, ispl,
        blocksize_fill=np.uint64(32), blocksize_sort=np.uint64(64),
        boxsize=np.float32(boxsize), sort_ilist=sort_ilist, dim=dim
    )
    il, ilr2 = jax.tree.map(lambda x: pcast_like(x, spl_parent), (il, ilr2))

    stats_callback("allocation", AllocStats.record_filled_interactions, ispl[-1], il.size)
    stats_callback(
        "interaction", InteractionStats.record_largest_interaction, jnp.max(ispl[1:] - ispl[:-1])
    )

    return InteractionList(ispl, il, rad2=ilr2)

@jitable(static_argnames=('smem_size',))
def _segment_sort(spl, key, val, smem_size=512):
    """Sorts key/val pairs within segments defined by isplit"""
    assert key.dtype == jnp.float32
    assert key.shape == val.shape
    assert spl.ndim == 1
    assert smem_size >= 64
    spl = jnp.asarray(spl, dtype=jnp.int32)
    val = jnp.asarray(val, dtype=jnp.int32)

    out_type = (jax.ShapeDtypeStruct(key.shape, key.dtype), jax.ShapeDtypeStruct(val.shape, val.dtype))
    key_sorted, val_sorted = jax.ffi.ffi_call("SegmentSort", out_type)(
        spl, key, val, smem_size=np.uint64(smem_size)
    )
    return key_sorted, val_sorted

# ------------------------------------------------------------------------------------------------ #
#                                          Dual Tree Walk                                          #
# ------------------------------------------------------------------------------------------------ #

def _neighbour_dual_walk(th: TreeHierarchy, get_node_data: Callable, filter_nodes: Callable,
                         alloc_fac_ilist: float, return_counts: bool = False,
                         store_distances: bool = True):
    """Dual tree walk shared by kNN and radius queries.

    get_node_data(level) returns the per-node payload that is exchanged between devices and
    filter_nodes(ilist, parent_spl, node_data) builds the next level's interaction list.
    """
    rank, ndev, axis_name = get_rank_info()
    in_smap = in_shard_map_context()

    nlevels = th.num_planes()
    size = th.size()

    # initialize top-level interaction list
    if in_smap:
        spl, ilist, nsup = distr_grouped_dense_interaction_list(
            th.num(nlevels-1), size, size_ilist=int(th.size_leaves*alloc_fac_ilist)
        )
    else:
        spl, ilist, nsup = grouped_dense_interaction_list(
            th.lvl.num(nlevels-1), int(th.size_leaves*alloc_fac_ilist), ngroup=32, size_super=size
        )
    if store_distances:
        ilist.rad2 = pcast_like(jnp.zeros(ilist.isrc.shape, dtype=jnp.float32), ilist.isrc)
    
    # include splitting points for top-level nodes
    spl_n2n = th.ispl_n2n.append(spl, nsup+1, fill_value=spl[-1], resize=True)
    spl_n2n.ispl = spl_n2n.ispl + raise_if(spl_n2n.nfilled() > spl_n2n.size(),
        "No space for top-level splits (need: {need}, have: {have})",
        need=spl_n2n.nfilled(), have=spl_n2n.size(), fix="alloc_fac_nodes"
    )

    def handle_level(i, carry):
        ilist, counts = carry
        level = nlevels - i - 1
        
        parent_spl = spl_n2n.get(level+1, size+1)

        node_data = get_node_data(level)

        if in_smap:
            # Request the remote node data that we need to interact with
            (node_data, ids), parent_spl, dev_spl = all_to_all_request_children(
                ilist.dev_spl, ilist.ids, parent_spl, (node_data, jnp.arange(size, dtype=jnp.int32)),
                axis_name=axis_name, fix_parent="alloc_fac_nodes", fix_child="alloc_fac_nodes"
            )
            stats_callback("allocation", AllocStats.record_filled_nodes_interaction, dev_spl[-1], size)

        ilist = filter_nodes(ilist, parent_spl, node_data)

        if in_smap:
            # simplify interaction list to remove unused remotes
            ilist = replace(ilist, ids=ids, dev_spl=dev_spl)
            ilist = simplify_interaction_list(ilist)
        
        return ilist, counts.at[level].set(ilist.ispl[-1])

    # Interaction counts vary between devices, including the initial loop carry.
    counts = pcast_like(jnp.zeros(nlevels, dtype=jnp.int32), th.lvl.data)
    ilist, counts = jax.lax.fori_loop(0, nlevels, handle_level,
        (ilist, counts), unroll=True)
    return (ilist, counts) if return_counts else ilist

@jitable(static_argnames=('k', 'boxsize', 'alloc_fac_ilist', 'return_counts', 'sort_ilist'), smap={'in_specs': (P(-1), None, None, None, None, None), 'static_argnames': ('k', 'boxsize', 'alloc_fac_ilist', 'return_counts', 'sort_ilist')})
def _knn_dual_walk(th: TreeHierarchy, k: int, boxsize: float | None = None,
                   alloc_fac_ilist: float = 32., return_counts: bool = False,
                   sort_ilist: bool = True) -> InteractionList | tuple[InteractionList, jax.Array]:
    def get_node_data(level):
        return KnnNodeData(bounds=th.bounds.get(level, th.size()),
                           npart=th.npart(level, size=th.size(), ptype=0))

    def filter_nodes(ilist, parent_spl, node_data):
        return _knn_node2node_ilist(ilist, parent_spl, node_data, k=k, boxsize=boxsize,
                                    sort_ilist=sort_ilist)

    return _neighbour_dual_walk(th, get_node_data, filter_nodes, alloc_fac_ilist, return_counts)


class _NeighbourSearch(NamedTuple):
    """Particles in tree order and the leaf interaction list of a neighbour search."""
    source: Any              # source particles, including those requested from other devices
    query: Any               # query particles in tree order
    source_origin: RankIdx   # origin (rank, index) of each source particle
    query_origin: RankIdx    # origin of each query particle
    query_count: Any         # number of valid queries in input order on this device
    origin_counts: Any       # number of local source particles on every device
    ilist: InteractionList
    source_splits: Any       # leaf -> particle splits of the sources
    query_splits: Any        # leaf -> particle splits of the queries
    local_origin: RankIdx    # origin of the local sources (before the exchange)
    query_size: int | None   # input length of the queries if they were padded internally


def _prepare_neighbour_search(part, part_query, th, cfg, output_order, build_ilist):
    """Sort particles, build the tree and the leaf interaction list, and fetch source data.

    build_ilist(th, query_particles) returns the leaf interaction list. With cfg.extra_pad_fac,
    multi-GPU inputs are padded internally (see _restore_query_order for the outputs).
    """
    rank, ndev, axis_name = get_rank_info()
    in_smap = in_shard_map_context()

    # Optional internal padding (only needed for exchanging particles between ranks)
    extra_pad = in_smap and th is None and cfg.extra_pad_fac is not None
    query_size = len(get_pos(part if part_query is None else part_query)) if extra_pad else None
    if extra_pad:
        part = pad_particles_by_fraction(part, cfg.extra_pad_fac)
        if part_query is not None:
            part_query = pad_particles_by_fraction(part_query, cfg.extra_pad_fac)

    def init_origin(part):
        size = len(get_pos(part))
        ridx = RankIdx(
            rank = jnp.full(size, rank, dtype=jnp.int32) if in_smap else None,
            idx = jnp.arange(size, dtype=jnp.int32)
        )
        return ridx, get_num(part, default_to_length=not in_smap)

    origin, num_origin = init_origin(part)

    # Reorder particles, build tree and keep track of the original task and index of each particle
    if th is not None:
        assert part_query is None, "Querying with pre-sorted particles is not supported yet"
        partz = partz_q = part
        origin_q, num_origin_q = origin, num_origin
    elif part_query is None:
        partz, origin, th = zsort_and_tree(part, cfg.tree, data=origin)
        partz_q, origin_q, num_origin_q = partz, origin, num_origin
    else:
        origin_q, num_origin_q = init_origin(part_query)
        (partz, partz_q), (origin, origin_q), th = zsort_and_tree_multi_type(
            (part, part_query), cfg_tree=cfg.tree, data=(origin, origin_q)
        )

    if output_order == "z": # overwrite origin with the z-order location
        origin, num_origin = init_origin(partz)
        origin_q, num_origin_q = init_origin(partz_q)

    origin_cts = jax.lax.all_gather(num_origin, axis_name=axis_name)

    # Build Leaf-leaf interaction list through dual tree walk
    ilist = build_ilist(th, partz_q)

    # Request particle data for interactions
    spl = th.splits_leaf_to_part(ptype=0)
    if in_smap:
        (partz_req, origin_req), spl, dev_spl = all_to_all_request_children(
            ilist.dev_spl, ilist.ids, spl, (partz, origin), axis_name=axis_name,
            fix_parent="alloc_fac_nodes", fix_child="padding"
        )

        stats_callback("allocation", AllocStats.record_filled_part_interactions,
            dev_spl[-1], len(origin_req.idx)
        )

        ilist = ilist.without_remote_query_points(rank)
    else:
        partz_req, origin_req = partz, origin

    spl_q = th.splits_leaf_to_part(ptype = 0 if part_query is None else 1)

    return _NeighbourSearch(partz_req, partz_q, origin_req, origin_q, num_origin_q, origin_cts,
                            ilist, spl, spl_q, origin, query_size)


def _restore_query_order(res, origin_q, num_origin_q, partz_q, output_order, size=None):
    """Move per-query results from tree order back to their input position (and device).

    size trims an internal padding of the inputs again."""
    if output_order != "input":
        return res
    if in_shard_map_context():
        _, _, axis_name = get_rank_info()
        (res, idx), dev_spl = all_to_all_with_irank(
            origin_q.rank, (res, origin_q.idx), num=partz_q.num, axis_name=axis_name
        )
    else:
        idx = origin_q.idx
    inverse = masked_inverse(idx, mask=jnp.arange(len(idx), dtype=idx.dtype) < num_origin_q)
    res = tree_map_by_len(lambda x: x[inverse], res, len(origin_q.idx))
    if size is not None: # remove the internal padding again
        res = tree_map_by_len(lambda x: x[:size], res, len(origin_q.idx))
    return res

# ------------------------------------------------------------------------------------------------ #
#                                       User Exposed Function                                      #
# ------------------------------------------------------------------------------------------------ #
@jitable(static_argnames=('k', 'boxsize', 'result', 'reduce_func', 'output_order'),
         smap={'in_specs': (P(-1), None, None, P(-1), P(-1), None, None, None, None)})
def knn(
        part: jax.Array | Pos,
        k: int,
        boxsize: float | None = None,
        th: TreeHierarchy | None = None,
        part_query: jax.Array | Pos | None = None,
        result: str | jax.Array | Any = "rad_globalidx",
        reduce_func: Callable | None = None,
        output_order: Literal["input", "z"] = "input",
        cfg: KNNConfig | None = None
    ) -> Tuple[jax.Array, jax.Array]:
    """The main function executing the nearest neighbour search.
    
    By default this returns (rnn, inn) -- the radii and indices of the k nearest
    neighbours. Arguments may modify returned results and their ordering.    

    Args:
        part: Source positions, may be a jax.Array or a more complex dataclass
            following the :class:`jztree.data.Pos` interface.
        k: Number of neighbours to calculate per particle
        boxsize: If provided, distance calculations are wrapped periodically.
        th: May be provided to skip building a new tree-hierarchy inside of this function.
            See :func:`jztree.tree.zsort_and_tree`. If this argument is provided, particles 
            are assumed to be already in z-order.
        part_query: Query positions, defaults to :paramref:`part`.
        result: String indicating the desired return values. May have any of the following
            separated by underscores: "rad" (radii), "drad" (differentible radii), "rankidx"
            (origin rank and index :class:`jztree.data.RankIdx`), "globalidx" 
            (linear global index), "part" (mapped source particles), 
            "reduce" (see :paramref:`reduce_func`) or the name of any attribute
            on the particle data structure. Alternatively, "rmax", "imax", or
            "rmax_imax" return only the kth neighbour radius and/or global index,
            with shape (N,). These cannot be mixed with full neighbour results.
            Unrequested radius/index output buffers are not allocated; candidate
            distances and indices are still tracked internally.
        reduce_func: Will be called with the neighbour list in z-order to get a summary
            statistic per query particle. Useful to avoid communicating the neighbour
            list to origin tasks in distributed setups. Requires "reduce" inside of 
            :paramref:`result`.
        output_order: May be "input" or "z".
        cfg: Config object that controls lower-level details of the algorithm. With
            ``cfg.extra_pad_fac`` (multi-GPU), the inputs are padded internally; outputs in input
            order keep the input length, z-ordered outputs have the padded length.
    Returns:
        Requested results, or a tuple when multiple result keys are selected.
        The default is (rnn, inn), containing neighbour radii and indices.

    Notes:
        Use ``knn.jit(...)`` or ``knn.smap(mesh, jit=True)(...)``. ``k``,
        ``boxsize``, ``result``, ``reduce_func`` and ``output_order`` are
        static; config fields declare their own static/dynamic behavior. ``result="drad"`` recomputes distances in JAX
        for reverse-mode differentiation with neighbour selection held fixed;
        periodic distances use the minimum image. Ordinary ``"rad"``
        results and discrete neighbour indices are not differentiable outputs.
    """
    if k < 1:
        raise ValueError("k must be positive")
    if cfg is None:
        cfg = KNNConfig()
    assert output_order in ("z", "input")

    if not isinstance(result, str):
        raise NotImplementedError("result must be a string")
    res_keys = result.split("_")
    kth_only = any(key in ("rmax", "imax") for key in res_keys)
    if kth_only and any(key not in ("rmax", "imax") for key in res_keys):
        raise ValueError("rmax/imax cannot be combined with full neighbour results")
    return_rad = any(key in ("rad", "rmax", "reduce") for key in res_keys)
    return_idx = any(key not in ("rad", "rmax") for key in res_keys)

    in_smap = in_shard_map_context()
    def build_ilist(th, query):
        return _knn_dual_walk(th, k, boxsize=boxsize, alloc_fac_ilist=cfg.alloc_fac_ilist,
                              sort_ilist=cfg.sort_ilist)
    search = _prepare_neighbour_search(part, part_query, th, cfg, output_order, build_ilist)
    partz_req, partz_q, origin_req = search.source, search.query, search.source_origin
    ilist, spl, spl_q = search.ilist, search.source_splits, search.query_splits
    origin_cts, origin = search.origin_counts, search.local_origin

    # Neighbour selection is discrete; drad differentiates the selected distances below.
    rnnz, innz = _knn_leaf2leaf(
        ilist, spl, jax.lax.stop_gradient(get_pos(partz_req)),
        k=k, boxsize=boxsize, splQ=spl_q, xQ=jax.lax.stop_gradient(get_pos(partz_q)),
        return_rad=return_rad, return_idx=return_idx, kth_only=kth_only,
        sort_ilist=cfg.sort_ilist
    )
    
    # Infer requested result data
    res = []
    for key in res_keys:
        if key in ("rad", "rmax"):
            res.append(rnnz)
        elif key == "drad": # Same as rad, but differentiable
            x, xq = get_pos(partz_req), get_pos(partz_q)
            dx = xq[:, None] - x[innz]
            if boxsize is not None and boxsize > 0:
                dx = jnp.where(dx < -0.5 * boxsize, dx + boxsize, dx)
                dx = jnp.where(dx >= 0.5 * boxsize, dx - boxsize, dx)
            res.append(jnp.linalg.norm(dx, axis=-1))
        elif key == "rankidx":
            res.append(jax.tree.map(lambda x: x[innz], origin_req))
        elif key in ("globalidx", "imax"):
            if get_num_total(part, default_to_length=not in_smap) >= 2**31:
                raise ValueError("I have > 2**31 particles, globalidx will overflow. Use rankidx instead!")
            if in_smap:
                dev_offsets = jnp.cumsum(origin_cts, dtype=origin_cts.dtype) - origin_cts
                gidx = dev_offsets[origin_req.rank] + origin_req.idx
                res.append(gidx[innz])
            else:
                res.append(origin_req.idx[innz])
        elif key == "part":
            res.append(tree_map_by_len(lambda x: x[innz], partz_req, len(origin_req.idx)))
        elif key == "reduce":
            assert reduce_func is not None, "Please provide reduce_func if using 'reduce'"
            x = reduce_func(part=partz_req, rnn=rnnz, inn=innz, origin=origin)
            assert (len(x) == len(rnnz)) or (output_order=="z")
            res.append(x)
        elif hasattr(partz_req, key):
            arr = getattr(partz_req, key)
            res.append(tree_map_by_len(lambda x: x[innz], arr, len(origin_req.idx)))
        else:
            raise ValueError(f"Invalid result key {key}")
    
    res = tuple(res) if len(res) > 1 else res[0]

    return _restore_query_order(res, search.query_origin, search.query_count, partz_q, output_order,
                                search.query_size)
