from jztree.jax_ext import jitable
from typing import Literal
from dataclasses import dataclass, replace
import math
import numpy as np
from typing import Any, Callable, Tuple, NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from .config import KNNConfig, QueryBallConfig
from .neighbour_reductions import NeighbourReduction, VJP_REDUCTIONS
from .data import KnnNodeData, InteractionList, PosId, TreeHierarchy, RankIdx, PackedArray
from .data import Pos, RankIdx, get_pos, get_num, get_num_total, pad_particles_by_fraction
from .tree import grouped_dense_interaction_list, zsort_and_tree_multi_type
from .tree import distr_grouped_dense_interaction_list, simplify_interaction_list, zsort_and_tree
from .tools import masked_inverse, inverse_of_splits
from .jax_ext import empty_like, pcast_vma, pcast_like, tree_map_by_len
from .checks import raise_if
from .comm import comm_buffer_size, get_rank_info, in_shard_map_context, all_to_all_request_children, all_to_all_with_irank
from .comm import all_to_all_with_splits
from .stats import stats_callback, AllocStats, InteractionStats

from jztree_cuda import ffi_knn
jax.ffi.register_ffi_target("KnnLeaf2Leaf", ffi_knn.KnnLeaf2Leaf(), platform="CUDA")
jax.ffi.register_ffi_target("NeighbourReduce", ffi_knn.NeighbourReduce(), platform="CUDA")
jax.ffi.register_ffi_target("NeighbourReduceVJP", ffi_knn.NeighbourReduceVJP(), platform="CUDA")
jax.ffi.register_ffi_target("KnnNode2NodeCount", ffi_knn.KnnNode2NodeCount(), platform="CUDA")
jax.ffi.register_ffi_target("KnnNode2NodeInsert", ffi_knn.KnnNode2NodeInsert(), platform="CUDA")
jax.ffi.register_ffi_target("SegmentSort", ffi_knn.SegmentSort(), platform="CUDA")
jax.ffi.register_ffi_target("BallNodeRadius", ffi_knn.BallNodeRadius(), platform="CUDA")
jax.ffi.register_ffi_target("QueryBallNode2NodeCount", ffi_knn.QueryBallNode2NodeCount(), platform="CUDA")
jax.ffi.register_ffi_target("QueryBallNode2NodeInsert", ffi_knn.QueryBallNode2NodeInsert(), platform="CUDA")
jax.ffi.register_ffi_target("QueryBall", ffi_knn.QueryBall(), platform="CUDA")

# ------------------------------------------------------------------------------------------------ #
#                                             FFI Calls                                            #
# ------------------------------------------------------------------------------------------------ #

@jitable(static_argnames=('k', 'boxsize', 'return_rad', 'return_idx', 'kth_only', 'sort_ilist',
                         'return_boundary'))
def _knn_leaf2leaf(ilist: InteractionList, splT, xT, splQ=None, xQ=None, k=32, boxsize=0.,
                   return_rad=True, return_idx=True, kth_only=False, sort_ilist=True,
                   return_boundary=False):
    """Finds the k nearest neighbors of xfind in the z-sorted positions xzsort

    sort_ilist must match the setting used to build the interaction list: if it is sorted by
    distance, the search stops at the first interaction beyond the current kth radius.
    return_boundary instead returns the selection boundary (squared kth distance and the number
    of neighbours selected at exactly that distance) used by neighbour reductions.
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
    nb = xQ.shape[0] if return_boundary else 0
    outputs = (
        jax.ShapeDtypeStruct(shape if return_rad else (0,), xT.dtype),
        jax.ShapeDtypeStruct(shape if return_idx else (0,), jnp.int32),
        tmp_buf,
        jax.ShapeDtypeStruct((nb,), xT.dtype),
        jax.ShapeDtypeStruct((nb,), jnp.int32),
    )

    rnn, inn, _, bound_r2, bound_nequal = jax.ffi.ffi_call("KnnLeaf2Leaf", outputs)(
        ilist_ispl, ilist_isrc, ilist.rad2, splT, xT, splQ, xQ,
        boxsize=np.float32(boxsize), k=np.int32(k), kth_only=kth_only, sort_ilist=sort_ilist
    )
    return (bound_r2, bound_nequal) if return_boundary else (rnn, inn)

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
    if ilist.size() >= 2**31:
        raise ValueError(f"Interaction-list capacity {ilist.size()} exceeds the signed int32 limit "
                         "of 2147483647. Use more GPUs or reduce alloc_fac_ilist if sufficient.")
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

@jitable(static_argnames=('boxsize',))
def _query_ball_node2node_ilist(ilist: InteractionList, parent_spl: jax.Array, bounds: jax.Array,
                                radius2: jax.Array, boxsize: float | None = None) -> InteractionList:
    """Child pairs whose minimal distance is within the query node's largest radius (unsorted)."""
    size = len(bounds)
    args = (jnp.asarray(ilist.ispl, jnp.int32), jnp.asarray(ilist.isrc, jnp.int32),
            jnp.asarray(parent_spl, jnp.int32), bounds, radius2)
    attrs = dict(boxsize=np.float32(boxsize or 0), dim=np.int32(bounds.shape[-1] // 2))
    counts = jax.ffi.ffi_call("QueryBallNode2NodeCount",
        jax.ShapeDtypeStruct((size+1,), jnp.int32))(*args, **attrs)
    ispl = jnp.cumsum(pcast_like(counts, parent_spl), dtype=jnp.int32)
    ispl = ispl + raise_if(ispl[-1] > ilist.size(),
        "The interaction list allocation is too small (need: {need}, have: {have})",
        need=ispl[-1], have=ilist.size(), fix="alloc_fac_ilist"
    )
    il = jax.ffi.ffi_call("QueryBallNode2NodeInsert",
        jax.ShapeDtypeStruct((ilist.size(),), jnp.int32))(*args, ispl, **attrs)
    il = pcast_like(il, parent_spl)
    stats_callback("allocation", AllocStats.record_filled_interactions, ispl[-1], il.size)
    stats_callback("interaction", InteractionStats.record_largest_interaction, jnp.max(jnp.diff(ispl)))
    return InteractionList(ispl, il)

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
                         store_distances: bool = True, alloc_fac_comm_nodes: float = 1.):
    """Dual tree walk shared by kNN and radius queries.

    get_node_data(level, size) returns the per-node payload (arrays of length size) that is
    exchanged between devices and
    filter_nodes(ilist, parent_spl, node_data) builds the next level's interaction list.
    """
    rank, ndev, axis_name = get_rank_info()
    in_smap = in_shard_map_context()

    nlevels = th.num_planes()
    # Under multi-GPU the node arrays also hold the nodes of other ranks: reserve extra space
    size = comm_buffer_size(th.size(), alloc_fac_comm_nodes) if in_smap else th.size()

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

        node_data = get_node_data(level, size)

        if in_smap:
            # Request the remote node data that we need to interact with
            (node_data, ids), parent_spl, dev_spl = all_to_all_request_children(
                ilist.dev_spl, ilist.ids, parent_spl, (node_data, jnp.arange(size, dtype=jnp.int32)),
                axis_name=axis_name, fix_parent="alloc_fac_comm_nodes", fix_child="alloc_fac_comm_nodes"
            )
            stats_callback("allocation", AllocStats.record_filled_nodes_interaction, dev_spl[-1], size)

        ilist = filter_nodes(ilist, parent_spl, node_data)

        if in_smap:
            # simplify interaction list to remove unused remotes
            ilist = replace(ilist, ids=ids, dev_spl=dev_spl)
            ilist = simplify_interaction_list(ilist)
        
        return ilist, counts.at[level].set(ilist.ispl[-1])

    # Interaction counts vary over the mapped axes even when tree levels are
    # replicated (e.g. a one-plane tree on a single-device mesh).
    counts = pcast_vma(jnp.zeros(nlevels, dtype=jnp.int32), axis_name)
    ilist, counts = jax.lax.fori_loop(0, nlevels, handle_level,
        (ilist, counts), unroll=True)
    return (ilist, counts) if return_counts else ilist

@jitable(static_argnames=('k', 'boxsize', 'alloc_fac_ilist', 'alloc_fac_comm_nodes', 'return_counts', 'sort_ilist'), smap={'in_specs': (P(-1), None, None, None, None, None), 'static_argnames': ('k', 'boxsize', 'alloc_fac_ilist', 'alloc_fac_comm_nodes', 'return_counts', 'sort_ilist')})
def _knn_dual_walk(th: TreeHierarchy, k: int, boxsize: float | None = None,
                   alloc_fac_ilist: float = 32., alloc_fac_comm_nodes: float = 1.,
                   return_counts: bool = False, sort_ilist: bool = True) -> InteractionList | tuple[InteractionList, jax.Array]:
    def get_node_data(level, size):
        return KnnNodeData(bounds=th.bounds.get(level, size),
                           npart=th.npart(level, size=size, ptype=0))

    def filter_nodes(ilist, parent_spl, node_data):
        return _knn_node2node_ilist(ilist, parent_spl, node_data, k=k, boxsize=boxsize,
                                    sort_ilist=sort_ilist)

    return _neighbour_dual_walk(th, get_node_data, filter_nodes, alloc_fac_ilist, return_counts,
                                alloc_fac_comm_nodes=alloc_fac_comm_nodes)


def _query_node_radii(th: TreeHierarchy, query_radius, query_type):
    """Maximum query radius squared per node, conservatively rounded for float32 pruning."""
    nlevels, size = th.num_planes(), th.size()
    current = jax.lax.stop_gradient(query_radius)
    node_radius2 = PackedArray.from_data(jnp.full(th.lvl.data.shape, -1., jnp.float32),
                                        th.lvl.ispl, fill_values=-1.)
    for level in range(nlevels):
        splits = (th.splits_leaf_to_part(query_type) if level == 0
                  else th.ispl_n2n.get(level, size+1))
        current = jax.ffi.ffi_call("BallNodeRadius", jax.ShapeDtypeStruct((size,), current.dtype))(
            current, splits, block_size=np.uint64(128))
        current = pcast_like(current, query_radius)
        radius2 = jnp.where(current >= 0, jnp.nextafter((current**2).astype(jnp.float32), jnp.inf), -1.)
        node_radius2 = node_radius2.set(level, radius2, num=th.num(level))
    return node_radius2


@jitable(static_argnames=('boxsize', 'alloc_fac_ilist', 'alloc_fac_comm_nodes', 'query_type'))
def _query_ball_dual_walk(th: TreeHierarchy, query_radius, query_type=0,
                          boxsize: float | None = None, alloc_fac_ilist: float = 32.,
                          alloc_fac_comm_nodes: float = 1.) -> InteractionList:
    """Leaf interaction list for radius queries, using the largest query radius per node."""
    node_radius2 = _query_node_radii(th, query_radius, query_type)

    def get_node_data(level, size):
        return th.bounds.get(level, size), node_radius2.get(level, size)

    def filter_nodes(ilist, parent_spl, node_data):
        bounds, radius2 = node_data
        return _query_ball_node2node_ilist(ilist, parent_spl, bounds, radius2, boxsize=boxsize)

    return _neighbour_dual_walk(th, get_node_data, filter_nodes, alloc_fac_ilist,
                                store_distances=False, alloc_fac_comm_nodes=alloc_fac_comm_nodes)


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
    local_source: Any        # local sources in tree order
    local_count: Any         # number of valid local sources in input order
    source_size: int | None  # input length of the sources if they were padded internally
    reverse_plan: Any        # exchange plan to return per-source results (return_plan=True)


class _NeighbourTree(NamedTuple):
    tree: TreeHierarchy
    particles: tuple
    origins: tuple
    counts: tuple
    sizes: tuple


def _prepare_neighbour_tree(part, part_query, th, cfg, output_order):
    """Sort populations once and retain their tree and input-ownership maps."""
    rank, ndev, axis_name = get_rank_info()
    in_smap = in_shard_map_context()

    # Optional internal padding (only needed for exchanging particles between ranks)
    extra_pad = in_smap and th is None and cfg.extra_pad_fac is not None
    query_size = len(get_pos(part if part_query is None else part_query)) if extra_pad else None
    source_size = len(get_pos(part)) if extra_pad else None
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

    if part_query is None:
        return _NeighbourTree(th, (partz,), (origin,), (num_origin,), (source_size,))
    return _NeighbourTree(th, (partz, partz_q), (origin, origin_q),
                          (num_origin, num_origin_q), (source_size, query_size))


def _search_neighbour_tree(prepared, cfg, build_ilist, source_type=0, query_type=0,
                           return_plan=False):
    """Walk a prepared tree and fetch the selected source population for its leaf pairs."""
    rank, _, axis_name = get_rank_info()
    in_smap = in_shard_map_context()
    th = prepared.tree
    partz, partz_q = prepared.particles[source_type], prepared.particles[query_type]
    origin, origin_q = prepared.origins[source_type], prepared.origins[query_type]
    num_origin, num_origin_q = prepared.counts[source_type], prepared.counts[query_type]
    source_size, query_size = prepared.sizes[source_type], prepared.sizes[query_type]
    origin_cts = jax.lax.all_gather(num_origin, axis_name=axis_name)

    # Build Leaf-leaf interaction list through dual tree walk
    ilist = build_ilist(th, partz_q)

    # Request particle data for interactions
    spl = th.splits_leaf_to_part(ptype=source_type)
    num_leaf_nodes = len(spl)
    reverse_plan = None
    if in_smap:
        # The buffer for the sources also holds those of other ranks
        data = (partz, origin)
        exchanged = all_to_all_request_children(
            ilist.dev_spl, ilist.ids, spl, data, axis_name=axis_name,
            output=empty_like(data, new_size=comm_buffer_size(len(origin.idx), cfg.alloc_fac_comm_particles)),
            fix_parent="alloc_fac_comm_nodes", fix_child="alloc_fac_comm_particles",
            return_plan=return_plan
        )
        (partz_req, origin_req), spl, dev_spl = exchanged[:3]
        if return_plan:
            reverse_plan = exchanged[3]

        stats_callback("allocation", AllocStats.record_filled_part_interactions,
            dev_spl[-1], len(origin_req.idx)
        )

        ilist = ilist.without_remote_query_points(rank, size=num_leaf_nodes)
    else:
        partz_req, origin_req = partz, origin

    spl_q = th.splits_leaf_to_part(ptype=query_type)

    return _NeighbourSearch(partz_req, partz_q, origin_req, origin_q, num_origin_q, origin_cts,
                            ilist, spl, spl_q, origin, query_size, partz, num_origin, source_size,
                            reverse_plan)


def _prepare_neighbour_search(part, part_query, th, cfg, output_order, build_ilist, return_plan=False):
    prepared = _prepare_neighbour_tree(part, part_query, th, cfg, output_order)
    return _search_neighbour_tree(prepared, cfg, build_ilist,
                                  query_type=0 if part_query is None else 1, return_plan=return_plan)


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

def _selected_distances(source, query, indices, boxsize, kth_only, query_count):
    """Differentiate distances with the selected neighbour IDs held fixed."""
    dx = (query if kth_only else query[:, None]) - source[indices]
    if boxsize is not None and boxsize > 0:
        dx = jnp.where(dx < -0.5 * boxsize, dx + boxsize, dx)
        dx = jnp.where(dx >= 0.5 * boxsize, dx - boxsize, dx)
    if not kth_only:
        return jnp.linalg.norm(dx, axis=-1)
    valid = (indices >= 0) & (jnp.arange(len(query)) < query_count)
    dx = jnp.where(valid[:, None], dx, 0)
    # Padding must have a finite backward path; valid zero-distance derivatives stay undefined.
    r2 = jnp.where(valid, jnp.sum(dx*dx, axis=-1), 1)
    return jnp.where(valid, jnp.sqrt(r2), jnp.inf)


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
            with shape (N,). "drmax" recomputes the kth distance with position
            gradients, retaining only one index per query. These cannot be mixed
            with full neighbour results.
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
    kth_only = any(key in ("rmax", "drmax", "imax") for key in res_keys)
    if kth_only and any(key not in ("rmax", "drmax", "imax") for key in res_keys):
        raise ValueError("rmax/drmax/imax cannot be combined with full neighbour results")
    return_rad = any(key in ("rad", "rmax", "reduce") for key in res_keys)
    return_idx = any(key not in ("rad", "rmax") for key in res_keys)

    in_smap = in_shard_map_context()
    def build_ilist(th, query):
        return _knn_dual_walk(th, k, boxsize=boxsize, alloc_fac_ilist=cfg.alloc_fac_ilist,
                              alloc_fac_comm_nodes=cfg.alloc_fac_comm_nodes, sort_ilist=cfg.sort_ilist)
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
        elif key in ("drad", "drmax"): # Recompute only the selected distances
            res.append(_selected_distances(get_pos(partz_req), get_pos(partz_q), innz,
                boxsize, kth_only, get_num(partz_q, default_to_length=True)))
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


@jax.tree_util.register_dataclass
@dataclass(kw_only=True, slots=True)
class _SearchParticles(Pos):
    """Positions with per-particle search data (reduction fields, radius), sorted together into
    tree order. Sources and queries must have the same structure for joint sorting."""
    fields: jax.Array | None = None
    query_fields: jax.Array | None = None
    radius: jax.Array | None = None


def _search_particles(part, part_query, radius=None, fields=None, query_fields=None):
    """Wrap sources and queries with the same structure; data of the other side are zeros."""
    def wrap(original, f, qf, r):
        return _SearchParticles(pos=get_pos(original), fields=f, query_fields=qf, radius=r,
            num=getattr(original, 'num', None), num_total=getattr(original, 'num_total', None))
    if part_query is None:
        return wrap(part, fields, query_fields, radius), None
    n, nq = len(get_pos(part)), len(get_pos(part_query))
    zeros = lambda x, size: None if x is None else jnp.zeros((size,) + x.shape[1:], x.dtype)
    source = wrap(part, fields, zeros(query_fields, n), zeros(radius, n))
    query = wrap(part_query, zeros(fields, nq), query_fields, radius)
    return source, query


def _prepare_query_ball(source, query, boxsize, output_order, cfg, return_plan=False):
    """Neighbour search setup for radius queries (_SearchParticles with query-owned radius)."""
    def build_ilist(th, query_particles):
        return _query_ball_dual_walk(th, query_particles.radius, query_type=0 if query is None else 1,
                                    boxsize=boxsize, alloc_fac_ilist=cfg.alloc_fac_ilist,
                                    alloc_fac_comm_nodes=cfg.alloc_fac_comm_nodes)
    return _prepare_neighbour_search(source, query, None, cfg, output_order, build_ilist, return_plan)


def _query_radii(radius, target):
    """Per-query radii; invalid (padding) entries get radius zero."""
    pos = get_pos(target)
    radius = jnp.asarray(radius, dtype=pos.dtype)
    if radius.ndim > 1 or (radius.ndim == 1 and len(radius) != len(pos)):
        raise ValueError('radius must be scalar or have one entry per query point')
    radius = jnp.broadcast_to(radius, (len(pos),))
    valid = jnp.arange(len(pos)) < get_num(target, default_to_length=True)
    bad = valid & (~jnp.isfinite(radius) | (radius < 0))
    radius = radius + raise_if(jnp.any(bad),
        "Query radii must be finite and nonnegative ({nbad} invalid, e.g. {value} at query {index})",
        nbad=jnp.sum(bad), value=radius[jnp.argmax(bad)], index=jnp.argmax(bad))
    return jnp.where(valid, radius, 0)


class BallNeighbours(NamedTuple):
    """Packed source indices. Query i occupies offsets[i]:offsets[i+1].

    Indices are global input-order source IDs; unused entries are -1. Inside a
    shard map, offsets and capacity are local to each device. The ``.smap``
    helper adds a leading device axis to both arrays; each offsets row addresses
    the corresponding device's index buffer.
    """
    indices: jax.Array
    offsets: jax.Array


@jitable(static_argnames=('boxsize',), smap={'in_specs': (P(-1), P(-1), None, P(-1), None)})
def query_ball(part: jax.Array | Pos, radius: jax.Array | float, boxsize: float | None = None,
               part_query: jax.Array | Pos | None = None,
               cfg: QueryBallConfig | None = None) -> BallNeighbours:
    """Find every source within each query's radius, without sorting neighbours.

    ``radius`` is scalar or has shape (Nquery,). Sources and queries may differ;
    omitted queries mean self-query. All boundary ties, self interactions and
    coincident points are included. Distances are not returned.

    ``indices`` has capacity ``ceil(Nquery * cfg.alloc_fac_neighbours)`` and ``offsets`` has
    shape (Nquery + 1,). Query order and source IDs refer to the input order.
    The final offset is the valid entry count; trailing index entries are -1.
    Too little capacity raises an error that :func:`jztree.apply_fix` and
    :func:`jztree.run_with_fixes` can fix. Under shard_map the same capacity is used on
    each device, both in tree order and after returning results to their input owners.
    Offsets are local to each device.

    Radius values may vary without recompiling; boxsize and the config are static. Use
    query_ball_reduction to reduce without allocating these lists.
    """
    cfg = QueryBallConfig() if cfg is None else cfg
    target = part if part_query is None else part_query
    pos, qpos = get_pos(part), get_pos(target)
    if pos.dtype not in (jnp.float32, jnp.float64) or pos.dtype != qpos.dtype:
        raise TypeError('Positions must have matching float32 or float64 dtype')
    if pos.shape[-1] != qpos.shape[-1]:
        raise ValueError('Source/query dimensions must match')
    if cfg.alloc_fac_neighbours is None:
        raise ValueError('query_ball needs cfg.alloc_fac_neighbours; use QueryBallConfig '
                         'or specify the packed neighbour-list capacity explicitly')
    capacity = math.ceil(len(qpos)*cfg.alloc_fac_neighbours)
    in_smap = in_shard_map_context()
    if capacity >= 2**31 or get_num_total(part, default_to_length=not in_smap) >= 2**31:
        raise ValueError('query_ball uses int32 indices and offsets')
    radii = _query_radii(radius, target)
    if len(pos) == 0 or len(qpos) == 0:
        return BallNeighbours(jnp.full((capacity,), -1, jnp.int32), jnp.zeros((len(qpos)+1,), jnp.int32))

    source, query = _search_particles(part, part_query, radius=radii)
    search = _prepare_query_ball(source, query, boxsize, 'input', cfg)
    # stop_gradient maps over all leaves, which would turn the static input sizes into tracers
    search = jax.lax.stop_gradient(search)._replace(
        query_size=search.query_size, source_size=search.source_size)
    nq = len(search.query.pos)
    # Queries in tree order (after a distributed sort their number differs from the input count).
    valid_query = jnp.arange(nq) < get_num(search.query, default_to_length=True)

    # Global input-order IDs of the (possibly remote) sources, written directly by the kernel.
    source_ids = search.source_origin.idx
    if in_smap:
        starts = jnp.cumsum(search.origin_counts) - search.origin_counts
        source_ids = source_ids + starts[search.source_origin.rank]

    def run(offsets, fill):
        return jax.ffi.ffi_call('QueryBall', (
            jax.ShapeDtypeStruct((nq,), jnp.int32),
            jax.ShapeDtypeStruct((capacity if fill else 0,), jnp.int32)))(
            search.ilist.ispl, search.ilist.isrc, search.source_splits, search.source.pos, source_ids,
            search.query_splits, search.query.pos, search.query.radius, offsets,
            fill=fill, boxsize=np.float32(boxsize or 0))

    counts, _ = run(jnp.zeros(nq, jnp.int32), False)
    counts = jnp.where(valid_query, pcast_like(counts, search.query.pos), 0)
    # Check the total before the int32 offsets can wrap, and before the fill kernel runs. The sum
    # and comparison are exact in int64; raise_if itself must run outside of enable_x64 (its
    # reduction over ranks would otherwise request 64-bit indices).
    with jax.enable_x64():
        total = jnp.sum(counts, dtype=jnp.int64)
        overflow, need = total > capacity, total.astype(jnp.float32)
    counts = counts + raise_if(overflow,
        "The neighbour list allocation of query_ball is too small (need: {need}, have: {have})",
        need=need, have=capacity, fix="alloc_fac_neighbours")

    counts_input = _restore_query_order(counts, search.query_origin, search.query_count, search.query,
                                        'input', search.query_size)
    offsets_input = jnp.concatenate((jnp.zeros(1, jnp.int32), jnp.cumsum(counts_input, dtype=jnp.int32)))
    if not in_smap:
        # Write every query's segment directly at its input-order position.
        start = jnp.where(valid_query, offsets_input[search.query_origin.idx], capacity)
        _, indices = run(start, True)
        return BallNeighbours(indices, offsets_input)

    # Distributed: fill in tree order, then return the segments to the query owners.
    offsets = jnp.concatenate((jnp.zeros(1, jnp.int32), jnp.cumsum(counts, dtype=jnp.int32)))
    _, indices = run(jnp.where(valid_query, offsets[:-1], capacity), True)
    _, _, axis = get_rank_info()
    parent = inverse_of_splits(offsets, capacity)
    query_ids = search.query_origin.idx[parent]
    (indices, query_ids), dev_spl = all_to_all_with_irank(
        search.query_origin.rank[parent], (indices, query_ids), num=offsets[-1], axis_name=axis,
        fix="alloc_fac_neighbours")
    valid = jnp.arange(capacity) < dev_spl[-1]
    order = jnp.argsort(jnp.where(valid, query_ids, jnp.iinfo(jnp.int32).max), stable=True)
    indices = jnp.where(valid[order], indices[order], -1)
    return BallNeighbours(indices, offsets_input)


@jax.custom_jvp
def _fixed_reduction_params(value):
    return value


@_fixed_reduction_params.defjvp
def _fixed_reduction_params_jvp(primals, tangents):
    raise NotImplementedError("Custom neighbour reductions do not support config parameter gradients")


def _reduce_neighbours(search, params, reduction_type, source_shape, query_shape, k, boxsize, output_width,
                       scatter, sort_ilist, exclude_self=False):
    specialization = reduction_type.specialization_id(source_shape, query_shape, k)
    # The FFI uses a zero-length buffer for an absent optional distance array.
    distances = search.ilist.rad2
    if distances is None:
        distances = jnp.empty((0,), jnp.float32)

    # Original rank/index remains unique after sorting and remote requests.
    def identity(origin):
        rank = jnp.zeros_like(origin.idx) if origin.rank is None else origin.rank
        return jnp.stack((rank, origin.idx), axis=-1)

    source_identity = identity(search.source_origin) if exclude_self else jnp.empty((0, 2), jnp.int32)
    query_identity = identity(search.query_origin) if exclude_self else jnp.empty((0, 2), jnp.int32)
    geometry = (search.ilist.ispl, search.ilist.isrc, distances,
                search.source_splits, search.query_splits, source_identity, query_identity)
    # The tree and neighbour selection are discrete; only the values are differentiated.
    geometry = jax.lax.stop_gradient(geometry)
    nout = len(search.source.pos) if scatter else len(search.query.pos)
    attrs = dict(boxsize=np.float32(boxsize or 0), output_to_source=scatter,
                 sorted_ilist=k is not None and sort_ilist)

    def forward(xT, xQ, fields, query_fields, geometry, params, query_count, radius):
        ispl, isrc, rad2, splT, splQ, source_identity, query_identity = geometry
        ilist = InteractionList(ispl=ispl, isrc=isrc, rad2=rad2)
        if k is None:
            # Radius queries include every source at the boundary distance.
            bound_r2 = radius**2
            bound_nequal = jnp.full((len(xQ),), jnp.iinfo(jnp.int32).max, jnp.int32)
        else:
            bound_r2, bound_nequal = _knn_leaf2leaf(ilist, splT, xT, splQ=splQ, xQ=xQ, k=k, boxsize=boxsize,
                return_rad=False, return_idx=False, sort_ilist=sort_ilist, return_boundary=True)
        if reduction_type.requires_positive_radius and k is not None:
            valid = jnp.arange(len(xQ)) < query_count
            bad = valid & (~jnp.isfinite(bound_r2) | (bound_r2 <= 0))
            bound_r2 = bound_r2 + raise_if(jnp.any(bad),
                'This reduction needs k finite neighbours and a positive kth radius for every query '
                '({nbad} queries fail, e.g. squared kth radius {value} at query {index})',
                nbad=jnp.sum(bad), value=bound_r2[jnp.argmax(bad)], index=jnp.argmax(bad))
        result = jax.ffi.ffi_call('NeighbourReduce', jax.ShapeDtypeStruct((nout, output_width), xT.dtype))(
            ispl,isrc,rad2,splT,xT,splQ,xQ,bound_r2,bound_nequal,fields,query_fields,params,source_identity,query_identity,
            specialization=np.int32(specialization), **attrs)
        result = pcast_like(result, xT if scatter else xQ)
        return result, (xT,xQ,fields,query_fields,(bound_r2,bound_nequal),geometry,params,radius)

    @jax.custom_vjp
    def evaluate(xT, xQ, fields, query_fields, geometry, params, query_count, radius):
        return forward(xT,xQ,fields,query_fields,geometry,params,query_count,radius)[0]

    def backward(saved, cotangent):
        cuda_type = reduction_type.cuda_vjp_type(source_shape, query_shape, k)
        if cuda_type is None:
            raise NotImplementedError('This custom neighbour reduction is forward-only: no CUDA VJP registered')
        if cuda_type not in VJP_REDUCTIONS:
            raise ValueError(f'Unsupported reduction VJP CUDA type {cuda_type}; register it and rebuild')
        xT,xQ,fields,query_fields,(bound_r2,bound_nequal),geometry,params,radius = saved
        ispl,isrc,rad2,splT,splQ,source_identity,query_identity = geometry
        outputs = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (xT,xQ,fields,query_fields)) + (
            jax.ShapeDtypeStruct((len(xQ),) if k is None else (0,), xT.dtype),)
        gradients = jax.ffi.ffi_call('NeighbourReduceVJP', outputs)(
            ispl,isrc,rad2,splT,xT,splQ,xQ,bound_r2,bound_nequal,fields,query_fields,params,source_identity,query_identity,cotangent,
            specialization=np.int32(VJP_REDUCTIONS.index(cuda_type)), radius_gradient=k is None, **attrs)
        return tuple(pcast_like(g, x) for g,x in zip(gradients[:4],(xT,xQ,fields,query_fields))) + (None,None,None,
            pcast_like(gradients[4], radius) if k is None else None)

    evaluate.defvjp(forward, backward)
    return evaluate(search.source.pos, search.query.pos, search.source.fields, search.query.query_fields,
                    geometry, params, get_num(search.query, default_to_length=True), search.query.radius)


@jitable(static_argnames=('k', 'boxsize', 'output_order'),
         smap={'in_specs': (P(-1), None, None, P(-1), P(-1), None, P(-1), P(-1), None, None)})
def knn_reduction(
        part: jax.Array | Pos, k: int, reduction_type: NeighbourReduction,
        source_fields: jax.Array | None = None, query_fields: jax.Array | None = None,
        boxsize: float | None = None,
        th: TreeHierarchy | None = None, part_query: jax.Array | Pos | None = None,
        output_order: Literal['input', 'z'] = 'input', cfg: KNNConfig | None = None):
    """Kernel-weighted sums with one output per input field.

    Both source_fields and query_fields may be supplied independently. KDE gather
    consumes source fields; scatter consumes query fields. Arrays have shape (capacity,
    nfields), with matching position dtype. Output order refers to the receiving
    population. Omitted fields have width zero. For KDE, omitting the consumed
    fields represents unit weights and produces one output field. Supported field
    counts are compiled specializations.

    Reverse-mode gradients require an optional CUDA VJP. Config gradients are
    unsupported. See Custom kNN reductions.
    """
    if k < 1:
        raise ValueError('k must be positive')
    return _neighbour_reduction(part, k, reduction_type, source_fields, query_fields,
        boxsize, th, part_query, output_order, cfg)


def _neighbour_reduction(part, k, reduction_type, source_fields, query_fields,
                         boxsize, th, part_query, output_order, cfg, radius=None, exclude_self=False):
    if k is not None and k < 1:
        raise ValueError('k must be positive')
    if output_order not in ('input', 'z'):
        raise ValueError("output_order must be 'input' or 'z'")
    if not isinstance(reduction_type, NeighbourReduction):
        raise TypeError('reduction_type must be a NeighbourReduction configuration')
    if cfg is None:
        cfg = KNNConfig() if k is not None else QueryBallConfig()
    scatter = reduction_type.output_mode == 'source_atomic'
    pos = get_pos(part)
    target = part if part_query is None else part_query
    qpos = get_pos(target)
    if pos.shape[1] not in (2, 3) or qpos.shape[1] != pos.shape[1]:
        raise ValueError('The current reduction backend supports matching 2D or 3D positions')
    if pos.dtype not in (jnp.float32, jnp.float64) or qpos.dtype != pos.dtype:
        raise TypeError('Source/query positions must have matching float32 or float64 dtype')
    def prepare_fields(values, count, name):
        if values is None:
            return jnp.empty((count, 0), pos.dtype)
        values = jnp.asarray(values)
        if values.ndim != 2 or len(values) != count or values.dtype != pos.dtype:
            raise ValueError(f'{name} must have shape ({count}, nfields) and dtype {pos.dtype}')
        return values

    source_fields = prepare_fields(source_fields, len(pos), 'source_fields')
    query_fields = prepare_fields(query_fields, len(qpos), 'query_fields')
    source_width, query_width = source_fields.shape[1], query_fields.shape[1]
    output_width = max(1, query_width if scatter else source_width)
    params = reduction_type.params(pos.dtype, k=k)
    if params.ndim != 1 or params.dtype != pos.dtype:
        raise ValueError('Reduction params must be a flat array of the position dtype')
    params = _fixed_reduction_params(params)

    if k is None:
        radius = _query_radii(radius, target)
        if reduction_type.requires_positive_radius:
            valid = jnp.arange(len(radius)) < get_num(target, default_to_length=True)
            bad = valid & (radius <= 0)
            radius = radius + raise_if(jnp.any(bad),
                'This reduction needs positive query radii ({nbad} invalid, e.g. {value} at query {index})',
                nbad=jnp.sum(bad), value=radius[jnp.argmax(bad)], index=jnp.argmax(bad))
    source, query = _search_particles(part, part_query, radius=radius, fields=source_fields,
                                      query_fields=query_fields)
    if k is None:
        search = _prepare_query_ball(source, query, boxsize, output_order, cfg, return_plan=scatter)
    else:
        def build_ilist(th, query_particles):
            return _knn_dual_walk(th, k, boxsize=boxsize, alloc_fac_ilist=cfg.alloc_fac_ilist,
                                  alloc_fac_comm_nodes=cfg.alloc_fac_comm_nodes, sort_ilist=cfg.sort_ilist)
        search = _prepare_neighbour_search(source, query, th, cfg, output_order, build_ilist,
                                           return_plan=scatter)
    result = _reduce_neighbours(search, params, reduction_type, source_fields.shape, query_fields.shape,
                                k, boxsize, output_width, scatter,
                                cfg.sort_ilist if k is not None else False, exclude_self=exclude_self)
    return _restore_reduction_order(result, search, scatter, output_order)


def _restore_reduction_order(result, search, scatter, output_order):
    """Return reductions to their receiving particles, reversing remote scatters."""
    if not scatter:
        return _restore_query_order(result, search.query_origin, search.query_count,
                                    search.query, output_order, search.query_size)
    if search.reverse_plan is not None:
        child_id, send_splits, recv_splits = search.reverse_plan
        returned, _ = all_to_all_with_splits(result, recv_splits, output=jnp.zeros_like(result))
        valid = jnp.arange(len(child_id)) < send_splits[-1]
        ids = jnp.where(valid, child_id, len(search.local_source.pos))
        result = jnp.zeros((len(search.local_source.pos), result.shape[1]), result.dtype).at[ids].add(
            jnp.where(valid[:, None], returned, 0), mode='drop')
    return _restore_query_order(result, search.local_origin, search.local_count,
                                search.local_source, output_order, search.source_size)


@jitable(static_argnames=('boxsize', 'output_order'),
         smap={'in_specs': (P(-1), P(-1), None, P(-1), P(-1), None, P(-1), None, None)})
def query_ball_reduction(part: jax.Array | Pos, radius: jax.Array | float,
                         reduction_type: NeighbourReduction,
                         source_fields: jax.Array | None = None,
                         query_fields: jax.Array | None = None,
                         boxsize: float | None = None,
                         part_query: jax.Array | Pos | None = None,
                         output_order: Literal['input', 'z'] = 'input', cfg: QueryBallConfig | None = None):
    """Reduce all neighbours within query-owned radii without storing their IDs.

    Gather writes to queries; scatter writes to sources. Fields, output order and
    optional CUDA VJP follow knn_reduction. Config dispatch and params receive
    k=None. Radius gradients are returned directly, with membership held fixed.
    KDE reductions require positive radii; query_ball itself also accepts zero.
    """
    return _neighbour_reduction(part, None, reduction_type, source_fields, query_fields,
        boxsize, None, part_query, output_order, cfg, radius=radius)


def _source_bandwidth_reduction(sources, query, weights, k, reduction, boxsize, cfg):
    """Two walks on one combined tree: source bandwidths, then source-to-output scatter."""
    if k < 1:
        raise ValueError('k must be positive')
    x, q = get_pos(sources), get_pos(query)
    if x.shape[1] not in (2, 3) or q.shape[1] != x.shape[1]:
        raise ValueError('The current reduction backend supports matching 2D or 3D positions')
    if x.dtype not in (jnp.float32, jnp.float64) or q.dtype != x.dtype:
        raise TypeError('Source/query positions must have matching float32 or float64 dtype')
    weights = jnp.empty((len(x), 0), x.dtype) if weights is None else weights
    fields = jnp.empty((len(q), 0), x.dtype)
    # For the scatter, original sources are the radius-owning queries. Sort their
    # weights together with positions; original output points carry no fields.
    target, source = _search_particles(query, sources, fields=fields, query_fields=weights)
    prepared = _prepare_neighbour_tree(source, target, None, cfg, 'input')

    def bandwidth_pairs(th, particles):
        return _knn_dual_walk(th, k, boxsize=boxsize, alloc_fac_ilist=cfg.alloc_fac_ilist,
                              alloc_fac_comm_nodes=cfg.alloc_fac_comm_nodes, sort_ilist=cfg.sort_ilist)

    search = _search_neighbour_tree(prepared, cfg, bandwidth_pairs)
    _, indices = _knn_leaf2leaf(search.ilist, search.source_splits,
        jax.lax.stop_gradient(search.source.pos), splQ=search.query_splits,
        xQ=jax.lax.stop_gradient(search.query.pos), k=k, boxsize=boxsize,
        return_rad=False, return_idx=True, kth_only=True, sort_ilist=cfg.sort_ilist)
    source, target = prepared.particles
    count = get_num(source, default_to_length=True)
    radius = _selected_distances(search.source.pos, source.pos, indices, boxsize, True, count)
    valid = jnp.arange(len(radius)) < count
    radius = radius + raise_if(jnp.any(valid & (~jnp.isfinite(radius) | (radius <= 0))),
                              'KDE needs k finite neighbours and a positive kth radius')
    # Keep radii in the shared tree order, avoiding a round-trip to input ownership.
    prepared = prepared._replace(particles=(replace(source, radius=radius), target))

    def radius_pairs(th, particles):
        return _query_ball_dual_walk(th, particles.radius, query_type=0, boxsize=boxsize,
            alloc_fac_ilist=cfg.alloc_fac_ilist, alloc_fac_comm_nodes=cfg.alloc_fac_comm_nodes)

    search = _search_neighbour_tree(prepared, cfg, radius_pairs, source_type=1, query_type=0,
                                    return_plan=True)
    params = _fixed_reduction_params(reduction.params(x.dtype, k=None))
    result = _reduce_neighbours(search, params, reduction, fields.shape, weights.shape,
                                None, boxsize, max(1, weights.shape[1]), True, False)
    return _restore_reduction_order(result, search, True, 'input')
