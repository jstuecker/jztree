from jztree.jax_ext import jitable
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from typing import Tuple, Any
from dataclasses import replace
from functools import lru_cache

from .data import Pos, PosMass, PackedArray, TreeHierarchy, InteractionList, LevelInfo
from .data import get_num_total, get_pos, get_num, verify_ilist, same_width_int
from .config import TreeConfig, RegularizationConfig
from .tools import cumsum_starting_with_zero, div_ceil, inverse_of_splits, map_in_range, masked_scatter
from .comm import send_to_left, send_to_right, shift_particles_left
from .comm import all_to_all_with_splits, global_splits, all_to_all_with_irank, in_shard_map_context
from .jax_ext import pcast_like, get_rank_info, tree_map_by_len
from .checks import raise_if
from .jax_ext import concatenate_pytrees, separate_pytrees
from .stats import statistics, stats_callback, AllocStats

from jztree_cuda import ffi_tree, ffi_sort

jax.ffi.register_ffi_target("PosZorderSort", ffi_sort.PosZorderSort(), platform="CUDA")
jax.ffi.register_ffi_target("SearchSortedZ", ffi_sort.SearchSortedZ(), platform="CUDA")
jax.ffi.register_ffi_target("FlagLeafBoundaries", ffi_tree.FlagLeafBoundaries(), platform="CUDA")
jax.ffi.register_ffi_target("FindNodeBoundaries", ffi_tree.FindNodeBoundaries(), platform="CUDA")
jax.ffi.register_ffi_target("GetNodeGeometry", ffi_tree.GetNodeGeometry(), platform="CUDA")
jax.ffi.register_ffi_target("ReconstructMortonCenters", ffi_tree.ReconstructMortonCenters(), platform="CUDA")
jax.ffi.register_ffi_target("GetBoundaryExtendPerLevel", ffi_tree.GetBoundaryExtendPerLevel(), platform="CUDA")
jax.ffi.register_ffi_target("ReduceNodeBounds", ffi_tree.ReduceNodeBounds(), platform="CUDA")
jax.ffi.register_ffi_target("CenterOfMass", ffi_tree.CenterOfMass(), platform="CUDA")
jax.ffi.register_ffi_target("FlagInteractingNodes", ffi_tree.FlagInteractingNodes(), platform="CUDA")

# ------------------------------------------------------------------------------------------------ #
#                                         Helper Functions                                         #
# ------------------------------------------------------------------------------------------------ #

def _lvl_to_lvlvec(level: jax.Array, dim: int, stacked: bool = True):
    olvl = level // dim
    omod = level - olvl*dim

    lvec = []
    for i in range(0, dim):
        lvec.append(olvl + (omod >= dim-i).astype(jnp.int32))
    if stacked:
        return jnp.stack(lvec, axis=-1)
    else:
        return lvec

def _lvl_to_ext(level: jax.Array, linfo: LevelInfo):
    lvec = _lvl_to_lvlvec(level, linfo.dim)
    return jnp.astype(2., linfo.dtype) ** lvec

def _get_node_box(x, level_binary):
    raise NotImplemented("implementation broken")
    node_size = _lvl_to_ext(level_binary)
    node_cent = x + jnp.sign(x)*(0.5 * node_size - jnp.mod(jnp.abs(x), node_size))
    return node_cent, node_size

def _level_histogram(lvl: jax.Array, linfo: LevelInfo, weights: jax.Array | None = None,
                    dtype: jnp.dtype = jnp.float32):
    rank, ndev, axis_name = get_rank_info()

    nlvl = linfo.max_lvl() - linfo.min_lvl() + 1
    counts = jnp.bincount(lvl - linfo.min_lvl(), length=nlvl, weights=weights)
    counts = jnp.astype(counts, dtype) # After summing floating point is a reliable representation

    if in_shard_map_context():
        counts = jax.lax.psum(counts, axis_name=axis_name)
    
    levels = jnp.arange(nlvl, dtype=jnp.int32) + linfo.min_lvl()
    
    return levels, counts

# ------------------------------------------------------------------------------------------------ #
#                                             FFI Calls                                            #
# ------------------------------------------------------------------------------------------------ #


@lru_cache
def _zsort_scratch_bytes(n: int, dim: int, dtype: np.dtype) -> int:
    """Scratch bytes of the z-order sort (CUB merge sort), known exactly at trace time.

    The scratch buffer is allocated by XLA and the sort may run inside a CUDA graph, where it must
    not fail, so the size is queried from CUB with the same types and CUB version as the kernel.
    Without a CUDA device (e.g. tracing on CPU for export), a sufficient estimate is used."""
    nbytes = ffi_sort.pos_zorder_sort_scratch_bytes(n, dim, dtype.name)
    if nbytes < 0:
        # keys and values plus a margin for CUB's merge partitions
        nbytes = (n + max(1024, n // 16)) * (dim + 1) * dtype.itemsize
    return max(int(nbytes), 1)

def _zsort_impl(x: jax.Array, block_size=64):
    # assert x.dtype == jnp.float32
    assert x.ndim == 2
    dim = x.shape[-1]
    assert dim in (2,3,4,5,6,7,8,9,10)

    idtype = same_width_int(x.dtype)

    outputs = (
        jax.ShapeDtypeStruct((x.shape[0],dim), x.dtype),
        jax.ShapeDtypeStruct((x.shape[0],), idtype),
        jax.ShapeDtypeStruct((_zsort_scratch_bytes(x.shape[0], dim, np.dtype(x.dtype)),), jnp.uint8)
    )
    pos, ids = jax.ffi.ffi_call("PosZorderSort", outputs, vmap_method="sequential",
                                input_output_aliases={0:0})(
        x, block_size=np.uint64(block_size)
    )[0:2]
    pos, ids = jax.tree.map(lambda out: pcast_like(out, x), (pos, ids))

    return pos, ids

@jitable()
def zsort(pos: jax.Array | Pos) -> Tuple[jax.Array | Pos, jax.Array]:
    """Brings position vectors into z-order

    If x is a pytree, it needs to have a "pos" attribute which will be used as the sorting key. 
    All remaining leaves of the pytrees with the same length will be sorted accordingly along 
    the leading axis

    Args:
        pos: Can be a jax.Array or a more complicated particle data structure following the
            :class:`jztree.data.Pos` interface. All pytree-leaves with the same leading shape 
            as the .pos atribute will be sorted.
    Returns:
        (posz, idz) -- Sorted positions and ids so that posz = pos[idz]

    Notes:
        ``zsort.jit(...)`` compiles the local sort. A custom reverse-mode rule
        maps gradients through the chosen permutation back to input order;
        the permutation itself is discrete. Forward-mode JVP is not supported
        through this custom VJP. Use ``distr_zsort.smap(mesh, jit=True)`` for
        distributed sorting.
    """
    if len(get_pos(pos)) >= 2**31:
        raise ValueError(f"Particle capacity {len(get_pos(pos))} exceeds the signed int32 limit "
                         "of 2147483647 (including padding). Use more GPUs or fewer particles.")
    assert get_pos(pos).ndim == 2, "positions must have shape (N,3)"

    @jax.custom_vjp
    def eval(x):
        if isinstance(x, jax.Array):
            return _zsort_impl(x)
        else: # assuming x is a pytree with x.pos attribute
            posz, idz = _zsort_impl(x.pos)
            def apply_sort(val):
                return val[idz]
            out = tree_map_by_len(apply_sort, x, len(posz))
            try:
                out.pos = posz  # overwiting here allows jit to discard the unnecessary position gather
            except AttributeError:
                pass

            return out, idz
    
    def eval_fwd(x):
        pos, idz = eval(x)
        return (pos, idz), idz
    
    def eval_bwd(idz, g):
        gxout, gids = g
        # Scatter the gradients back to the original ordering
        idinv = jnp.zeros_like(idz).at[idz].set(jnp.arange(len(idz), dtype=idz.dtype))
        
        return (tree_map_by_len(lambda x: x[idinv], gxout, len(idz)),)
    
    eval.defvjp(eval_fwd, eval_bwd)

    return eval(pos)

@jitable(static_argnames=('block_size', 'leaf_search'))
def search_sorted_z(posz: jax.Array, posz_query: jax.Array, block_size: int = 64, leaf_search=False):
    """Finds the indices in xz where elements of xz_query would be inserted to keep order.
    
    This is similar to np.searchsorted, but works for points sorted in Z-order.
    On equality maintains the rule: xz[idx] < v <= xz[idx+1]
    if leaf_search is True, it is assumed that xz contains one point per leaf and we 
    return the index of the leaf that the query point belongs to.
    """
    assert posz.dtype ==  posz_query.dtype
    assert posz.shape[-1] == posz_query.shape[-1]

    out_type = jax.ShapeDtypeStruct((posz_query.shape[0],), jnp.int32)
    inds = jax.ffi.ffi_call("SearchSortedZ", (out_type,))(
        jax.lax.stop_gradient(posz), jax.lax.stop_gradient(posz_query), 
        block_size=np.uint64(block_size), leaf_search=leaf_search)[0]
    return inds

def find_regularization_level(lvl: jax.Array, linfo: LevelInfo, weights: jax.Array | None = None,
                              max_vol_fac: float = 50., min_percentile: float = 90.):
    """Determines the first level where the node volume is > max_vol_frac times the average vol."""
    levels, counts = _level_histogram(lvl, linfo, weights=weights)

    # Find a reference level (to avoid volume undeflows/overlows in the relevant domain)
    # We determine the min_percentile for this and we only consider to regularize
    # above this level
    cts_csum = jnp.cumsum(counts)
    consider = cts_csum >= (0.01*min_percentile)*cts_csum[-1]
    ref_level = jnp.min(jnp.where(consider, levels, linfo.max_lvl()))

    vol_rel = jnp.astype(2., linfo.dtype)**(levels - ref_level)

    # find the level where the node volume exceeds the average volume of smaller nodes

    vol_sum = jnp.sum(jnp.where(levels <= ref_level, vol_rel*counts, 0))
    cts_sum = jnp.sum(jnp.where(levels <= ref_level, counts, 0))
    avg_vol = vol_sum / cts_sum

    too_large = consider & (vol_rel >= max_vol_fac * avg_vol)
    
    # find the first too large level
    first_too_large = jnp.where(jnp.any(too_large), jnp.argmax(too_large), len(levels-1))

    # jax.debug.log("avol: {} csum: {}", avg_vol[-10 - linfo.min_lvl()] * 2.**ref_level, cts_csum[-1])

    return levels[first_too_large]

@jitable(static_argnames=('leaf_size', 'block_size'))
def detect_leaf_boundaries(
        posz: jax.Array,
        ptype: jax.Array | None = None,
        num_types: int | None = None,
        leaf_size: int = 32,
        npart: int | None = None,
        lvl_bound = None,
        block_size: int = 64,
        alloc_size: int | None = None,
        cfg_reg: RegularizationConfig | None = None
    ) -> jax.Array:
    """Leaves are defined so that no single type has more than leaf_size particles in each leaf"""
    
    if alloc_size is None:
        alloc_size = int(div_ceil(len(posz), np.maximum(leaf_size//2, 1))) + 1
    if npart is None:
        npart = len(posz)
    if lvl_bound is None:
        lvl_max = LevelInfo(posz.shape[-1], posz.dtype).max_lvl()
        lvl_bound = (lvl_max, lvl_max)
    npart = jnp.asarray(npart, dtype=jnp.int32)
    lvl_bound = jnp.asarray(lvl_bound, dtype=jnp.int32)

    outputs = (
        jax.ShapeDtypeStruct((posz.shape[0]+1,), jnp.int8),
        jax.ShapeDtypeStruct((posz.shape[0]+1,), jnp.int32)
    )

    if ptype is None:
        ptype = jnp.zeros(0, dtype=jnp.uint8)
        num_types = 1
    else:
        assert num_types is not None, "Please provide num_types if providing ptype"
        assert len(ptype) == len(posz)
        ptype = jnp.astype(ptype, jnp.uint8)

    flag_split, lvl = jax.ffi.ffi_call("FlagLeafBoundaries", outputs, vmap_method="sequential")(
        posz, ptype, lvl_bound, npart, max_size=np.int32(leaf_size),
        block_size=np.uint64(block_size), scan_size=np.int32((leaf_size+1)*num_types),
        num_types=np.int32(num_types)
    )

    if cfg_reg is not None: # Ensure leaves to not exceed a dynamically determined maximum level
        num_pre = jnp.sum(flag_split)
        splits = jnp.where(flag_split, size=alloc_size, fill_value=npart)[0]
        leaf_npart = splits[1:] - splits[:-1]

        # Use upper extent level for this calculation
        leaf_lvl = jnp.minimum(lvl[splits[1:]], lvl[splits[:-1]]) - 1

        linfo = LevelInfo(dim=posz.shape[-1], dtype=posz.dtype)
        lvl_max = find_regularization_level(
            leaf_lvl, linfo, weights=leaf_npart,
            max_vol_fac=cfg_reg.max_volume_fac, min_percentile=cfg_reg.regularize_percentile
        )

        flag_split = flag_split | (
            (lvl >= lvl_max) & (jnp.arange(len(posz)+1, dtype=jnp.int32) < npart+1)
        )

        stats_callback(
            "allocation", AllocStats.record_leaf_regularization, lvl_max, num_pre, jnp.sum(flag_split)
        )

    nfilled = jnp.sum(flag_split)

    flag_split = flag_split + raise_if(nfilled > alloc_size,
        "Tree-Leaf allocation too small (need: {need}, have: {have}).\n"
        "Hint: Increase alloc_fac_nodes or max_leaf_size",
        need=nfilled, have=alloc_size, fix="alloc_fac_nodes"
    )

    splits = jnp.where(flag_split, size=alloc_size, fill_value=npart)[0].astype(jnp.int32)

    return splits

@jitable()
def determine_znode_boundaries(posz: jax.Array, block_size: int = 64, nleaves: jnp.array = None) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Builds a Z-order tree from positions"""
    if nleaves is None:
        nleaves = jnp.array(len(posz), dtype=jnp.int32)
    nleaves = jnp.asarray(jnp.minimum(len(posz), nleaves), dtype=jnp.int32)

    info = LevelInfo(posz.shape[-1], posz.dtype)
    
    # Set domain boundaries to behave like infinities
    # Note that this is fine for multi-GPU, because we ensure in advance that no
    # top-node intersects the boundary.
    pos_bound = jnp.full((2,posz.shape[-1]), jnp.nan, dtype=posz.dtype)

    out_types = (jax.ShapeDtypeStruct((posz.shape[0]+1,), jnp.int32),)*3
    lvl, lbound, rbound = jax.ffi.ffi_call("FindNodeBoundaries", out_types)(
        posz, pos_bound, nleaves, block_size=np.uint64(block_size),
        lvl_max = np.int32(info.max_lvl()), lvl_invalid = np.int32(-2000)
    )

    return lvl, lbound, rbound

@jitable(static_argnames=("block_size", "result", "upper_extent"))
def get_node_geometry(posz: jax.Array, lbound: jax.Array, rbound: jax.Array, 
                      num: jax.Array | None = None, block_size: int = 64, 
                      result: str = "lvl_cent_ext", upper_extent: bool = False
                      ) -> Tuple[jax.Array, jax.Array, jax.Array]:
    assert lbound.shape == rbound.shape
    lbound = jnp.asarray(lbound, dtype=jnp.int32)
    rbound = jnp.asarray(rbound, dtype=jnp.int32)

    mode_flags = 0

    if "lvl" in result:
        mode_flags += 1
    if "cent" in result:
        mode_flags += 2
    if "ext" in result:
        mode_flags += 4

    if num is None:
        num = jnp.array(len(lbound), dtype=jnp.int32)
    else:
        num = jnp.asarray(num, dtype=jnp.int32)

    def rlen(flag):
        return lbound.shape[0] if flag else 1

    out_types = (
        jax.ShapeDtypeStruct((rlen("lvl" in result),), jnp.int32),
        jax.ShapeDtypeStruct((rlen("cent" in result), posz.shape[-1]), posz.dtype),
        jax.ShapeDtypeStruct((rlen("ext" in result), posz.shape[-1]), posz.dtype)
    )

    rdict = {}
    
    rdict["lvl"], rdict["cent"], rdict["ext"] = jax.ffi.ffi_call("GetNodeGeometry", out_types)(
        jax.lax.stop_gradient(posz), jax.lax.stop_gradient(lbound), 
        jax.lax.stop_gradient(rbound), jax.lax.stop_gradient(num), 
        block_size=np.uint64(block_size),
        lvl_invalid=np.int32(-2000), mode_flags=np.uint32(mode_flags), upper_extent=upper_extent
    )

    res = []
    for key in result.split("_"):
        res.append(rdict[key])

    if len(res) == 1:
        return res[0]
    else:
        return tuple(res)

def distr_boundary_extend(posz, npart=None, block_size: int = 64):
    rank, ndev, axis_name = get_rank_info()

    if npart is None:
        npart = jnp.sum(~jnp.isnan(posz[...,0]))

    info = LevelInfo(dim=posz.shape[-1], dtype=posz.dtype)

    nlevels = info.max_lvl() - info.min_lvl() + 1
    out_types = (jax.ShapeDtypeStruct((nlevels,), jnp.int32),)

    npart = jnp.asarray(npart, dtype=jnp.int32)
    irange = jnp.array([0, npart], dtype=jnp.int32)

    # Distance from the left boundary where each levels node ends
    xleft = send_to_right(posz[npart-1], axis_name, invalid_float=-jnp.inf)
    ext_lr = jax.ffi.ffi_call("GetBoundaryExtendPerLevel", out_types)(
        jax.lax.stop_gradient(xleft), jax.lax.stop_gradient(irange), jax.lax.stop_gradient(posz), 
        block_size=np.uint64(block_size), left=True,
        lvl_min=np.int32(info.min_lvl()), lvl_max=np.int32(info.max_lvl())
    )[0]

    # Distance from the right boundary where each levels node starts
    xright = send_to_left(posz[0], axis_name, invalid_float=jnp.inf)
    ext_rl = jax.ffi.ffi_call("GetBoundaryExtendPerLevel", out_types)(
        jax.lax.stop_gradient(xright), jax.lax.stop_gradient(irange), jax.lax.stop_gradient(posz), 
        block_size=np.uint64(block_size), left=False,
        lvl_min=np.int32(info.min_lvl()), lvl_max=np.int32(info.max_lvl())
    )[0]

    ext_rr = send_to_left(ext_lr, axis_name, invalid_int=0)
    ext_ll =  send_to_right(ext_rl-npart, axis_name, invalid_int=0)

    return ext_ll, ext_lr, ext_rl, ext_rr

@jitable(smap={'in_specs': (P(-1), None, P(-1), P(-1), None, None)})
def zsort_and_tree(
        part: Pos,
        cfg_tree: TreeConfig | None = None,
        data: Any | None = None,
        ptype: jax.Array | None = None,
        num_types: int | None = None,
        shrink: bool = True
    ) -> Tuple[Pos, TreeHierarchy]:
    """Brings particles into z-order and creates a tree hierarchy.

    In the multi-GPU scenario, particles may be communicated and their balance adjusted
    to ensure that top-level nodes don't cross domain boundaries.

    For multi-type trees, please use :func:`zsort_and_tree_multi_type`

    Args:
        part: position array or dataclass
        cfg_tree: low-level configuration options
        data: optional: additional particle data that will be carried along through sorting
            and communication. Can be a pytree and will be provided as an additional output
        ptype: optional, a type-index per particle to distinguish particle types in tree
        num_types: number of particle types
        shrink: if False, always return 3 three outputs
    """
    if cfg_tree is None:
        cfg_tree = TreeConfig()
    # A one-device shard map needs neither redistribution nor domain adjustment.
    in_smap = in_shard_map_context() and get_rank_info()[1] > 1

    npart_tot = get_num_total(part, default_to_length=not in_smap)
    dt = (data, ptype)

    if in_smap:
        partz, dtz = distr_zsort(part, data=dt, nsamp=cfg_tree.nsamp)
    else:
        partz, isort = zsort(part)
        dtz = tree_map_by_len(lambda x: x[isort], dt, len(get_pos(partz)))

    if in_smap:
        top_node_size = _define_tree_level_node_sizes(npart_tot, cfg_tree)[-1]
        partz, dtz, lvl_bound = adjust_domain_for_nodesize(partz, top_node_size, dataz=dtz)
    else:
        lvl_bound = None

    if ptype is None:
        th = build_tree_hierarchy(partz, cfg_tree, lvl_bound=lvl_bound)
    else:
        th = build_tree_hierarchy(
            partz, cfg_tree, lvl_bound=lvl_bound, ptype=dtz[1], num_types=num_types
        )

    out_part = [partz]
    if (data is not None) or not shrink:
        out_part.append(dtz[0])
    if (ptype is not None) or not shrink:
        out_part.append(dtz[1])
    
    return (*out_part, th)

@jitable(smap={'in_specs': (P(-1), None, P(-1))})
def zsort_and_tree_multi_type(
        part: Tuple[Pos, ...],
        cfg_tree: TreeConfig | None = None,
        data: Any | None = None
    ) -> Tuple[Tuple[Pos, ...], TreeHierarchy]:
    """Builds a tree with multiple particle types
    
    The tree's leaf-to-particle splits :paramref:`jztree.data.TreeHierarchy.ispl_l2p_per_type`
    will be defined separately for each type. 

    Args:
        part: tuple of particle arrays of different types
        cfg_tree: config object controlling tree structure and allocation
        data: additional particle data to be carried along
    Returns:
        (partz, th) -- sorted particles and tree hierarchy. If :paramref:`data` is provided 
        additionally returns the sorted data.
    """
    if cfg_tree is None:
        cfg_tree = TreeConfig()
    num_types = len(part)
    size_of_type = tuple(len(get_pos(p)) for p in part)
    num_of_type = jnp.array(tuple(get_num(p) for p in part), dtype=jnp.int32)
    
    if data is not None:
        part_stacked, data_stacked = concatenate_pytrees(tuple(zip(part, data)), num_of_type)
    else:
        part_stacked = concatenate_pytrees(part, num_of_type)
        data_stacked = None
    
    if hasattr(part_stacked, "num"):
        part_stacked.num = jnp.sum(num_of_type)
    if hasattr(part_stacked, "num_total"):
        part_stacked.num_total = sum(get_num_total(p, default_to_length=True) for p in part)

    ptype = inverse_of_splits(cumsum_starting_with_zero(num_of_type), len(get_pos(part_stacked)))

    partz_stacked, dataz_stacked, ptypez, th = zsort_and_tree(
        part_stacked, cfg_tree=cfg_tree, data=data_stacked, ptype=ptype, num_types=num_types,
        shrink=False
    )

    part_data_z, num_of_type = separate_pytrees(
        (partz_stacked, dataz_stacked), ptypez, out_sizes=size_of_type, num=get_num(partz_stacked)
    )
    partz, dataz = tuple(zip(*part_data_z)) # transpose
    # The types were sorted together, but each one is returned in an array of its input length:
    # after a distributed sort a rank may hold more particles of one type than fit into it.
    tokens = [raise_if(n > size_of_type[t],
        "The particles of type " + str(t) + " do not fit into their (padded) input array after "
        "the domain decomposition (need: {need}, have: {have})",
        need=n, have=size_of_type[t], fix="padding"
    ) for t, n in enumerate(num_of_type)]
    # Every count depends on every check: an unused count (e.g. the queries when only the
    # sources receive results) would otherwise let the compiler drop its check.
    token = sum(tokens[1:], tokens[0])
    num_of_type = [n + token for n in num_of_type]
    if hasattr(partz_stacked, "num"):
        partz = tuple(replace(partz[t], num=num_of_type[t]) for t in range(num_types))

    if data is not None:
        return partz, dataz, th
    else:
        return partz, th

@jitable(static_argnames=('kahan_summation', 'block_size'))
def center_of_mass(ispl: jax.Array, part: PosMass, kahan_summation: bool = True, block_size=32
                   ) -> PosMass:
    """Computes the center of mass of the nodes in the tree plane"""
    assert part.pos.dtype == jnp.float32
    assert part.pos.ndim == 2
    ispl = jnp.asarray(ispl, dtype=jnp.int32)

    dim = part.pos.shape[-1]
    out_xcent = jax.ShapeDtypeStruct((ispl.size-1, dim + 1), part.pos.dtype)

    mass = jnp.broadcast_to(part.mass, part.pos.shape[:-1])

    xm = jax.ffi.ffi_call("CenterOfMass", (out_xcent,))(
        ispl, part.pos, mass,
        kahan = kahan_summation,
        block_size=np.uint64(block_size)
    )[0]

    xm = pcast_like(xm, like=part.pos)

    return PosMass(pos=xm[...,:dim], mass=xm[...,dim])


# ------------------------------------------------------------------------------------------------ #
#                                       Domain Decomposition                                       #
# ------------------------------------------------------------------------------------------------ #

@jitable(static_argnames=('nsamp', 'equalize'), smap={'in_specs': (P(-1), P(-1), None, None)}, jit=False)
def distr_zsort(part: Pos, data: Any | None = None, nsamp: int = 1024, equalize: bool = True):
    rank, ndev, axis_name = get_rank_info()

    # if ndev == 1:
    #     return zsort(part)[0]

    pos = get_pos(part)
    if len(pos) >= 2**31:
        raise ValueError(f"Particle capacity {len(pos)} exceeds the signed int32 limit "
                         "of 2147483647 per rank (including padding). Use more GPUs or fewer particles.")
    numtot = get_num_total(part)
    if numtot >= ndev*len(pos):
        raise ValueError(f"Particles ({numtot}/{ndev*len(pos)}) appear to be not padded... Please"
                         " use jztree.data.pad_particles to leave some space for communication,"
                         " or set extra_pad_fac (e.g. 0.1) on the kNN/FoF config!")
    
    # Sample based domain decomposition
    key = jax.random.key(0)
    isamp = jax.random.randint(key, shape=(nsamp,), minval=0, maxval=get_num(part))
    posall = jax.lax.all_gather(pos[isamp], axis_name=axis_name, tiled=True)
    xpivot = zsort(posall)[0][nsamp::nsamp]
    xpivot = jnp.pad(xpivot, ((1,1), (0,0)), constant_values=jnp.inf).at[0].set(-jnp.inf)

    # Now organize and determine which chunks need to be send to each rank
    irank = search_sorted_z(xpivot, part.pos)-1
    (part, data), dev_spl = all_to_all_with_irank(
        irank, (part, data), num=part.num, fix="padding"
    )
    
    part.num = dev_spl[-1]

    partz, idz = zsort(part)
    dataz = tree_map_by_len(lambda x: x[idz], data, len(get_pos(partz)))

    stats_callback("allocation", AllocStats.record_filled_sort, dev_spl[-1], len(part.pos))

    if equalize:
        # We have posz globally and locally in z-order now
        # Let's do another communication step to improve the balance
        with jax.enable_x64():
            spl_have = global_splits(jnp.astype(partz.num, jnp.int64), axis_name=axis_name)
            spl_target = (jnp.arange(0, ndev+1, dtype=jnp.int64) * (numtot // ndev)).at[-1].set(numtot)
            spl_send = jnp.clip(spl_target - spl_have[rank], 0, partz.num).astype(jnp.int32)

        (partz, dataz), dev_spl = all_to_all_with_splits(
            (partz, dataz), spl_send, fix="padding",
        )
        partz.num = dev_spl[-1]

    return partz, dataz

@jitable(static_argnames=('max_node_size',))
def adjust_domain_for_nodesize(partz: Pos, max_node_size: int, dataz: Any | None = None):
    """Shifts particles so that nodes with size <= max_node_size always lie on a single GPU"""
    rank, ndev, axis_name = get_rank_info()

    npart, ntot = get_num(partz), get_num_total(partz)
    
    if max_node_size >= ntot*0.5/ndev:
        raise ValueError(f"Topnodes are dangerously large: size={max_node_size} npart={ntot/ndev}\n"
                          "Hint: increase stop_coarsen for more/smaller topnodes.")
    if ntot/ndev > 2**30:
        raise ValueError(f"Domain adjustment requires at most {2**30} particles per rank on average "
                         f"for its int32 indexing; got {ntot}/{ndev} = {ntot/ndev}. "
                         "Use more GPUs or fewer particles.")

    ext_ll, ext_lr, ext_rl, ext_rr = distr_boundary_extend(get_pos(partz), npart=npart)
    # Size of the boundary node is ext_lr - ext_ll (ext_ll <= 0 reaches into the left neighbour). At the
    # coarsest levels it spans both full domains, which can exceed int32 (2^30 - (-2^30) = 2^31 at
    # 2^30 particles/device) and wrap negative. Compare without forming the difference.
    ilvl_max = jnp.max(
        jnp.where(ext_lr <= ext_ll + max_node_size, jnp.arange(len(ext_lr), dtype=jnp.int32), -1)
    )

    npshift = ext_lr[ilvl_max]

    (partz, dataz), npart = shift_particles_left(
        (partz, dataz), npshift, max_send=max_node_size, npart=npart
    )
    partz.num = npart

    stats_callback("allocation", AllocStats.record_filled_domain, partz.num, len(partz.pos))

    # Find the level of the new boundary
    posz = get_pos(partz)

    xr = send_to_left(posz[0], axis_name)
    xl = send_to_right(posz[npart-1], axis_name)

    lvl_bound = get_node_geometry(
        jnp.array([xl, posz[0], posz[npart-1], xr], dtype=posz.dtype),
        lbound=jnp.array([0,2], dtype=jnp.int32), rbound=jnp.array([2,4], dtype=jnp.int32), num=2,
        result="lvl"
    )

    return partz, dataz, lvl_bound

# ------------------------------------------------------------------------------------------------ #
#                                      Tree Building Functions                                     #
# ------------------------------------------------------------------------------------------------ #

def _estimate_node_number(npart, max_node_size, alloc_fac=1.):
    """Gives an estimate of the number of nodes
    
    Assumes that particles are grouped in z-order into nodes that have <= node_size particles each.
    """
    # Since most nodes with size <= max_node_size/2 can be grouped, we generally get a reasonably 
    # safe estimate by dividing node_size/2. However, the estimate is not totally guaranteed, since
    # imbalanced distributions may require some nodes with size >= max_node_size/2 may block
    # multiple nodes with size <= max_node_size/2 from being summarized.
    return int(div_ceil(npart*alloc_fac, np.maximum(max_node_size//2, 1))) + 1

def _define_tree_level_node_sizes(npart: int, cfg_tree: TreeConfig):
    max_num_leaves = _estimate_node_number(npart, cfg_tree.max_leaf_size)

    nlevels = np.log(max_num_leaves / cfg_tree.stop_coarsen) / np.log(cfg_tree.coarse_fac)
    nlevels = np.maximum(int(np.ceil(nlevels)), 1)

    node_sizes = [int(cfg_tree.max_leaf_size * (cfg_tree.coarse_fac ** i)) for i in range(0, nlevels)]

    return node_sizes

def _splits_per_type(spl, ptype, num_types, npart):
    spls = []
    for t in range(num_types):
        prefix = cumsum_starting_with_zero(
            (ptype == t) & (jnp.arange(len(ptype), dtype=jnp.int32) < npart)
        )
        spls.append(prefix[spl])
    return jnp.stack(spls, axis=0)

def _define_split_hierarchy(
        posz: jax.Array,
        node_sizes: Tuple[int],
        alloc_size: int,
        npart: int | None = None,
        ptype: jax.Array | None = None,
        num_types: int | None = None,
        lvl_bound = None,
        cfg_reg: RegularizationConfig | None = None
    ) -> Tuple[jax.Array, PackedArray, PackedArray]:
    """Finds the splitting point of the tree hierarchy

    returns
      ispl: the splitting points of leafs in the particle array
      ispl_n2n: a PackedArray that defines the node to node splitting points per level
      ispl_n2l: a PackedArray that defines the node to leaf splitting points per level
    """
    nlevels = len(node_sizes)

    if lvl_bound is None:
        lvl_max = LevelInfo(posz.shape[-1], posz.dtype).max_lvl()
        lvl_bound = (lvl_max, lvl_max)
    if npart is not None:
        npart = jnp.asarray(npart, dtype=jnp.int32)
    lvl_bound = jnp.asarray(lvl_bound, dtype=jnp.int32)
    
    ispl = detect_leaf_boundaries(
        posz, ptype=ptype, num_types=num_types,
        leaf_size=node_sizes[0], npart=npart, alloc_size=alloc_size, lvl_bound=lvl_bound,
        cfg_reg=cfg_reg
    )

    nleaves = jnp.argmax(ispl)
    lvl, lbound, rbound = determine_znode_boundaries(posz[ispl[:-1]], nleaves=nleaves)

    if ptype is not None:
        # If we have multiple types, we require that the number per type does not exceed a maximum
        ispl_per_type = _splits_per_type(ispl, ptype, num_types, npart)
        npart_if_not_split = jnp.max(ispl_per_type[:,rbound] - ispl_per_type[:,lbound], axis=0)
    else:
        npart_if_not_split = ispl[rbound] - ispl[lbound]
        ispl_per_type = ispl.reshape((1,) + ispl.shape)

    # At each level of the hierarchy, the active nodes are determined by the node sizes
    is_spl_on_level = npart_if_not_split[None,:] > jnp.array(node_sizes, dtype=jnp.int32)[:,None]
    # Additionally we need to activate domain boundary nodes that lie above the boudary level
    is_spl_on_level = is_spl_on_level | ((lbound <= 0) & (lvl > lvl_bound[0]))
    is_spl_on_level = is_spl_on_level | ((rbound >= nleaves) & (lvl > lvl_bound[1]))

    # Level 0 consists of the leaves: every boundary found by detect_leaf_boundaries is a split.
    # (The size criterion above describes the coarser levels. Applying it to the leaves could
    # drop boundaries that the leaf detection kept and remove leaves from the hierarchy.)
    is_spl_on_level = is_spl_on_level.at[0].set(jnp.arange(len(lvl), dtype=jnp.int32) <= nleaves)

    if cfg_reg is not None: # optionally regularize nodes by a maximum extent per level
        # leaves were already regularized, so let's keep them all:
        new_is_spl = [is_spl_on_level[0]]

        lvl_up = jnp.minimum(lvl[lbound], lvl[rbound]) - 1 # use upper level in this calculation

        for i in range(1, nlevels):
            is_node = (~is_spl_on_level[i]) & is_spl_on_level[i,lbound] & is_spl_on_level[i,rbound]
            is_node = is_node & (jnp.arange(len(lvl), dtype=jnp.int32) < nleaves)

            linfo = LevelInfo(dim=posz.shape[-1], dtype=posz.dtype)
            lvl_max = find_regularization_level(
                lvl_up, linfo, weights=jnp.where(is_node, npart_if_not_split, 0),
                max_vol_fac=cfg_reg.max_volume_fac, min_percentile=cfg_reg.regularize_percentile
            )

            new = is_spl_on_level[i] | (
                (lvl > lvl_max) & (jnp.arange(len(lvl), dtype=jnp.int32) <= nleaves)
            )

            # rank = jax.lax.axis_index("gpus")
            # jax.debug.log("r {} lv {}, lvmax {} isnode {}", rank, i, lvl_max, jnp.mean(is_node))

            stats_callback(
                "allocation", AllocStats.record_node_regularization, 
                jnp.sum(is_spl_on_level[i]), jnp.sum(new)
            )

            new_is_spl.append(new)
        
        is_spl_on_level = jnp.array(new_is_spl, dtype=jnp.bool)

    # Every plane needs both domain endpoints, even if its size threshold exceeds all
    # particles of either type. Otherwise a coarse plane can contain no splits at all.
    boundary = jnp.arange(len(lvl), dtype=jnp.int32)
    is_spl_on_level = is_spl_on_level | (boundary == 0) | (boundary == nleaves)

    # Calculate a prefix accross hierarchy levels to densly stack the nodes later
    offsets = jnp.cumsum(is_spl_on_level.flatten(), dtype=jnp.int32).reshape(is_spl_on_level.shape)
    level_spl = jnp.pad(offsets[:,-1], (1,0), constant_values=np.int32(0)) # save level start/end points
    nnodes_on_level = level_spl[1:] - level_spl[:-1] - 1 # -1 since splits are always 1 larger than nodes

    # Check that the allocation is big enough
    level_spl = level_spl + raise_if(level_spl[-1] > alloc_size,
        "Tree-node allocation too small (need: {need}, have: {have}).\n"
        "Hint: Increase alloc_fac_nodes, max_leaf_size or coarse_fac",
        need=level_spl[-1], have=alloc_size, fix="alloc_fac_nodes"
    )

    stats_callback("allocation", AllocStats.record_filled_nodes, level_spl[-1], alloc_size)

    # correct offsets to exclude the element at hand and invalidate inactive elements:
    offsets = jnp.where(is_spl_on_level, offsets - is_spl_on_level, alloc_size).astype(jnp.int32)
    
    # node-to-leaf relation is given by the leaf that is active at the node location
    ispl_n2l = jnp.zeros(alloc_size, dtype=jnp.int32).at[offsets].set(offsets[0:1,:])
    ispl_n2l = PackedArray.from_data(ispl_n2l, level_spl, fill_values=nnodes_on_level[0])

    # node-to-node relation is given by the last level node that is active at the node location
    # for the leaf-level we insert the leaf to particle relation here
    ilevel = jnp.arange(nlevels, dtype=jnp.int32)
    value = jnp.where(ilevel[:,None] == 0, ispl, offsets[ilevel-1,:] - level_spl[ilevel-1,None])
    ispl_n2n = jnp.zeros(alloc_size, dtype=jnp.int32).at[offsets].set(value.astype(jnp.int32))
    # out of bounds access shall give nnodes of next smaller level (or npart for leaves):
    fill_val = jnp.pad(nnodes_on_level[:-1], (1,0), constant_values=ispl[-1])
    ispl_n2n = PackedArray.from_data(ispl_n2n, level_spl, fill_values=fill_val)
    
    return ispl, ispl_per_type, ispl_n2l, ispl_n2n

def _get_tree_mass_centers(part: PosMass, ispl_n2n: PackedArray) -> Tuple[PackedArray, PackedArray]:
    prop_array_spl = cumsum_starting_with_zero(ispl_n2n.ispl[1:] - ispl_n2n.ispl[:-1] - 1)

    def handle_mcent_level(i, carry):
        node_mcent, node_mass, posm = carry
        posm = center_of_mass(ispl_n2n.get(i, size=len(posm.mass)+1), posm)
        node_mass = node_mass.set(i, posm.mass, num=ispl_n2n.num(i)-1)
        node_mcent = node_mcent.set(i, posm.pos, num=ispl_n2n.num(i)-1)
        return node_mcent, node_mass, posm
    
    posm = center_of_mass(ispl_n2n.get(0), part)
    npos = PackedArray.from_data(posm.pos, ispl=prop_array_spl, fill_values=jnp.nan)
    node_mass = PackedArray.from_data(posm.mass, ispl=prop_array_spl, fill_values=jnp.nan)

    node_mcent, node_mass, _ = jax.lax.fori_loop(
        1, ispl_n2n.nlevels(), handle_mcent_level, (npos, node_mass, posm)
    )

    return node_mcent, node_mass

@jitable(static_argnames=('leaf',))
def _reduce_node_bounds(data, splits, num_nodes, *, leaf=False):
    assert data.ndim == 2 and splits.ndim == 1
    assert data.dtype in (jnp.float32, jnp.float64)
    dim = data.shape[1] if leaf else data.shape[1] // 2
    shape = jax.ShapeDtypeStruct((len(splits)-1, 2*dim), data.dtype)
    bounds = jax.ffi.ffi_call("ReduceNodeBounds", shape)(
        jnp.asarray(splits, dtype=jnp.int32), data,
        jnp.asarray(num_nodes, dtype=jnp.int32).reshape(1),
        leaf=bool(leaf), dim=np.int32(dim), block_size=np.uint64(128))
    return pcast_like(bounds, data)



def _reconstruct_morton_centers(bounds, level, num):
    shape = bounds.shape[:-1] + (bounds.shape[-1] // 2,)
    result = jax.ffi.ffi_call(
        "ReconstructMortonCenters", jax.ShapeDtypeStruct(shape, bounds.dtype))(
            bounds, jnp.asarray(level, dtype=jnp.int32),
            jnp.asarray(num, dtype=jnp.int32).reshape(1), block_size=np.uint64(128))
    return pcast_like(result, bounds)


def _get_bounding_boxes(pos, ispl_n2n: PackedArray, prop_spl: jax.Array):
    """Reduce particle bounds at leaves, then child bounds at each parent plane."""
    size = ispl_n2n.size() - 1
    shape = (ispl_n2n.size() - ispl_n2n.nlevels(), 2*pos.shape[-1])
    bounds = PackedArray.from_data(jnp.full(shape, jnp.nan, dtype=pos.dtype),
                                   prop_spl, fill_values=jnp.nan)
    data = pos
    for level in range(ispl_n2n.nlevels()):
        num = ispl_n2n.num(level)-1
        data = _reduce_node_bounds(data, ispl_n2n.get(level, size+1), num, leaf=level == 0)
        bounds = bounds.set(level, data, num=num)
    return bounds


@jitable()
def build_tree_hierarchy(
        partz: PosMass | jax.Array,
        cfg_tree: TreeConfig,
        lvl_bound: jax.Array | None = None,
        ptype: jax.Array | None = None,
        num_types: jax.Array | None = None
    ) -> TreeHierarchy:
    """Builds a tree hierarchy from z-order positions

    The zeroth level of the tree corresponds to leaves, which contain multiple particles.
    Nodes (and leaves) are selected so that they are as big as possible while not containing more
    than a maximum number of particles that starts at cfg_tree.max_leaf_size and increases per level
    by a factor cfg_tree.coarse_fac.
    
    Nodes are parameterized through a set of splits. For example the particles that lie in the leaf
    with index i are given py part[ispl_n2n.get(level=0)[i]: ispl_n2n.get(level=0)[i+1]]
    The ith node of level n contain all level n-1 nodes in the range :
    ispl_n2n.get(n)[i]: ispl_n2n.get(n)[i+1]

    In jax memory size needs to be known at compile time, but the required number of nodes is 
    data dependent on each level. To limit the number of allocations that we need to predict, we
    use the PackedArray class, that helps us to stack multiple different levels into a single
    continguous array, but to access it "almost" as if they were separate arrays.

    It is recommend to use the :func:`zsort_and_tree` interface -- especially for Multi-GPU,
    since the particle distribution needs to be adjusted to acommodate nodes.
    """
    rank, ndev, axis_name = get_rank_info()

    partz = jax.lax.stop_gradient(partz)
    posz = get_pos(partz)
    npart_tot = get_num_total(partz, default_to_length=not in_shard_map_context())
    np_per_dev = npart_tot // ndev # static estimate of number of unpadded-particles
    npart = get_num(partz, default_to_nancount=True)

    node_sizes = _define_tree_level_node_sizes(npart_tot, cfg_tree)

    # Reserve at least one node per plane and the traversal's super-root splits.
    alloc_size = max(2*len(node_sizes)+2,
                     _estimate_node_number(np_per_dev, cfg_tree.max_leaf_size, cfg_tree.alloc_fac_nodes))

    ispl_l2p, ispl_per_type, ispl_n2l, ispl_n2n = _define_split_hierarchy(
        posz, node_sizes, alloc_size, npart=npart,
        ptype=ptype, num_types=num_types,
        lvl_bound=lvl_bound,
        cfg_reg=cfg_tree.regularization
    )

    # We can handle all levels at once for node geometry:
    ispl_n2p = ispl_l2p[ispl_n2l.data] # node to particle relation
    lvl = get_node_geometry(
        posz, ispl_n2p[:-1], ispl_n2p[1:], num=ispl_n2l.nfilled()-1, result="lvl"
    )
    # However, the splits are discontinuous at level boundaries. We have to delete the extra entries
    lvl = jnp.delete(lvl, ispl_n2l.ispl[1:-1]-1, assume_unique_indices=True)

    # node property arrays are on each level one element smaller than the splitting point arrays
    prop_array_spl = cumsum_starting_with_zero(ispl_n2n.ispl[1:] - ispl_n2n.ispl[:-1] - 1)
    lvl = PackedArray.from_data(lvl, prop_array_spl, fill_values=-2000)
    bounds = _get_bounding_boxes(posz, ispl_n2n, prop_array_spl)

    if cfg_tree.mass_centered:
        assert hasattr(partz, "mass"), "To use mass centering, please provide PosMass input"
        nmass_cent, nmass = _get_tree_mass_centers(partz, ispl_n2n)
    else:
        nmass_cent, nmass = None, None

    size_leaves = _estimate_node_number(np_per_dev, cfg_tree.max_leaf_size)
    th = TreeHierarchy(
        size_leaves, ispl_n2n, ispl_n2l, ispl_per_type,
        lvl, bounds,
        mass = nmass, mass_cent = nmass_cent
    )
    
    return th

# ------------------------------------------------------------------------------------------------ #
#                                     Interaction List Helpers                                     #
# ------------------------------------------------------------------------------------------------ #

@jitable(static_argnames=('size_ilist', 'size_nodes'))
def _dense_interaction_list(nnodes: jax.Array, size_nodes: int, size_ilist: int,
                           node_range: jax.Array | None = None) -> InteractionList:
    """A dense interaction list where all nodes interact with all other nodes.

    size_ilist: size of the interaction list. (Required at compile time)
    nnodes: actual number of filled nodes (Can be dynamic, used to invalidating unused nodes)
    """
    if size_ilist >= 2**31:
        raise ValueError(f"Interaction-list capacity {size_ilist} exceeds the signed int32 limit "
                         "of 2147483647. Use more GPUs or reduce alloc_fac_ilist if sufficient.")

    dtype = jnp.int32
    nnodes = jnp.asarray(nnodes, dtype=dtype)
    if node_range is not None:
        node_range = jnp.asarray(node_range, dtype=dtype)

    idx = jnp.arange(size_ilist, dtype=dtype)
    if node_range is not None:
        # !!! Put some checks here!
        nint = nnodes*(node_range[1] - node_range[0])
        ilist = jnp.where(idx < nint, idx % nnodes, 0)
        node_idx = jnp.arange(size_nodes, dtype=dtype)
        ispl = cumsum_starting_with_zero((node_idx >= node_range[0]) & (node_idx < node_range[1])) * nnodes
    else:
        nint = nnodes*nnodes
        ilist = jnp.where(idx < nint, idx % nnodes, 0)
        ispl = jnp.minimum(jnp.arange(0, size_nodes+1, dtype=dtype) * nnodes, nint)

    ispl = ispl + raise_if(nnodes > size_nodes,
        "Top-level nodes do not fit into the node allocation (need: {need}, have: {have})\n"
        "Hint: Increase alloc_fac_nodes",
        need=nnodes, have=size_nodes, fix="alloc_fac_nodes"
    )
    ispl = ispl + raise_if(nint > size_ilist,
        "Top-level interactions do not fit into the interaction list (need: {need}, have: {have})"
        "\nHint: Increase alloc_fac_ilist",
        need=nint, have=size_ilist, fix="alloc_fac_ilist"
    )

    stats_callback("allocation", AllocStats.record_filled_interactions, nint, size_ilist)
    
    return verify_ilist(InteractionList(ispl=ispl, isrc=ilist))

@jitable(static_argnames=('size_ilist', 'size_super'))
def grouped_dense_interaction_list(nnodes: jax.Array | int, size_ilist: int,
                                   ngroup: int = 32, size_super: int | None = None,
                                   node_range: jax.Array | None = None,
                                   dtype=jnp.int32
                                   ) -> Tuple[jax.Array, InteractionList, jax.Array]:
    """Defines an all-to-all interaction list over super-nodes and a super-node to node relation

    This is useful for evaluating all-to-all interactions in a grouped manner on GPU

    Args:
        nnodes: number of top-level nodes
        size_ilist: allocation size of the interaction list
        ngroup: how many top-level nodes should be summarized into one super node
        size_super: size of the super-node allocation
        node_range: can be provided to only include receiving nodes in this range, (but
            source nodes on the full domain. Useful for multi-GPU scenarios)
        dtype: data-dtype of the interaction list. So far only int32 supported.
    Returns:
        A tuple (spl_super, ilist, nsuper_nodes) containing the super node splitting
        points, the interaction list and the number of super nodes.
    """
    nnodes, ngroup = jnp.astype(nnodes, dtype), jnp.astype(ngroup, dtype)

    if size_super is None: # if not provided, guarantee a sufficient allocation
        size_super = np.ceil(np.sqrt(size_ilist)).astype(np.int64) + 2
    
    # define the super node to node relation
    if node_range is None:
        nsuper_nodes = div_ceil(nnodes, ngroup)
        nint = nsuper_nodes*nsuper_nodes
        spl_super = jnp.minimum(jnp.arange(size_super+1,dtype=dtype) * ngroup, nnodes)
        ispl = jnp.minimum(jnp.arange(size_super+1,dtype=dtype) * nsuper_nodes, nint)
    else:
        node_range = jnp.astype(node_range, dtype)
        super_range = node_range // ngroup
        # In this case we only evaluate receiving nodes that lie inside of the node_range
        # further, we have to make sure that spl_super splits at our indices
        nsuper_nodes = div_ceil(nnodes, ngroup) + 2
        spl_super = jnp.minimum(jnp.arange(size_super+1,dtype=dtype) * ngroup, nnodes)
        spl_super = jnp.insert(spl_super, super_range + 1, node_range)

        valid = (spl_super[:-1] >= node_range[0]) & (spl_super[1:] <= node_range[1])
        valid = valid & (spl_super[1:] > spl_super[:-1]) # may have some 0 nodes due to way we inserted
        ispl = cumsum_starting_with_zero(jnp.where(valid, nsuper_nodes, 0).astype(dtype))
        nint = ispl[-1]

    nsuper_nodes = nsuper_nodes + raise_if(nint > size_ilist,
        "Top-level interactions do not fit into the interaction list (need: {need}, have: {have})"
        "\nHint: Increase alloc_fac_ilist",
        need=nint, have=size_ilist, fix="alloc_fac_ilist"
    )
    
    idx = jnp.arange(size_ilist, dtype=dtype)
    ilist = jnp.where(idx < nint, idx % nsuper_nodes, 0)

    ilist = verify_ilist(InteractionList(ispl=ispl, isrc=ilist))

    stats_callback("allocation", AllocStats.record_filled_interactions, nint, size_ilist)

    return spl_super, ilist, nsuper_nodes

def _linearly_grouped(num, size, ngroup=32):
    num = jnp.asarray(num, dtype=jnp.int32)
    num_sup = div_ceil(num, ngroup)
    return jnp.minimum(jnp.arange(size+1, dtype=jnp.int32) * ngroup, num), num_sup

def distr_grouped_dense_interaction_list(
        num_local: int, size: int, size_ilist: int, size_ids: int | None = None, only_geq: bool = False,
        separate_query_and_source_indices: bool = False,
        ) -> Tuple[jax.Array, InteractionList, jax.Array]:
    rank, ndev, axis_name = get_rank_info()

    if size_ids is None:
        size_ids = size

    spl, nsuper = _linearly_grouped(num_local, size, ngroup=32)

    nper_rank = jax.lax.all_gather(nsuper, axis_name)

    if only_geq:
        dev_spl = cumsum_starting_with_zero(nper_rank * (jnp.arange(ndev, dtype=jnp.int32) >= rank))
    else:
        dev_spl = cumsum_starting_with_zero(nper_rank)
    
    # Define a dense interaction list on top-nodes. By default, query and source
    # indices share the same requested-node index space. Some algorithms keep
    # only local query data and requested source data.
    if separate_query_and_source_indices:
        node_range = jnp.array([0, nsuper], dtype=jnp.int32)
    else:
        node_range = jnp.array([dev_spl[rank], dev_spl[rank+1]], dtype=jnp.int32)

    ilist = _dense_interaction_list(dev_spl[-1], size, size_ilist, node_range=node_range)
    ilist.ids = jnp.arange(size_ids, dtype=jnp.int32) - dev_spl[inverse_of_splits(dev_spl, size_ids)]
    ilist.dev_spl = dev_spl
    ilist.has_separate_query_and_source_indices = separate_query_and_source_indices

    return spl, ilist, nsuper

def _flag_interacting_nodes(
        ilist: InteractionList,
        flag_query_nodes: bool = True,
        block_size=64,
    ):
    if flag_query_nodes:
        size_flags = ilist.ispl.size - 1
    else:
        size_flags = ilist.ids.size
    outputs = (jax.ShapeDtypeStruct((size_flags,), jnp.uint8),)
    ispl = jnp.asarray(ilist.ispl, dtype=jnp.int32)
    isrc = jnp.asarray(ilist.isrc, dtype=jnp.int32)

    return jax.ffi.ffi_call("FlagInteractingNodes", outputs, vmap_method="sequential")(
        ispl, isrc,
        flag_query_nodes=bool(flag_query_nodes),
        block_size=np.uint64(block_size),
    )[0].astype(jnp.bool)

def simplify_interaction_list(
        ilist: InteractionList,
        always_keep: jax.Array | None = None,
                              ) -> InteractionList:
    """Reduces an interaction list to skip nodes that don't appear as receiving our
    source indices
    
    Useful in multi-GPU scenarios where many non-local nodes will not have any local interactions
    """
    flag = _flag_interacting_nodes(
        ilist,
        flag_query_nodes=not ilist.has_separate_query_and_source_indices,
    )

    if always_keep is not None:
        flag = flag | always_keep
    
    # create reduced id list
    prefix = cumsum_starting_with_zero(flag)

    reduced_ids = masked_scatter(flag, jnp.zeros_like(ilist.ids), prefix[:-1], ilist.ids)
    reduced_dev_spl = prefix[ilist.dev_spl]

    # Change the source labels and, for the shared query/source indexing
    # convention, the query offsets. With separate query/source indices, query
    # ispl already points into local query nodes and only sources are compressed.
    if ilist.has_separate_query_and_source_indices:
        ispl = ilist.ispl
    else:
        ispl = jnp.full(ilist.ispl.shape, ilist.ispl[-1], ilist.ispl.dtype).at[prefix].set(ilist.ispl)

    # do isrc = prefix[ilist.isrc], but faster:
    isrc = map_in_range(jnp.array((0, ilist.ispl[-1]), dtype=jnp.int32), ilist.isrc, prefix)

    ilist = InteractionList(
        ispl, isrc, rad2=ilist.rad2, ids=reduced_ids, dev_spl=reduced_dev_spl,
        has_separate_query_and_source_indices=ilist.has_separate_query_and_source_indices
    )
    
    return verify_ilist(ilist)
