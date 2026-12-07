from jztree.jax_ext import jitable
from typing import Literal
import numpy as np
from typing import Tuple
from dataclasses import fields, replace
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from .config import FofConfig, FofCatalogueConfig
from .data import Label, Link, FofNodeData, ParticleData, FofCatalogue, InteractionList
from .data import PackedArray, TreeHierarchy, Pos, get_num, verify_ilist, get_pos
from .data import pad_particles_by_fraction
from .tools import inverse_of_splits, cumsum_starting_with_zero, offset_sum, div_ceil
from .tools import bucket_prefix_sum, masked_to_dense
from .tree import zsort, grouped_dense_interaction_list, build_tree_hierarchy
from .tree import simplify_interaction_list, zsort_and_tree, distr_grouped_dense_interaction_list
from .comm import pytree_len, all_to_all_with_irank, all_to_all_request
from .jax_ext import empty_like
from .comm import comm_buffer_size, all_to_all_request_children, all_to_all_with_splits
from .comm import in_shard_map_context
from .jax_ext import pcast_vma, pcast_like, get_rank_info, tree_map_by_len
from .jax_ext import get_vma
from .checks import raise_if
from .stats import statistics, stats_callback, AllocStats

from jztree_cuda import ffi_fof
jax.ffi.register_ffi_target("FofNode2NodeCount", ffi_fof.FofNode2NodeCount(), platform="CUDA")
jax.ffi.register_ffi_target("FofNode2NodeInsert", ffi_fof.FofNode2NodeInsert(), platform="CUDA")
jax.ffi.register_ffi_target("FofLeaf2Leaf", ffi_fof.FofLeaf2Leaf(), platform="CUDA")
jax.ffi.register_ffi_target("InsertLinks", ffi_fof.InsertLinks(), platform="CUDA")
jax.ffi.register_ffi_target("NodeToChildLabel", ffi_fof.NodeToChildLabel(), platform="CUDA")

# ------------------------------------------------------------------------------------------------ #
#                                             FFI Calls                                            #
# ------------------------------------------------------------------------------------------------ #

@jitable(static_argnames=('boxsize', 'rlink', 'block_size'))
def _fof_node2node(
        ilist: InteractionList, spl_parent: jax.Array, node_data: jax.Array, node_igroup: jax.Array,
        rlink: float, boxsize: float = 0., block_size: int = 32
    ) -> Tuple[jax.Array, InteractionList]:
    assert ilist.ispl.shape[0] == spl_parent.shape[0], "Should both correspond to no. of nodes+1"
    assert len(node_data) == len(node_igroup), "Should both correspond to no. of children"
    if ilist.isrc.size >= 2**31:
        raise ValueError(f"Interaction-list capacity {ilist.isrc.size} exceeds the signed int32 limit "
                         "of 2147483647. Use more GPUs or reduce alloc_fac_ilist if sufficient.")
    ilist_ispl = jnp.asarray(ilist.ispl, dtype=jnp.int32)
    ilist_isrc = jnp.asarray(ilist.isrc, dtype=jnp.int32)
    spl_parent = jnp.asarray(spl_parent, dtype=jnp.int32)
    node_igroup = jnp.asarray(node_igroup, dtype=jnp.int32)
    
    size = len(node_data)

    # Two kernels: count the interactions per node, then insert them at the offsets of a prefix
    # sum in JAX. The allocation is checked in between, so no kernel can run out of space.
    dim = np.int32(node_data.shape[-1] // 2)
    node_igroup, counts = jax.ffi.ffi_call("FofNode2NodeCount", (
        jax.ShapeDtypeStruct((size,), jnp.int32), # node igroup
        jax.ShapeDtypeStruct((size+1,), jnp.int32), # interactions per node (shifted by one)
    ), input_output_aliases={4:0})(
        ilist_ispl, ilist_isrc, spl_parent, node_data, node_igroup,
        r2link=np.float32(rlink*rlink), boxsize=np.float32(boxsize),
        block_size=np.int32(block_size), dim=dim
    )
    node_igroup, counts = pcast_like((node_igroup, counts), like=ilist.isrc)
    node_ilist_spl = jnp.cumsum(counts, dtype=jnp.int32)

    n1, n2 = node_ilist_spl[-1], ilist.size()
    node_ilist_spl = node_ilist_spl + raise_if(n1 > n2,
        "The interaction list allocation is too small (need: {need}, have: {have})",
        need=n1, have=n2, fix="alloc_fac_ilist"
    )
    node_ilist_ioth = jax.ffi.ffi_call("FofNode2NodeInsert",
        jax.ShapeDtypeStruct((ilist.size(),), jnp.int32) # node-node ilist
    )(
        ilist_ispl, ilist_isrc, spl_parent, node_data, node_igroup, node_ilist_spl,
        r2link=np.float32(rlink*rlink), boxsize=np.float32(boxsize),
        block_size=np.int32(block_size), dim=dim
    )
    node_ilist_ioth = pcast_like(node_ilist_ioth, like=ilist.isrc)
    node_ilist = verify_ilist(InteractionList(node_ilist_spl, node_ilist_ioth))

    stats_callback("allocation", AllocStats.record_filled_interactions, n1, n2)

    return node_igroup, node_ilist

def _insert_links(igroup, iA, iB, num_links: jax.Array | None = None, block_size=64):
    igroup = jnp.asarray(igroup, dtype=jnp.int32)
    iA = jnp.asarray(iA, dtype=jnp.int32)
    iB = jnp.asarray(iB, dtype=jnp.int32)
    ngroups = len(igroup)
    if num_links is None:
        num_links = jnp.array(len(iA), dtype=jnp.int32)
    else:
        num_links = jnp.asarray(num_links, dtype=jnp.int32)
    
    out = (jax.ShapeDtypeStruct((ngroups,), jnp.int32),)

    igr_out = jax.ffi.ffi_call("InsertLinks", out, input_output_aliases={0:0})(
        igroup, iA, iB, num_links, block_size=np.int32(block_size)
    )[0]
    
    return pcast_like(igr_out, like=igroup)

@jitable(static_argnames=('size_child', 'rlink', 'block_size'))
def _node_to_child_label(igroup: jax.Array, bounds: jax.Array, spl: jax.Array,
                         rlink: float, num: int | None = None,
                         size_child: int | None = None,
                         flag_local: jax.Array | None = None,
                         block_size: int = 64) -> jax.Array:
    assert len(spl) == len(igroup) + 1 == len(bounds) + 1

    if size_child is None:
        size_child = igroup.size

    if flag_local is None:
        flag_local = jnp.ones(igroup.shape, dtype=jnp.bool)
    igroup = jnp.asarray(igroup, dtype=jnp.int32)
    spl = jnp.asarray(spl, dtype=jnp.int32)
    if num is not None:
        num = jnp.asarray(num, dtype=jnp.int32)

    outputs = (jax.ShapeDtypeStruct((size_child,), jnp.int32),)
    igroup_child = jax.ffi.ffi_call("NodeToChildLabel", outputs)(
        igroup, flag_local, bounds, spl, block_size=np.uint64(block_size),
        r2link=np.float32(rlink*rlink)
    )[0]

    if num is not None:
        igroup_child = jnp.where(jnp.arange(size_child, dtype=jnp.int32) < num, igroup_child, 0)

    return igroup_child

@jitable(static_argnames=('rlink', 'boxsize', 'alloc_fac_ilist'))
def _fof_dual_walk(th: TreeHierarchy, rlink: float, boxsize: float=0., alloc_fac_ilist: int = 128
                  ) -> Tuple[FofNodeData, InteractionList]:
    nplanes = th.num_planes()
    size = th.size()

    # initialize top-level interaction list
    spl, ilist, nsup = grouped_dense_interaction_list(
        th.lvl.num(nplanes-1), size_ilist=int(th.size_leaves*alloc_fac_ilist), ngroup=32, size_super=size
    )
    # Define super-node data
    igroup = jnp.arange(size, dtype=jnp.int32)
    spl_n2n = th.ispl_n2n.append(spl, nsup+1, fill_value=spl[-1], resize=True)
    spl_n2n.ispl = spl_n2n.ispl + raise_if(spl_n2n.nfilled() > spl_n2n.size(),
        "No space for top-level splits (need: {need}, have: {have})",
        need=spl_n2n.nfilled(), have=spl_n2n.size(), fix="alloc_fac_nodes"
    )

    # Infinite boxes prevent artificial supernodes from implying self-links.
    dim = th.bounds.data.shape[-1] // 2
    super_bounds = jnp.broadcast_to(
        jnp.repeat(jnp.array([-jnp.inf, jnp.inf], dtype=th.bounds.data.dtype), dim),
        (size, 2*dim))
    bounds = th.bounds.append(super_bounds, nsup, fill_value=jnp.nan, resize=True)

    def handle_level(i, carry):
        igroup, ilist = carry
        level = nplanes - 1 - i
        parent_spl = spl_n2n.get(level+1, size+1)

        igroup = _node_to_child_label(igroup, bounds.get(level+1, size), parent_spl,
                                      num=th.num(level), rlink=rlink)
        node_data = th.bounds.get(level, size)

        igroup, ilist = _fof_node2node(
            ilist, parent_spl, node_data, igroup, rlink=rlink, boxsize=boxsize
        )

        return igroup, ilist

    igroup, ilist = jax.lax.fori_loop(0, nplanes, handle_level, init_val=(igroup, ilist))
    
    node_data = FofNodeData(igroup, spl_n2n.get(0, size+1), bounds.get(0, size))

    return node_data, ilist

@jitable(static_argnames=('rlink', 'boxsize', 'block_size'))
def _fof_leaf2leaf(leaf_data: FofNodeData, ilist: InteractionList, posz: jax.Array,
                   rlink: float, boxsize: float = 0., block_size=32):
    assert len(leaf_data.spl) == len(ilist.ispl) == len(leaf_data.igroup)+1 == len(leaf_data.bounds)+1
    ilist_ispl = jnp.asarray(ilist.ispl, dtype=jnp.int32)
    ilist_isrc = jnp.asarray(ilist.isrc, dtype=jnp.int32)
    leaf_spl = jnp.asarray(leaf_data.spl, dtype=jnp.int32)

    part_igroup = _node_to_child_label(
        leaf_data.igroup, leaf_data.bounds, leaf_data.spl, rlink=rlink, size_child=len(posz),
        num=leaf_data.spl[-1]
    )
    part_igroup = jnp.asarray(part_igroup, dtype=jnp.int32)

    igroup = jax.ffi.ffi_call("FofLeaf2Leaf", (jax.ShapeDtypeStruct((len(posz),), part_igroup.dtype),))(
        ilist_ispl, ilist_isrc, leaf_spl, posz, part_igroup,
        r2link=np.float32(rlink*rlink), boxsize=np.float32(boxsize), block_size=np.int32(block_size)
    )[0]

    return igroup

# ------------------------------------------------------------------------------------------------ #
#                                         Helper Functions                                         #
# ------------------------------------------------------------------------------------------------ #

def _global_label_to_local_segment(labels: Label) -> jax.Array:
    """Map each global to the index of the first occurence of it"""
    # Note, currently the Fof self-linking detection can be wrong for index 0!
    pairs = labels.stacked()

    lab, indices, inv = jnp.unique(
        pairs, axis=0, size=len(pairs), return_index=True, return_inverse=True
    )
    
    return jnp.where(labels.igroup >= 0, indices[inv], labels.igroup)

def _masked_min_scatter(mask, arr, indices, values):
    indices = jnp.where(mask, indices, len(arr))

    # first we erase the initial value of arr at the update locations,
    # so we will only get the min of the updates
    arr = arr.at[indices].set(jnp.iinfo(arr.dtype).max)
    
    return arr.at[indices].min(values)

def _tree_where(condition: jax.Array, l1: Label, l2: Label) -> Label:
    return jax.tree.map(lambda x, y: jnp.where(condition, x, y), l1, l2)

def _label_min_max(l1: Label, l2: Label):
    lmax = _tree_where(l1 >= l2, l1, l2)
    lmin = _tree_where(~(l1 >= l2), l1, l2)
    return lmin, lmax

def fof_is_superset(igroup_sup, igroup, mask = None):
    """Checks whether every FoF group in igroup_sup is a superset of sets in igroup_low
    
    Useful for comparing different FoF implementations where labels may differ even when they
    represent the same groups.
    """
    # For this we need to check that if we link groups together as indicated by the super-grouping
    # that they are identical to the super groups

    # indicates the super group of each label in igroup
    label_map = jnp.zeros(len(igroup), dtype=jnp.int32).at[igroup].set(igroup_sup)
    
    if mask is None:
        return jnp.all(igroup_sup == label_map[igroup])
    else:
        return jnp.all((igroup_sup == label_map[igroup]) | ~mask)

# ------------------------------------------------------------------------------------------------ #
#                                        Distributed Linking                                       #
# ------------------------------------------------------------------------------------------------ #

@jitable()
def _distr_link_step(igroup: jax.Array, labels: Label, links: Link, nlinks: jax.Array
                           ) -> Tuple[jax.Array, Label, Link, jax.Array]:
    rank, ndev, axis_name = get_rank_info()
    dtype = igroup.dtype

    def contract(lA: Label, lB: Label):
        # Contracts labels as far as possible, given the locally available information
        # We do this step every time the local information may have changed

        lA = _tree_where(lA.irank == rank, labels[lA.igroup], lA)
        lB = _tree_where(lB.irank == rank, labels[lB.igroup], lB)
        are_local = (lA.irank == rank).astype(dtype) + (lB.irank == rank).astype(dtype)
        lmin, lmax = _label_min_max(lA, lB)
        return lmin, lmax, are_local

    # Communicate the links to the larger rank in the link
    send_rank = jnp.maximum(links.a.irank, links.b.irank)
    links, dev_spl = all_to_all_with_irank(
        send_rank, links, num=nlinks, axis_name=axis_name, copy_self=False, fix="alloc_fac_distr_links"
    )

    stats_callback("allocation", AllocStats.record_filled_links, dev_spl[-1], links.a.igroup.size)
    
    valid = jnp.arange(pytree_len(links), dtype=jnp.int32) < dev_spl[-1]

    lA, lB, are_local = contract(links.a, links.b)

    # Handle fully local links. Note that insert_links also contracts the local igroup graph
    igrA, num = masked_to_dense(lA.igroup, valid & (are_local==2))
    igrB, num = masked_to_dense(lB.igroup, valid & (are_local==2))
    igroup = _insert_links(igroup, igrA, igrB, num)
    labels = labels[igroup]

    is_root = (
        (labels.irank == rank)
        & (labels.igroup == jnp.arange(len(labels.igroup), dtype=labels.igroup.dtype))
    )

    # Dereference again, since labels may have changed
    lmin, lmax, are_local = contract(lA, lB)
    was_resolved = lmin == lmax

    # Handle partially local links. For these we need to update the higher root node to any
    # parent of the lower node
    # Multiple links may try to update a single root node at the same time. To deal with this
    # race condition, we take the minimum suggested update and then need to retry the unresolved
    # in the next iteration where we will continue try them at the larger node

    update = (are_local == 1) & (lmax.irank == rank)  & (~was_resolved)
    update = update & (labels[lmax.igroup] > lmin) & is_root[lmax.igroup]
    labels.irank = _masked_min_scatter(update, labels.irank, lmax.igroup, lmin.irank)
    # only update labels.igroup with links that point towards the same rank
    update = update & (labels[lmax.igroup].irank == lmin.irank)
    labels.igroup = _masked_min_scatter(update, labels.igroup, lmax.igroup, lmin.igroup)

    # Dereference again, since labels may have changed
    labels = labels[igroup]
    lmin, lmax, are_local = contract(lmin, lmax)

    was_resolved = lmin == lmax
    
    remaining_links = jax.tree.map(
        lambda l: masked_to_dense(l, valid & ~was_resolved)[0], Link(lmax, lmin)
    )

    return igroup, labels, remaining_links, jnp.sum(valid & ~was_resolved)

def _distr_contract(labels: Label, igroup: jax.Array, dev_spl: int):
    rank, ndev, axis_name = get_rank_info()

    igroup = igroup[igroup]
    labels = labels[igroup]

    # mask root labels of the local graph that lie remotely
    idx = jnp.arange(len(igroup), dtype=igroup.dtype)
    is_local_root = idx == igroup
    valid = (idx >= dev_spl[rank]) & (idx < dev_spl[rank+1])
    mask = valid & is_local_root & (labels.irank != rank)
    
    def contraction_step(carry):
        labels, mask, _ = carry
        non_loc_lab, num_uq, ind = masked_to_dense(labels, mask, get_indices=True)
        
        nloc_lab_new: Label = all_to_all_request(
            non_loc_lab.irank, non_loc_lab.igroup, labels, num=num_uq, axis_name=axis_name, copy_self=False
        )
        labels_new = Label(
            labels.irank.at[ind].set(nloc_lab_new.irank),
            labels.igroup.at[ind].set(nloc_lab_new.igroup)
        )
        labels_new = labels_new[igroup]

        mask = mask & (labels != labels_new)
        
        any_left = jax.lax.pmax(jnp.any(mask), axis_name)
        
        return labels_new, mask, any_left
    
    return jax.lax.while_loop(
        lambda c: c[2], contraction_step, (labels, mask, jnp.array(True))
    )[0]

def _distr_link(
        igroup: jax.Array,
        labels: jax.Array,
        links: Link,
        dev_spl: jax.Array,
        nlinks: jax.Array
    ):
    rank, ndev, axis_name = get_rank_info()

    def condition(carry):
        igroup, labels, links, nlinks = carry
        return jax.lax.psum(nlinks > 0, axis_name) > 0
    
    init_val = (igroup, labels, links, nlinks)
    igroup, labels, links, nlinks = jax.lax.while_loop(
        condition, lambda c: _distr_link_step(*c), init_val
    )

    return _distr_contract(labels, igroup, dev_spl)

def _distr_detect_new_cross_task_links(igroup, igroup_new, origin_group, dev_spl) -> Link:
    rank, ndev, axis_name = get_rank_info()
    
    valid = jnp.arange(len(igroup), dtype=jnp.int32) < dev_spl[-1]

    # find globally relevant root nodes that became linked
    was_root = jnp.arange(len(igroup), dtype=igroup.dtype) == igroup
    irank = inverse_of_splits(dev_spl, igroup.size)
    remote = irank != rank
    mask = (igroup != igroup_new) & was_root & remote & valid
    indices = jnp.where(mask, size=len(igroup))
    num_links = jnp.sum(mask, dtype=jnp.int32)
    
    links = Link(
        Label(irank[indices], origin_group[indices]),
        Label(irank[igroup_new[indices]], origin_group[igroup_new[indices]]),
    )

    return links, num_links

# ------------------------------------------------------------------------------------------------ #
#                                          Distributed FoF                                         #
# ------------------------------------------------------------------------------------------------ #

@jitable(static_argnames=('alloc_fac_ilist', 'alloc_fac_comm_nodes', 'boxsize', 'rlink', 'size_links'))
def _distr_fof_dual_walk(th: TreeHierarchy, rlink: float, boxsize: float = 0., 
                         alloc_fac_ilist = 32, alloc_fac_comm_nodes = 1., size_links = None
                        ) -> Tuple[FofNodeData, InteractionList, PackedArray]:
    rank, ndev, axis_name = get_rank_info()

    # Node arrays also hold the nodes of other ranks: reserve extra space for them
    size = comm_buffer_size(th.size(), alloc_fac_comm_nodes)
    if size_links is  None:
        size_links = size

    spl, ilist, nsup = distr_grouped_dense_interaction_list(
        th.num(th.num_planes()-1), size, int(th.size_leaves*alloc_fac_ilist), only_geq=True
    )
    # Define arrays we need during tree-walk
    spl_n2n = th.ispl_n2n.append(spl, nsup+1, fill_value=spl[-1], resize=True)
    spl_n2n.ispl = spl_n2n.ispl + raise_if(spl_n2n.nfilled() > spl_n2n.size(),
        "No space for top-level splits (need: {need}, have: {have})",
        need=spl_n2n.nfilled(), have=spl_n2n.size(), fix="alloc_fac_nodes"
    )

    l2p = th.splits_leaf_to_part()

    # initialize labels of top-level
    igroup = pcast_vma(jnp.arange(size, dtype=jnp.int32), axis_name)

    # Set up an empty PackedArray to save link data
    link_data = PackedArray.create_empty(
        (size_links, 4), levels=th.num_planes()+1, dtype=jnp.int32, vma=get_vma(rank)
    )

    # Infinite boxes prevent artificial supernodes from implying self-links.
    dim = th.bounds.data.shape[-1] // 2
    super_bounds = jnp.broadcast_to(
        jnp.repeat(jnp.array([-jnp.inf, jnp.inf], dtype=th.bounds.data.dtype), dim),
        (size, 2*dim))
    bounds = th.bounds.append(super_bounds, nsup, fill_value=jnp.nan, resize=True)

    def handle_plane(i: int, carry: Tuple[jax.Array, InteractionList, PackedArray]):
        level = th.num_planes() - 1 - i
        parent_igroup, ilist, link_data = carry

        parent_spl = spl_n2n.get(level+1, size+1)

        igroup = _node_to_child_label(
            parent_igroup, bounds.get(level+1, size), parent_spl,
            rlink=rlink, num=th.num(level)
        )

        geometry = th.bounds.get(level, size)
        pid = l2p[th.ispl_n2l.get(level, size)] # first particle id in each node
        
        # Request the remote node children that we need to interact with
        (geometry, ids, pid), parent_spl, dev_spl = all_to_all_request_children(
            ilist.dev_spl, ilist.ids, parent_spl, (geometry, jnp.arange(size, dtype=jnp.int32), pid),
            axis_name=axis_name, fix_parent="alloc_fac_comm_nodes", fix_child="alloc_fac_comm_nodes"
        )

        stats_callback("allocation", AllocStats.record_filled_nodes_interaction, dev_spl[-1], size)

        # Treat remote nodes as roots
        irank = inverse_of_splits(dev_spl, size)
        igroup = jnp.where(irank==rank, igroup, jnp.arange(size, dtype=jnp.int32))

        igroup_new, ilist = _fof_node2node(
            ilist, parent_spl, geometry, igroup, rlink=rlink, boxsize=boxsize
        )
        # Save cross-task links for later
        links, num_links = _distr_detect_new_cross_task_links(igroup, igroup_new, pid, dev_spl)
        link_data = link_data.append(links.stacked(axis=-1), num_links)

        # Remove 0 interaction nodes from interaction list (reduces unnecessary remote requests)
        ilist = replace(ilist, ids=ids, dev_spl=dev_spl)
        ilist = simplify_interaction_list(ilist, always_keep=(irank==rank))

        return igroup_new, ilist, link_data

    igroup, ilist, link_data = jax.lax.fori_loop(
        0, th.num_planes(), handle_plane, (igroup, ilist, link_data)
    )

    # The leaf-to-leaf step only needs the local leaf nodes
    num_leaves = len(l2p) - 1
    node_data = FofNodeData(igroup[:num_leaves], spl=l2p, bounds=bounds.get(0, num_leaves))

    return node_data, ilist, link_data

@jitable(static_argnames=('rlink', 'boxsize', 'block_size', 'alloc_fac_comm_particles'))
def _distr_fof_leaf2leaf(node_data: FofNodeData, ilist: InteractionList,
                        link_data: PackedArray, posz: jax.Array,
                        rlink: float, boxsize: float = 0., block_size=32,
                        alloc_fac_comm_particles: float = 1.) -> Label:
    # We distinguish between global Labels that point to the global root particle
    # and local segment labels that point towards a locally known particle that has the
    # same group
    
    rank, ndev, axis_name = get_rank_info()
    size = len(posz)

    iseg = _node_to_child_label(
        node_data.igroup, node_data.bounds, node_data.spl, rlink=rlink, size_child=size,
        num=node_data.spl[-1]
    )

    numpart = node_data.spl[-1]
    size_local = size
    size = comm_buffer_size(size_local, alloc_fac_comm_particles) # also holds remote particles
    data = (posz, jnp.arange(size_local, dtype=jnp.int32))
    (posz, pids), spl, dev_spl = all_to_all_request_children(
        ilist.dev_spl, ilist.ids, node_data.spl, data, output=empty_like(data, new_size=size),
        axis_name=axis_name, fix_parent="alloc_fac_comm_nodes", fix_child="alloc_fac_comm_particles"
    )

    stats_callback("allocation", AllocStats.record_filled_part_interactions, dev_spl[-1], size)
    iseg = jnp.pad(iseg, (0, size - size_local))

    # Treat remote nodes as roots
    irank = inverse_of_splits(dev_spl, size)
    iseg = jnp.where(irank==rank, iseg, jnp.arange(size, dtype=jnp.int32))
    ilist_ispl = jnp.asarray(ilist.ispl, dtype=jnp.int32)
    ilist_isrc = jnp.asarray(ilist.isrc, dtype=jnp.int32)
    spl = jnp.asarray(spl, dtype=jnp.int32)
    iseg = jnp.asarray(iseg, dtype=jnp.int32)

    iseg_new = jax.ffi.ffi_call("FofLeaf2Leaf", (jax.ShapeDtypeStruct((len(posz),), iseg.dtype),))(
        ilist_ispl, ilist_isrc, spl, posz, iseg,
        r2link=np.float32(rlink*rlink), boxsize=np.float32(boxsize), block_size=np.int32(block_size)
    )[0]

    # insert new links
    links, num_links = _distr_detect_new_cross_task_links(iseg, iseg_new, pids, dev_spl)
    link_data = link_data.append(links.stacked(axis=-1), num_links)

    link_data.ispl = link_data.ispl + raise_if(link_data.nfilled() > link_data.size(),
        "The link allocation is too small (need: {need}, have: {have})",
        need=link_data.nfilled(), have=link_data.size(), fix="alloc_fac_distr_links"
    )
    stats_callback("allocation", AllocStats.record_filled_links, link_data.nfilled(), link_data.size())

    links = Link.from_stacked(link_data.data)

    # Infer global labels
    labels = Label(jnp.full(iseg.shape, rank, dtype=jnp.int32), iseg)
    labels = _distr_link(iseg_new, labels, links, dev_spl, link_data.ispl[-1])
    
    labels = _tree_where(
        jnp.arange(len(labels.igroup), dtype=jnp.int32) < numpart,
        labels,
        Label(-1, -1)
    )
    labels = jax.tree.map(lambda x: x[:size_local], labels)
    labels.ilocal_segment = iseg_new[:size_local]

    return labels

# ------------------------------------------------------------------------------------------------ #
#                                   Ordering particles by groups                                   #
# ------------------------------------------------------------------------------------------------ #

def _fof_order(igroup: jax.Array, part: ParticleData, npart: int | None = None):
    if npart is None:
        npart = jnp.sum(~jnp.isnan(get_pos(part)[...,0]))
    igr = jnp.where(jnp.arange(len(igroup), dtype=jnp.int32) < npart, igroup, len(igroup))
    counts = jnp.zeros(len(igroup), dtype=igroup.dtype).at[igr].add(1)

    isort = jnp.argsort(igr, stable=True)
    part, counts = tree_map_by_len(lambda x: x[isort], (part, counts), len(counts))

    return part, counts

@jitable(static_argnames=('size_out',), smap={'in_specs': (P(-1), P(-1), None)}, jit=False)
def _distr_fof_order(label: Label, part: ParticleData, size_out: int | None = None):
    """Rearanges particles in group-order and determines group-count at root-particles

    Group order means that each FoF-group contains group-count continguous particles, 
    starting at its root particle. Group roots are in z-order.
    Guarantees equal load balance if npart_tot % ndev == 0. Therefore, if positions were padded
    previously (to allow for load-imbalance) it is now possible to undo the padding by providing 
    size_out = npart_tot // ndev
    The last group on each device may span across one or more consecutive devices. This needs to be
    accounted for when e.g. summing group information
    """
    # Labels point towards the root of a group, which may lie on another task
    # Groups may be split over several tasks. We call disjoint parts of the group
    # that may lie on other tasks "segments". To count particles we first count
    # in segments and then send the segments to the root task
    rank, ndev, axis_name = get_rank_info()

    npart = get_num(part)
    size = len(label.igroup)

    if label.ilocal_segment is None:
        iseg = _global_label_to_local_segment(label)
    else:
        iseg = label.ilocal_segment

    # Count locally known roots
    is_segment_root = (
        (iseg == jnp.arange(len(iseg), dtype=iseg.dtype))
        & (jnp.arange(len(iseg), dtype=jnp.int32) < npart)
    )
    seg_idx, num_segs = offset_sum(is_segment_root)
    seg_idx = jnp.where(jnp.arange(size, dtype=jnp.int32) < npart, seg_idx[iseg], size)
    seg_counts = jnp.zeros(size, dtype=jnp.int32).at[seg_idx].add(1)

    # Send segments to root task
    segment_inv = jnp.where(is_segment_root, size=size, fill_value=size)[0]
    seg_label = label[segment_inv]
    
    (seg_counts, seg_igroup), dev_spl, inv = all_to_all_with_irank(
        seg_label.irank, (seg_counts, seg_label.igroup), 
        num=num_segs, get_inverse=True, axis_name=axis_name
    )
    group_counts = jnp.zeros(size, dtype=jnp.int32).at[seg_idx[seg_igroup]].add(seg_counts)

    group_offsets = cumsum_starting_with_zero(group_counts)
    # Mark counts at root particles for later
    idx = jnp.arange(size, dtype=jnp.int32)
    is_group_root = (label.igroup == idx) & (label.irank == rank) & (idx < npart)
    root_group_counts = jnp.where(is_group_root, group_counts[seg_idx], 0)

    dev_counts = jax.lax.all_gather(jnp.sum(group_counts), axis_name)
    seg_offsets = group_offsets[seg_idx[seg_igroup]] + bucket_prefix_sum(seg_igroup, seg_counts, num=dev_spl[-1])

    # send back offsets
    dense_seg_offsets, dev_spl = all_to_all_with_splits(
        seg_offsets, dev_spl, axis_name=axis_name
    )
    seg_offsets = dense_seg_offsets[inv]

    part_seg_offset = bucket_prefix_sum(iseg, num=npart)

    with jax.enable_x64():
        dev_offsets = cumsum_starting_with_zero(jnp.astype(dev_counts, jnp.int64))
        seg_offsets = jnp.astype(dense_seg_offsets[inv], jnp.int64) + dev_offsets[seg_label.irank]
        
        part_gid = seg_offsets[seg_idx] + part_seg_offset.astype(jnp.int64)

        nparttot = dev_offsets[-1]
        target_global_dev_spl = jnp.pad(
            jnp.arange(ndev, dtype=jnp.int64) * (nparttot // ndev),
            (0, 1),
            constant_values=nparttot
        )

        send_irank = (jnp.searchsorted(target_global_dev_spl, part_gid, side="right") - 1).astype(jnp.int32)

    isort = jnp.argsort(send_irank) # do argsort with int32 -- int64 is extremely slow in jax
    dev_spl = jnp.searchsorted(send_irank[isort], jnp.arange(ndev+1, dtype=send_irank.dtype), side="left")

    with jax.enable_x64():
        part_gid, part, root_group_counts = tree_map_by_len(
            lambda x: x[isort], (part_gid, part, root_group_counts), size
        )
        (gid, part, gcnt), dev_spl = all_to_all_with_splits(
            (part_gid, part, root_group_counts), dev_spl
        )

        valid = jnp.arange(len(gid), dtype=jnp.int32) < dev_spl[-1]
        itarget = jnp.where(
            valid,
            gid - target_global_dev_spl[rank],
            jnp.arange(len(gid), dtype=jnp.int64)
        )

        isort = jnp.zeros_like(itarget).at[itarget].set(jnp.arange(size, dtype=jnp.int64))
        
        part, gcnt = tree_map_by_len(lambda x: x[isort], (part, gcnt), len(gcnt))
    
    if size_out is not None: # Coding-note: might save some space if already done in comm. output:
        part, gcnt = tree_map_by_len(lambda x: x[:size_out], (part, gcnt), len(gcnt))
    
    part.num = dev_spl[-1]

    return part, gcnt

# ------------------------------------------------------------------------------------------------ #
#                                      Fof Catalogue Reduction                                     #
# ------------------------------------------------------------------------------------------------ #

def _distr_cross_task_group_info(group_counts: jax.Array, npart: int, npart_min: int = 20):
    """The last group of each rank may span accross ranks. Here, we identify for each
    rank the rank and the local remaining count of the first group which may have started elsewhere.
    """
    rank, ndev, axis_name = get_rank_info()
    if not in_shard_map_context():
        return 0, 0

    idx = jnp.arange(len(group_counts), dtype=jnp.int32)
    last_group_start = jnp.max(jnp.where((group_counts > 0) & (idx < npart), idx, 0))
    last_group_count = group_counts[last_group_start]

    with jax.enable_x64():
        dev_npart = jax.lax.all_gather(npart, axis_name)
        dev_spl = cumsum_starting_with_zero(jnp.astype(dev_npart, jnp.int64))

        gl_last_group_end = dev_spl[rank] + last_group_start + last_group_count
        dev_add_count = gl_last_group_end - dev_spl[:-1]
        dev_add_count = jnp.where(
            (last_group_count < npart_min) | (jnp.arange(ndev, dtype=jnp.int32) <= rank),
            0,
            dev_add_count
        )
        dev_add_count = jnp.minimum(dev_add_count, dev_npart)

        dev_recv_count = jax.lax.all_to_all(dev_add_count, axis_name, 0, 0, tiled=True)

    first_group_count = jnp.max(dev_recv_count.astype(jnp.int32))
    first_group_rank = jnp.argmax(dev_recv_count.astype(jnp.int32))

    return first_group_rank, first_group_count

@jitable(static_argnames=('boxsize', 'size_cata'), smap={'in_specs': (P(-1), P(-1), None, None, None)}, jit=False)
def _fof_catalogue_from_groups(
        part: ParticleData, # Particles must be in Group order! (See fof_order/distr_fof_order)
        group_counts: jax.Array,
        cfg_cata: FofCatalogueConfig | None = None,
        boxsize: float = 0.,
        size_cata: int | None = None
    ) -> FofCatalogue:
    """Reduces particle data to determine a Friends-of-Friends group-catalogue

    Some parts of the catalogue will be set to None if relevant particle attributes are missing.
    You may define your on data class that skips attributes that you are not interested in.
    Consider the "ParticleData" class to understand relevant attributes.
    """
    if cfg_cata is None:
        cfg_cata = FofCatalogueConfig()
    names = {f.name for f in fields(FofCatalogue)}
    outputs = names if cfg_cata.outputs is None else set(cfg_cata.outputs)
    if isinstance(cfg_cata.outputs, str) or not outputs <= names:
        raise ValueError("outputs must be a tuple of FofCatalogue field names or None")
    rank, ndev, axis_name = get_rank_info()
    in_smap = in_shard_map_context()

    npart = get_num(part, default_to_length=True)
    size_part = len(group_counts)
    npart_min = cfg_cata.npart_min

    if size_cata is None:
        size_cata = (size_part + npart_min - 1) // npart_min # Worst case estimate of catalogue size
    
    first_group_rank, first_group_count = _distr_cross_task_group_info(
        group_counts, npart, npart_min=npart_min
    )
    
    # To simplify reductions we add an extra group at the beginning that carries everything
    # that belongs to the previous task
    keep_as_group = group_counts >= npart_min

    # Create dense information
    csum = jnp.cumsum(keep_as_group.astype(jnp.int32), dtype=jnp.int32)
    part_gr_idx, ngroups = csum, csum[-1]

    gr_start = jnp.where(keep_as_group, fill_value=size_part, size=size_cata)[0]
    gr_valid = jnp.arange(size_cata, dtype=jnp.int32) < ngroups
    gr_counts = group_counts[gr_start] * gr_valid

    # add in extra group at beginning, we'll remove it later
    gr_start = jnp.pad(gr_start, (1,0), constant_values=0)
    gr_valid = jnp.pad(gr_valid, (1,0), constant_values=True)
    gr_counts = jnp.pad(gr_counts, (1,0), constant_values=first_group_count)

    idx = jnp.arange(size_part, dtype=jnp.int32)
    part_valid = (part_gr_idx >= 0) & (idx < npart) &  (idx < gr_start[part_gr_idx] + gr_counts[part_gr_idx])
    part_gr_idx = jnp.where(part_valid, part_gr_idx, size_cata+1)

    def sum_particles(val, invalid_val=0):
        # Preserve the input dtype for local and cross-rank accumulation.
        gr_val = jnp.zeros((size_cata+1,) + val.shape[1:], val.dtype)
        gr_val = gr_val.at[part_gr_idx].add(val)
        valid = gr_valid.reshape((size_cata+1,) + (1,) * (gr_val.ndim-1))
        gr_val = jnp.where(valid, gr_val, invalid_val)
        if not in_smap:
            return gr_val
        dev_mask = (np.arange(ndev) == first_group_rank).reshape((-1,) + (1,) * (gr_val.ndim-1))
        send_val = jnp.where(dev_mask, gr_val[0], 0)
        add_last_val = jax.lax.all_to_all(send_val, axis_name, 0, 0, tiled=True)
        return gr_val.at[ngroups].add(jnp.sum(add_last_val, axis=0))
    def get_gr_prop(val):
        if not in_smap: return val
        last_val = jax.lax.all_gather(val[ngroups], axis_name)
        return val.at[0].set(last_val[first_group_rank])
    def wrap_dx(dx):
        if boxsize:
            return ((dx + 0.5*boxsize) % boxsize) - 0.5 * boxsize
        else:
            return dx
    def wrap_pos(x):
        return x % boxsize if boxsize else x
    
    cata = FofCatalogue(ngroups=ngroups, count=gr_counts, offset=gr_start)

    if outputs - {"ngroups", "count", "offset", "offset_rank"} and getattr(part, "mass", None) is not None:
        part_mass = getattr(part, "mass")
        if part_mass.size == 1: # constant masses
            gr_mass = cata.count * part_mass
        else:
            gr_mass = sum_particles(part_mass)
        cata.mass = gr_mass
    else:
        part_mass = jnp.array(1., dtype=get_pos(part).dtype)
        gr_mass = cata.count * part_mass

    if outputs & {"com_pos", "com_inertia_radius"} and getattr(part, "pos", None) is not None:
        pos0 = get_gr_prop(part.pos[gr_start])
        m_x_pos = sum_particles(wrap_dx(part.pos - pos0[part_gr_idx]) * part_mass[...,None])
        cata.com_pos = wrap_pos((m_x_pos / gr_mass[:,None]) + pos0)

        if "com_inertia_radius" in outputs:
            dx = wrap_dx(part.pos - get_gr_prop(cata.com_pos)[part_gr_idx])
            m_x_r2 = sum_particles((dx[...,0]**2 + dx[...,1]**2 + dx[...,2]**2) * part_mass)
            cata.com_inertia_radius = jnp.sqrt(m_x_r2 / gr_mass)

    if outputs & {"com_vel", "vel_disp"} and getattr(part, "vel", None) is not None:
        vel0 = get_gr_prop(part.vel[gr_start])
        m_x_vel = sum_particles((part.vel - vel0[part_gr_idx]) * part_mass[...,None])
        cata.com_vel = (m_x_vel / gr_mass[:,None]) + vel0

        if "vel_disp" in outputs:
            dv = part.vel - get_gr_prop(cata.com_vel)[part_gr_idx]
            m_x_v2 = sum_particles((dv[...,0]**2 + dv[...,1]**2 + dv[...,2]**2) * part_mass)
            cata.vel_disp = jnp.sqrt(m_x_v2 / (3 * gr_mass))

    if outputs & {"v_rad", "v_rad_disp"} and getattr(part, "v_rad", None) is not None:
        sum_v_rad = sum_particles(part.v_rad * part_mass)
        cata.v_rad = sum_v_rad / gr_mass

        if "v_rad_disp" in outputs:
            dv_rad = part.v_rad - get_gr_prop(cata.v_rad)[part_gr_idx]
            cata.v_rad_disp = jnp.sqrt(sum_particles(dv_rad**2 * part_mass) / gr_mass)


    if "scale_factor" in outputs and getattr(part, "zplus1", None) is not None:
        scale_factor = 1 / part.zplus1
        sum_scale_factor = sum_particles(scale_factor * part_mass)
        cata.scale_factor = sum_scale_factor / gr_mass

    # remove the first "fake" group that we inserted:
    def remove_first(x):
        return x[1:] if len(x) == size_cata+1 else x
    cata = tree_map_by_len(remove_first, cata, len(cata.count))

    return replace(cata, **{name: None for name in names - outputs - {"ngroups"}})

# ------------------------------------------------------------------------------------------------ #
#                                          User Interface                                          #
# ------------------------------------------------------------------------------------------------ #

@jitable(static_argnames=('rlink', 'boxsize', 'output_order'))
def fof_labels(part: jax.Array | Pos, rlink: float, boxsize: float = 0., 
               cfg: FofConfig | None = None, th: TreeHierarchy | None = None,
               output_order: Literal["input", "z"] = "z") -> Tuple[jax.Array | Pos, jax.Array]:
    """Calculates the friends-of-friends group relation ship for single-GPU cases

    For multi-GPU, please use :func:`distr_fof_labels`

    Args:
        part: particles, can be a jax.Array or any particle data structure with
            a .pos atribute
        rlink: (absolute) linking length
        boxsize: if provided, distances use periodic wrapping
        cfg: controls low-level details
        th: May be provided to skip building a new tree-hierarchy inside of this function.
            See :func:`jztree.tree.zsort_and_tree`. If this argument is provided, particles 
            are assumed to be already in z-order.
        output_order: may be "z" or "input"
    Returns:
        (part, igroup) -- (possibly) reordered particles and group labels -- igroup points 
        to the first particle in z-order that belongs to the same group.
    """
    if cfg is None:
        cfg = FofConfig()
    assert not in_shard_map_context(), "Please use distr_fof_labels for multi-GPU"
    
    if th is None:
        partz, idz = zsort(part)
        th = build_tree_hierarchy(partz, cfg_tree=cfg.tree)
    else: # assume input is sorted
        partz, idz = part, None

    node_data, ilist = _fof_dual_walk(
        th, rlink=rlink, boxsize=boxsize, alloc_fac_ilist=cfg.alloc_fac_ilist
    )
    igroupz = _fof_leaf2leaf(
        node_data, ilist, get_pos(partz), rlink=rlink, boxsize=boxsize
    )

    if (output_order == "input") and (idz is not None):
        igroup = igroupz.at[idz].set(idz[igroupz].astype(igroupz.dtype))

        return part, igroup
    else:
        return partz, igroupz

@jitable(static_argnames=('rlink', 'boxsize', 'linearize_labels'), smap={'in_specs': (P(-1), None, None, None, P(-1), None)}, jit=False)
def distr_fof_labels(
        part: Pos, rlink: float, boxsize: float = 0., cfg: FofConfig | None = None,
        th: TreeHierarchy | None = None, linearize_labels: bool = False
    ) -> Tuple[Pos, Label]:
    """Calculates the friends-of-friends group relation ship for multi-GPU cases.

    For single-GPU, please use :func:`fof_labels`

    Args:
        part: particles, should have some padding and follow the :class:`jztree.data.Pos`
            interface
        rlink: (absolute) linking length
        boxsize: if provided, distances use periodic wrapping
        cfg: controls low-level details. With ``cfg.extra_pad_fac``, part is padded internally
            and the z-ordered outputs have the padded length.
        th: May be provided to skip building a new tree-hierarchy inside of this function.
            See :func:`jztree.tree.zsort_and_tree`. If this argument is provided, particles 
            are assumed to be already in z-order.
        linearize_labels: if true, group labels will be output as a scalar global index.
            Only use this for comparing small setups against single-GPU.
    Returns:
        (partz, label) -- z-ordered particles and group labels -- label points to the rank
        and index of the first particle in z-order that belongs to the same group.
    """
    if cfg is None:
        cfg = FofConfig()
    rank, ndev, axis_name = get_rank_info()

    if th is None:
        if cfg.extra_pad_fac is not None:
            part = pad_particles_by_fraction(part, cfg.extra_pad_fac)
        partz, th = zsort_and_tree(part, cfg.tree)
    else:
        partz = part # assume z-sorted

    posz = get_pos(partz)

    node_data, ilist, link_data = _distr_fof_dual_walk(
        th, rlink=rlink, boxsize=boxsize, alloc_fac_ilist=cfg.alloc_fac_ilist,
        alloc_fac_comm_nodes=cfg.alloc_fac_comm_nodes, size_links=int(cfg.alloc_fac_distr_links * len(posz))
    )

    labels = _distr_fof_leaf2leaf(node_data, ilist, link_data, posz, rlink=rlink, boxsize=boxsize,
                                  alloc_fac_comm_particles=cfg.alloc_fac_comm_particles)

    if linearize_labels:
        num = jax.lax.all_gather(jnp.sum(~jnp.isnan(posz[...,0]), axis=0), axis_name)
        dspl = cumsum_starting_with_zero(num)
        igroup = dspl[labels.irank] + labels.igroup

        return partz, igroup
    else:
        return partz, labels

@jitable(static_argnames=('rlink', 'boxsize'), smap={'in_specs': (P(-1), None, None, None, P(-1))})
def fof_and_catalogue(
        part: ParticleData,
        rlink: float,
        boxsize: float=0.,
        cfg: FofConfig | None = None,
        th: TreeHierarchy | None = None
    ) -> Tuple[ParticleData, FofCatalogue]:
    """Puts particles in FoF-order and calculates the FoF-catalogue
    
    Supports single- and multi-GPU.

    Args:
        part: particles, should follow at least the interface of :class:`jztree.data.Pos`
            and may optionally contain additional elments as in 
            :class:`jztree.data.ParticleData` for calculating additional data in the
            catalogue. For multi-GPU, particles need to be padded to allow space for
            communication, or ``cfg.extra_pad_fac`` set (the FoF-ordered output particles then
            have the padded length).
        rlink: (absolute) linking length
        boxsize: if provided, distances use periodic wrapping
        cfg: controls low-level details
        th: May be provided to skip building a new tree-hierarchy inside of this function.
            See :func:`jztree.tree.zsort_and_tree`. If this argument is provided, particles 
            are assumed to be already in z-order.
    Returns:
        (partf, catalogue) -- particles in FoF-order and the group catalogue. Each group
        forms a continous segment in the particle array, but the last group on each
        rank may continue on the next rank.
    """
    if cfg is None:
        cfg = FofConfig()
    if not in_shard_map_context():
        partz, igroup = fof_labels(part, rlink=rlink, th=th, boxsize=boxsize, cfg=cfg)
        partf, counts = _fof_order(igroup, partz)
    else:
        if th is None and cfg.extra_pad_fac is not None:
            part = pad_particles_by_fraction(part, cfg.extra_pad_fac)
            cfg = replace(cfg, extra_pad_fac=None) # padded once, here
        partz, labels = distr_fof_labels(part, rlink=rlink, boxsize=boxsize, cfg=cfg, th=th)
        partf, counts = _distr_fof_order(labels, partz)
    
    catalogue = _fof_catalogue_from_groups(partf, counts, cfg.catalogue, boxsize=boxsize)

    return partf, catalogue
