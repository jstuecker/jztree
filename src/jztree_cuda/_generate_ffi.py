from pathlib import Path
import os
import ast
import re

from jax_ffi_gen import parse, generator as gen

HERE = Path(__file__).resolve().parent

# Read only the literal type list, without importing JAX or the CUDA backend.
config_ast = ast.parse((HERE.parent / "jztree/neighbour_reductions.py").read_text())
def registered_types(name):
    return ast.literal_eval(next(
        node.value for node in config_ast.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)))

reduction_types = registered_types("REDUCTIONS")
vjp_types = registered_types("VJP_REDUCTIONS")

class ReductionTypeParameter(parse.TemplateParamInfo):
    """Dispatch a concrete C++ type by its index, rather than a scalar dtype enum."""
    def ctype(self):
        return "int"

    def dispatch_value(self, value):
        return self.instances.index(value)

class ReductionFunction(parse.FunctionInfo):
    def template_values_str(self):
        # Resolve dim/T placeholders in concrete dispatch entries, not in the kernel.
        entries = []
        for reduction, dim, dtype in self.template_values_flat():
            concrete = re.sub(r"\b(dim|T)\b", lambda m: str(dim) if m[0] == "dim" else dtype, reduction)
            entries.append(f"{concrete}, {dim}, {dtype}")
        return entries

# Supported dtypes
float_types = ("float", "double")
knn_types = ("float", "double")
sort_types = ("float", "double", "int32_t", "int64_t")

# Supported dimensions
dimensions = (2,3,4,5,6,7,8,9,10)

# knn
kmax_instance_values = (4, 8, 16, 32)
knn_dim = (2,3,4,5,6,7,8,9,10)

fof_types = ("float", "double")
fof_dim = (2,3)

default_includes = ["../common/math.cuh"]

def add_dim_dtype_templates(func, buf_from, dimensions=dimensions, pos_types=float_types):
    func.template_par["dim"].instances = dimensions
    func.template_par["dim"].expression = f"{buf_from}.dimensions()[1]"
    func.template_par["tvec"].instances = pos_types
    func.template_par["tvec"].expression = f"{buf_from}.element_type()"

# ------------------------------------------------------------------------------------------------ #
#                                              knn.cuh                                             #
# ------------------------------------------------------------------------------------------------ #

functions = parse.get_functions_from_file(
    str(HERE / "knn.cuh"),
    names=["KnnLeaf2Leaf", "NeighbourReduce", "NeighbourReduceVJP", "KnnNode2NodeCount",
           "KnnNode2NodeInsert", "SegmentSort",
           "BallNodeRadius", "QueryBall", "QueryBallNode2NodeCount", "QueryBallNode2NodeInsert"],
    only_kernels=False
)

add_dim_dtype_templates(functions["KnnLeaf2Leaf"], "xT", knn_dim, knn_types)
functions["KnnLeaf2Leaf"].par["size_leaves_query"].expression = "splQ.element_count() - 1"
functions["KnnLeaf2Leaf"].par["size_part_query"].expression = "xQ.dimensions()[0]"
functions["KnnLeaf2Leaf"].par["size_rad"].expression = "knn_rad->element_count()"
functions["KnnLeaf2Leaf"].par["size_id"].expression = "knn_id->element_count()"
functions["KnnLeaf2Leaf"].par["size_boundary"].expression = "boundary_r2->element_count()"

for name, types in (("NeighbourReduce", reduction_types), ("NeighbourReduceVJP", vjp_types)):
    add_dim_dtype_templates(functions[name], "xT", (2,3), knn_types)
    functions[name] = ReductionFunction(**vars(functions[name]))
    functions[name].template_par["Reduction"] = ReductionTypeParameter(
        type="typename", name="Reduction", instances=types, attribute_name="specialization")
    expressions = {
        "size_distances": "ilist_r2.element_count()",
        "size_identity": "source_identity.element_count()",
        "size_leaves_query": "splQ.element_count() - 1",
        "query_width": "query_fields.dimensions()[1]",
    }
    if name == "NeighbourReduce":
        expressions.update(size_output="output->dimensions()[0]", output_width="output->dimensions()[1]")
    else:
        expressions.update(size_source="xT.dimensions()[0]", size_query="xQ.dimensions()[0]",
                           source_width="fields.dimensions()[1]", output_width="cotangent.dimensions()[1]")
    for param, expression in expressions.items():
        functions[name].par[param].expression = expression

add_dim_dtype_templates(functions["KnnNode2NodeCount"], "nodes", knn_dim, knn_types)
functions["KnnNode2NodeCount"].template_par["dim"].expression = None
functions["KnnNode2NodeCount"].par["size_parents"].expression = "parent_spl.element_count() - 1"
functions["KnnNode2NodeCount"].par["size_nodes"].expression = "nodes_npart.element_count()"

add_dim_dtype_templates(functions["KnnNode2NodeInsert"], "nodes", knn_dim, knn_types)
functions["KnnNode2NodeInsert"].template_par["dim"].expression = None
functions["KnnNode2NodeInsert"].par["size_parents"].expression = "parent_spl.element_count() - 1"
functions["KnnNode2NodeInsert"].par["size_nodes"].expression = "node_rmax2.element_count()"
functions["KnnNode2NodeInsert"].par["node_ilist_size"].expression = "node_ilist_ioth->element_count()"

for name in ("QueryBallNode2NodeCount", "QueryBallNode2NodeInsert"):
    add_dim_dtype_templates(functions[name], "nodes", knn_dim, knn_types)
    functions[name].template_par["dim"].expression = None
    functions[name].par["size_parents"].expression = "parent_spl.element_count() - 1"
    functions[name].par["size_nodes"].expression = "node_radius2.element_count()"
functions["QueryBallNode2NodeInsert"].par["node_ilist_size"].expression = "node_ilist_ioth->element_count()"

functions["BallNodeRadius"].template_par["tvec"].instances = knn_types
functions["BallNodeRadius"].template_par["tvec"].expression = "radius.element_type()"
functions["BallNodeRadius"].par["size_nodes"].expression = "node_radius->element_count()"
functions["BallNodeRadius"].grid_size_expression = "div_ceil(size_nodes, block_size / 32)"

add_dim_dtype_templates(functions["QueryBall"], "xT", knn_dim, knn_types)
functions["QueryBall"].par["size_query"].expression = "xQ.dimensions()[0]"
functions["QueryBall"].par["size_leaves_query"].expression = "splQ.element_count() - 1"
functions["QueryBall"].par["capacity"].expression = "indices->element_count()"

functions["SegmentSort"].par["size_segs"].expression = "spl.element_count() - 1"
functions["SegmentSort"].par["size_keys"].expression = "key.element_count()"

gen.generate_ffi_module_file(
    output_file = str(HERE / "generated/ffi_knn.cu"), 
    functions = functions, 
    includes = default_includes + ["../knn.cuh"]
)

# ------------------------------------------------------------------------------------------------ #
#                                              fof.cuh                                             #
# ------------------------------------------------------------------------------------------------ #

functions = parse.get_functions_from_file(
    str(HERE / "fof.cuh"),
    names=["FofNode2NodeCount", "FofNode2NodeInsert", "FofLeaf2Leaf", "InsertLinks",
           "NodeToChildLabel"],
    only_kernels=False
)

add_dim_dtype_templates(functions["FofNode2NodeCount"], "nodes", fof_dim, fof_types)
functions["FofNode2NodeCount"].template_par["dim"].expression = None # need explicit input
functions["FofNode2NodeCount"].par["size_parent"].expression = "parent_spl.element_count() - 1"
functions["FofNode2NodeCount"].par["size_node"].expression = "node_igroup->element_count()"

add_dim_dtype_templates(functions["FofNode2NodeInsert"], "nodes", fof_dim, fof_types)
functions["FofNode2NodeInsert"].template_par["dim"].expression = None
functions["FofNode2NodeInsert"].par["size_parent"].expression = "parent_spl.element_count() - 1"
functions["FofNode2NodeInsert"].par["size_node_ilist"].expression = "node_ilist->element_count()"

add_dim_dtype_templates(functions["FofLeaf2Leaf"], "pos", fof_dim, fof_types)
functions["FofLeaf2Leaf"].par["size_leaves"].expression = "spl.element_count() - 1"
functions["FofLeaf2Leaf"].par["size_part"].expression = "part_igroup->element_count()"

functions["InsertLinks"].par["size_links"].expression = "igroupLinkA.element_count()"
functions["InsertLinks"].par["size_groups"].expression = "igroup_in.element_count()"

add_dim_dtype_templates(functions["NodeToChildLabel"], "parent_bounds", fof_dim, fof_types)
functions["NodeToChildLabel"].template_par["dim"].expression = "parent_bounds.dimensions()[1] / 2"
functions["NodeToChildLabel"].init_outputs_zero = True
functions["NodeToChildLabel"].grid_size_expression = "parent_igroup.element_count()"
functions["NodeToChildLabel"].par["size_parent"].expression = "parent_igroup.element_count()"

gen.generate_ffi_module_file(
    output_file = str(HERE / "generated/ffi_fof.cu"),
    functions = functions,
    includes = default_includes + ["../fof.cuh"]
)

# ------------------------------------------------------------------------------------------------ #
#                                             sort.cuh                                             #
# ------------------------------------------------------------------------------------------------ #

functions = parse.get_functions_from_file(
    str(HERE / "sort.cuh"),
    names=["PosZorderSort", "SearchSortedZ"],
    only_kernels=False
)

add_dim_dtype_templates(functions["PosZorderSort"], "pos_in", pos_types=sort_types)
functions["PosZorderSort"].par["size"].expression = "pos_in.dimensions()[0]"
functions["PosZorderSort"].par["tmp_bytes"].expression = "tmp_buffer->size_bytes()"

add_dim_dtype_templates(functions["SearchSortedZ"], "posz_have", pos_types=sort_types)
functions["SearchSortedZ"].par["n_have"].expression = "posz_have.dimensions()[0]"
functions["SearchSortedZ"].par["n_query"].expression = "posz_query.dimensions()[0]"
functions["SearchSortedZ"].grid_size_expression = "div_ceil(n_query, block_size)"

gen.generate_ffi_module_file(
    output_file = str(HERE / "generated/ffi_sort.cu"), 
    functions = functions, 
    includes = default_includes + ["../sort.cuh", "nanobind/stl/string.h"],
    # exact scratch size of PosZorderSort at trace time, sharing the sort's CUB instantiations
    extra_defs = {"pos_zorder_sort_scratch_bytes": "&PosZorderSortScratchBytes<>"}
)

# ------------------------------------------------------------------------------------------------ #
#                                             tree.cuh                                             #
# ------------------------------------------------------------------------------------------------ #

functions = parse.get_functions_from_file(
    str(HERE / "tree.cuh"),
    names=["FlagLeafBoundaries", "FindNodeBoundaries", "GetNodeGeometry", "ReconstructMortonCenters", "CenterOfMass", "ReduceNodeBounds",
           "GetBoundaryExtendPerLevel", "FlagInteractingNodes"],
    only_kernels=False
)

# functions["FlagLeafBoundaries"].template_par["dim"].instances = dimensions
# functions["FlagLeafBoundaries"].template_par["dim"].expression = "posz.dimensions()[1]"
# functions["FlagLeafBoundaries"].template_par["tpos"].instances = pos_types
# functions["FlagLeafBoundaries"].template_par["tpos"].expression = "posz.element_type()"
add_dim_dtype_templates(functions["FlagLeafBoundaries"], "posz")
functions["FlagLeafBoundaries"].par["size_part"].expression = "posz.dimensions()[0]"
functions["FlagLeafBoundaries"].grid_size_expression = "div_ceil(size_part+1, block_size)"
functions["FlagLeafBoundaries"].smem_size_expression = "(block_size + 2*scan_size + 1) * (sizeof(int32_t) + sizeof(uint8_t))"

add_dim_dtype_templates(functions["FindNodeBoundaries"], "pos_in", dimensions=(1,) + dimensions)
functions["FindNodeBoundaries"].par["size_nodes"].expression = "nodes_levels->element_count()"
functions["FindNodeBoundaries"].grid_size_expression = "div_ceil(size_nodes, block_size)"

add_dim_dtype_templates(functions["GetNodeGeometry"], "pos")
functions["GetNodeGeometry"].par["size_nodes"].expression = "lbound.element_count()"
functions["GetNodeGeometry"].par["size_part"].expression = "pos.dimensions()[0]"
functions["GetNodeGeometry"].grid_size_expression = "div_ceil(size_nodes, block_size)"

add_dim_dtype_templates(functions["ReconstructMortonCenters"], "bounds")
functions["ReconstructMortonCenters"].template_par["dim"].expression = "bounds.dimensions()[1] / 2"
functions["ReconstructMortonCenters"].par["size_nodes"].expression = "level.element_count()"
functions["ReconstructMortonCenters"].grid_size_expression = "div_ceil(size_nodes, block_size)"

add_dim_dtype_templates(functions["GetBoundaryExtendPerLevel"], "posz")
functions["GetBoundaryExtendPerLevel"].par["size"].expression = "posz.dimensions()[0]"
functions["GetBoundaryExtendPerLevel"].template_par["left"].instances = ["true", "false"]

add_dim_dtype_templates(functions["CenterOfMass"], "pos")
functions["CenterOfMass"].grid_size_expression = "div_ceil(isplit.element_count() - 1, block_size)"
functions["CenterOfMass"].par["nnodes"].expression = "isplit.element_count() - 1"

add_dim_dtype_templates(functions["ReduceNodeBounds"], "data")
functions["ReduceNodeBounds"].template_par["dim"].expression = None
functions["ReduceNodeBounds"].grid_size_expression = "div_ceil(size_nodes, leaf ? block_size / 32 : block_size)"
functions["ReduceNodeBounds"].par["size_nodes"].expression = "isplit.element_count() - 1"

functions["FlagInteractingNodes"].init_outputs_zero = True
functions["FlagInteractingNodes"].grid_size_expression = "isplit.element_count() - 1"
functions["FlagInteractingNodes"].par["size_nodes"].expression = "flag->element_count()"
functions["FlagInteractingNodes"].par["size_ilist"].expression = "isrc.element_count()"

gen.generate_ffi_module_file(
    output_file = str(HERE / "generated/ffi_tree.cu"), 
    functions = functions, 
    includes = default_includes + ["../tree.cuh"]
)

# ------------------------------------------------------------------------------------------------ #
#                                             tools.cuh                                            #
# ------------------------------------------------------------------------------------------------ #

functions = parse.get_functions_from_file(
    str(HERE / "tools.cuh"),
    names=["RearangeSegments", "MapInRange"],
    only_kernels=False
)

functions["RearangeSegments"].par["size_seg"].expression = "seg_spl_out.element_count()-1"
functions["MapInRange"].grid_size_expression = "div_ceil(input.element_count(), block_size)"

gen.generate_ffi_module_file(
    output_file = str(HERE / "generated/ffi_tools.cu"), 
    functions = functions, 
    includes = default_includes + ["../tools.cuh"]
)
