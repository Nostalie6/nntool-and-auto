
import typing
from copy import deepcopy
from nntool.graph.types import NNNodeBase, FusionNodeBase, ConstantInputNode, FilterLikeNodeBase, NNEdge
if typing.TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph

def get_filter_node(node):
    if isinstance(node, FusionNodeBase):
        for cn in node.contained_nodes():
            if isinstance(cn, FilterLikeNodeBase):
                return cn
    if isinstance(node, FilterLikeNodeBase):
        return node
    return None

def replace_node_with_copy(graph: 'NNGraph', node: NNNodeBase, new_name_suffix: str) -> NNNodeBase:
    copy_node = deepcopy(node)
    copy_node.name = f"{copy_node.name}{new_name_suffix}"
    if graph.quantization and graph.quantization.get(node.name):
        graph.quantization[copy_node.name] = deepcopy(graph.quantization[node.name])
        graph.quantization.stats[node.name] = deepcopy(graph.quantization.stats[node.name])
    if isinstance(copy_node, FusionNodeBase):
        # if it's a fusion node, replace also all the nodes inside
        for cn in copy_node.contained_nodes(True):
            new_cn = deepcopy(cn)
            new_cn.name = f"{cn.name}{new_name_suffix}"
            copy_node.subgraph.replace_node(cn, new_cn)
            if graph.quantization and graph.quantization.get((node.name, cn.name)):
                graph.quantization[(copy_node.name, new_cn.name)] = deepcopy(graph.quantization[(node.name, cn.name)])
                if graph.quantization.stats.get((node.name, cn.name)):
                    graph.quantization.stats[(copy_node.name, new_cn.name)] = \
                        deepcopy(graph.quantization.stats[(node.name, cn.name)])
    return copy_node


def substitute_nodes_with_patches(
        graph: 'NNGraph',
        node_from: NNNodeBase,
        stop_node,
        n_patches,
    ):
    """This function starts from a node and traverses the graph in a depthfirst manner
    and splits all the layers it encounters into patches. The so splitted layers are then
    connected to the subsequent patches along the graph.
    NOTE: It has been tested only on a graph without residuals....
    """
    first = True
    first_nodes = []
    nodes_to_remove = []
    patch_maps = {}
    for node in graph.topological_sort():
        if node == node_from or isinstance(node, ConstantInputNode):
            continue
        for p in range(n_patches):
            # replace the node with a deepcopy of it for each patch
            copy_node = replace_node_with_copy(graph, node, f"_patch{p}")
            copy_node.at_options.sort_node_weight = 1000000 * (p+1)

            # if the patch is not the first/last, the padding needs to be 0
            filt_node = get_filter_node(copy_node)
            if filt_node is not None:
                if p != 0:
                    filt_node.padding.t = 0
                if p != (n_patches - 1):
                    filt_node.padding.b = 0
                filt_node.padding._same_type = None

            graph.add_node(copy_node)

            for in_idx, in_edge in enumerate(graph.indexed_in_edges(node)):
                if isinstance(in_edge.from_node, ConstantInputNode):
                    # connect the same constant input nodes to the copy nodes
                    graph.add_edge(NNEdge(in_edge.from_node, to_node=copy_node, to_idx=in_idx))
                elif in_edge.from_node.name in patch_maps:
                    # if the node before this is in the patch_maps,
                    # it means it has already been moved to multiple patches
                    # I need to connect my new copy to the previously generated patch copy
                    graph.add_edge(NNEdge.from_pairs((patch_maps[in_edge.from_node.name][p], in_edge.from_idx), to_pair=(copy_node, in_idx)))

            # patches_to.append(copy_node)
            if node.name in patch_maps:
                patch_maps[node.name].append(copy_node)
            else:
                patch_maps[node.name] = [copy_node]

            if first:
                first_nodes.append(copy_node)

        first = False

        nodes_to_remove.append(node)
        if node.name == stop_node:
            return nodes_to_remove, patch_maps[stop_node], first_nodes

    return nodes_to_remove, patch_maps[stop_node], first_nodes

def get_input_size(graph, start_node, out_d, stop_node_name=None):
    for node in graph.topological_sort([start_node], reverse=True):
        if isinstance(node, ConstantInputNode):
            continue
        out_d = node.get_receptive_field(out_d)
        if stop_node_name is not None and node.name == stop_node_name:
            return out_d
    return out_d

def get_overlap(graph, start_node):
    ol = 0
    for node in graph.topological_sort([start_node], reverse=True):
        filt_node = get_filter_node(node)
        if filt_node is not None:
            if ol == 0:
                ol = filt_node.filter_dim.h - filt_node.stride.h
            else:
                ol = (ol - 1) * filt_node.stride.h + filt_node.filter_dim.h
    return ol
