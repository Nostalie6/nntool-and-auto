# Copyright (C) 2024  GreenWaves Technologies, SAS

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from copy import deepcopy
import re
from typing import TYPE_CHECKING, Literal, Mapping, Sequence, Tuple

import numpy as np

from nntool.graph.types import (InputNode, NNEdge, NNNodeBase, OutputNode,
                                ReshapeNode)

if TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph


def node_type(node):
    if isinstance(node, InputNode):
        return "input"
    if isinstance(node, OutputNode):
        return "output"
    return ""


def gen_shape_size_maps(nodes: Sequence["NNNodeBase"]) -> Tuple[Mapping[Tuple[int], Sequence["NNNodeBase"]],Mapping[int, Sequence["NNNodeBase"]]]:
    shape_map = {}
    size_map = {}
    for node in nodes:
        shape_map.setdefault(tuple(node.out_dims[0].shape), []).append(node)
        size_map.setdefault(int(np.prod(node.out_dims[0].shape)), []).append(node)
    return shape_map, size_map


def merge_graphs(
        g1: "NNGraph",
        g2: "NNGraph",
        position: Literal["start", "end"]=None,
        links: Sequence[Tuple[str, str]]=None,
        ignore_quantization: bool = False,
        test_sizes=True):
    """ Merge NNGraph g1 into NNGraph g2

    Args:
        g1 (NNGraph): Main graph
        g2 (NNGraph): Graph to merge
        position (Literal[&quot;start&quot;, &quot;end&quot;], optional): Merge at start or end. If None then links must be provided. Defaults to None.
        links (Sequence[Tuple[str, str]], optional): Sequence of names of input or output node names in g1 to merge with input or output node names in g2. Defaults to None.
        ignore_quantization (bool, optional): Don't report error if graph is quantized. Defaults to False.
        test_sizes (bool): Test sizes as well as shapes to infer connections. Defaults to True.

    """
    if ignore_quantization:
        g1.quantization = None
        g2.quantization = None
    valid_quant = (g1.quantization and g2.quantization)
    if not valid_quant and (g1.quantization or g2.quantization):
        raise ValueError('g1 or g2 is quantized. quantization will be discarded. set ignore_quantization to discard.')

    links = validate_links(g1, g2, links)

    # try to infer connections
    if not links:
        infer_links(g1, g2, position, links, test_sizes)

    links = {n2: n1 for n1, n2 in links.items()}
    out_link_edges = []
    in_link_edges = []

    name_map = {}
    quantization_points = []
    g1_edges = {}
    # removed linked nodes from g1 first saving edges to avoid unnecessary name clashes
    for node_name in links:
        g1_node = g1[links[node_name]]
        g2_node = g2[node_name]
        if isinstance(g2_node, InputNode):
            g1_edges[node_name] = (g1.in_edges(g1_node)[0].from_pair, g1_node.in_dims[0].shape)
        else:
            g1_edges[node_name] = (g1.out_edges(g1_node), g1_node.out_dims[0].shape)
        g1.remove(g1_node)

    for node in g2.topological_sort():
        if node.name in links:
            if isinstance(node, InputNode):
                # g2 is input node so link input to g1 output node to all its outputs
                g1_from_pair, shape = g1_edges[node.name]
                quantization_points.append((g1_from_pair[0].name, g1_from_pair[1], False))
                if tuple(shape) != tuple(node.out_dims[0].shape):
                    reshape = ReshapeNode(g1.unique_name(f'{node.name}_reshape'), shape=node.out_dims[0].shape)
                    name_map[reshape.name] = reshape.name
                    g1.add_edge(NNEdge.from_pairs(g1_from_pair, (reshape, 0)))
                    g1_from_pair = (reshape, 0)
                for g2_edge in g2.out_edges(node):
                    out_link_edges.append((g1_from_pair, g2_edge.to_pair))
            else:
                # g2 is output node so link it to all the out edges of g1 input node
                g2_from_pair = g2.in_edges(node)[0].from_pair
                g1_out_edges, shape = g1_edges[node.name]
                quantization_points.append((g2_from_pair[0].name, g2_from_pair[1], True))
                if tuple(shape) != tuple(node.out_dims[0].shape):
                    reshape = ReshapeNode(g1.unique_name(f'{node.name}_reshape'), shape=shape)
                    name_map[reshape.name] = reshape.name
                    g1.add_edge(NNEdge.from_pairs(g2_from_pair, (reshape, 0)))
                    g2_from_pair = (reshape, 0)
                for g1_edge in g1_out_edges:
                    in_link_edges.append((g2_from_pair, g1_edge.to_pair))
            continue
        if node.name in g1:
            # avoid names like output_1_0 and prefer output_2
            regex = r"((?:in)|(?:out)put)_(\d)+"
            match_inout = re.match(regex, node.name)
            if match_inout:
                node_type_str = match_inout.group(1)
                idx = int(match_inout.group(2)) + 1
                while f"{node_type_str}_{idx}" in g1:
                    idx += 1
                new_name = f"{node_type_str}_{idx}"
            else:
                new_name = g1.unique_name(new_node.name)
            new_node = deepcopy(node)
            name_map[node.name] = new_node.name = new_name
        else:
            name_map[node.name] = node.name
            new_node = node
        g1.add_node(new_node)
        for edge in g2.in_edges(node):
            if edge.from_node.name in links:
                continue
            from_node = g1[name_map[edge.from_node.name]]
            from_idx = edge.from_idx
            g1.add_edge(
                NNEdge(from_node=from_node, from_idx=from_idx,
                       to_node=new_node, to_idx=edge.to_idx))


    for ((g1_from_node, g1_from_idx), (g2_to_node, g2_to_idx)) in out_link_edges:
        g1.add_edge(
            NNEdge(
                from_node=g1_from_node, from_idx=g1_from_idx,
                to_node=g1[name_map[g2_to_node.name]], to_idx=g2_to_idx))
    for ((g2_from_node, g2_from_idx), (g1_to_node, g1_to_idx)) in in_link_edges:
        g1.add_edge(
            NNEdge(
                from_node=g1[name_map[g2_from_node.name]], from_idx=g2_from_idx,
                to_node=g1_to_node, to_idx=g1_to_idx))
    g1.add_dimensions()
    if valid_quant:
        copy_quantization(g1, g2, links, name_map)

def copy_quantization(g1, g2, links, name_map):
    g1_quant = g1.quantization
    g2_quant = g2.quantization

    # delete stats and node_option on remove g1 nodes
    for node_name in links.values():
        if g1_quant.stats and node_name in g1_quant.stats:
            del g1_quant.stats[node_name]
        if node_name in g1_quant.node_options:
            del g1_quant.node_options[node_name]

    for nid, qrec in g2_quant.items():
        if isinstance(nid, tuple):
            g1_quant[(name_map[nid[0]], nid[1])] = deepcopy(qrec)
        elif nid not in links:
            g1_quant[name_map[nid]] = deepcopy(qrec)

    # copy stats
    if g2_quant.stats:
        for nid, stat in g2_quant.stats.items():
            if isinstance(nid, tuple):
                g1_quant.stats[(name_map[nid[0]], nid[1])] = deepcopy(stat)
            elif nid not in links:
                g1_quant.stats[name_map[nid]] = deepcopy(stat)

    # if graph options the same then just copy node options
    if g1_quant.graph_options == g2_quant.graph_options:
        for node_name, opts in g2_quant.node_options.items():
            node_name = name_map.get(node_name)
            if node_name:
                g1_quant.node_options[node_name] = opts
    else: # otherwise make node options for each node
        for node in g2.nodes():
            g1_node_name = name_map.get(node.name)
            if not g1_node_name:
                continue
            if node.name in g2_quant.node_options:
                if g2_quant.node_options[node.name] != g1_quant.graph_options:
                    g1_quant.node_options[g1_node_name] = g2_quant.node_options[node.name]
            else:
                g1_quant.node_options[g1_node_name] = g2_quant.graph_options
    g1.quantize()

def infer_links(g1, g2, position, links, test_sizes):
    if position is None:
        raise ValueError("if no links are provided you must provide position")
    if position == "start":
        g2_output_shapes, g2_output_sizes = gen_shape_size_maps(g2.output_nodes())
        for g1_node in g1.input_nodes():
            shape = tuple(g1_node.out_dims[0].shape)
            g2_nodes = g2_output_shapes.get(shape)
            if g2_nodes is None:
                if not test_sizes:
                    continue
                g2_nodes = g2_output_sizes.get(np.prod(shape))
                if g2_nodes is None:
                    continue
            if len(g2_nodes) != 1:
                raise ValueError(f'input node {g1_node.name} could be linked to more '
                                     'than one output node in the graph to merge. Please use the links option.')
            links[g1_node.name] = g2_nodes[0].name
    elif position == "end":
        g2_input_shapes, g2_input_sizes = gen_shape_size_maps(g2.input_nodes())
        for g1_node in g1.output_nodes():
            shape = tuple(g1_node.out_dims[0].shape)
            g2_nodes = g2_input_shapes.get(shape)
            if g2_nodes is None:
                if not test_sizes:
                    continue
                g2_nodes = g2_input_sizes.get(np.prod(shape))
                if g2_nodes is None:
                    continue
            if len(g2_nodes) != 1:
                raise ValueError(f'output node {g1_node.name} could be linked to more '
                                     'than one input node in the graph to merge. Please use the links option.')
            links[g1_node.name] = g2_nodes[0].name

def validate_links(g1, g2, links):
    if links is None:
        links = {}
    else:
        links = {n1: n2 for n1, n2 in links}

    # validate link names
    validated_links = {}
    for n1, n2 in links.items():
        if isinstance(n1, NNNodeBase):
            n1 = n1.name
        if n1 not in g1:
            raise ValueError(f'node {n1} not found in g1')
        node1 = g1[n1]
        n1_type = node_type(node1)
        if not n1_type:
            raise ValueError(f'node {n1} is not an input or output')
        if isinstance(n2, NNNodeBase):
            n2 = n1.name
        if n2 not in g2:
            raise ValueError(f'node {n2} not found in g2')
        node2 = g2[n2]
        n2_type = node_type(node2)
        if not n2_type:
            raise ValueError(f'node {n2} is not an input or output')
        if n1_type == n2_type:
            raise ValueError(f'nodes {n1} and {n2} are both {n1_type}s')
        node1_dim = node1.out_dims[0]
        node2_dim = node2.out_dims[0]
        if node1_dim.size() != node2_dim.size():
            raise ValueError(f'nodes {n1} and {n2} have different sizes {node1_dim.shape} {node2_dim.shape}')
        validated_links[n1] = n2
    links = validated_links
    return links
