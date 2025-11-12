# Copyright (C) 2022  GreenWaves Technologies, SAS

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

import logging
from operator import attrgetter

import numpy as np

from nntool.graph.types import (CopyNode, NNEdge, NNNodeBase, ReshapeNode,
                                SplitNode)
from nntool.graph.types.input_output import OutputNode
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, groups, match_name, run_after,
                       modifies_dimensions, needs_valid_dimension, run_qtune_on_match,
                       run_before)

LOG = logging.getLogger(__name__)


class DummyInput(NNNodeBase):
    def __init__(self, name: str, edge):
        super().__init__(name)
        self.edge = edge


def traverse_to_split(G, edge, edge_path=None, keep_edges=None):
    if edge_path is None:
        edge_path = []
    node = edge.from_node
    if isinstance(node, SplitNode):
        if node.axis != 0:
            return [], None
        if keep_edges is not None:
            keep_edges = [edge] + keep_edges
        return [edge] + edge_path, keep_edges
    elif isinstance(node, (CopyNode, ReshapeNode)):
        if keep_edges is not None:
            keep_edges = [edge] + keep_edges
        if len(G.out_edges(node)) > 1 and keep_edges is None:
            keep_edges = []
        in_edge = G.in_edges(node)[0]
        return traverse_to_split(G, in_edge, edge_path=[edge] + edge_path, keep_edges=keep_edges)
    else:
        return [], None


def find_split_up(G, split):
    for edge in G.indexed_in_edges(split.name):
        edge_path, keep_edges = traverse_to_split(G, edge)
        if keep_edges is None:
            keep_edges = []
        if edge_path:
            return edge_path, keep_edges
    return None, None


def remove_internal_graph(G, subgraph):
    in_nodes = subgraph.inputs()
    split_node = subgraph.outputs()[0]
    for in_node in in_nodes:
        if G.edge_in_graph(in_node.edge):
            G.remove_edge(in_node.edge)
        nodes = {in_node.edge.to_node}
        while nodes:
            node = nodes.pop()
            if node == split_node:
                continue
            nodes |= set(edge.to_node for edge in subgraph.out_edges(node))
            if node in G:
                G.remove(node)
            nid = node.name
            if G.quantization and nid in G.quantization:
                del G.quantization[nid]

def remove_out_edge(G, node, idx):
    while True:
        edge_bundles = G.indexed_out_edges(node)
        if idx >= len(edge_bundles):
            break
        G.remove_edges(edge_bundles[idx])
        if idx < len(edge_bundles) - 1:
            for edge in edge_bundles[idx+1]:
                G.add_edge(edge.clone(from_idx=idx))
        idx += 1

def merge_out_edges(G, node, idx1, idx2):
    edges = G.indexed_out_edges(node)
    edges2 = edges[idx2]
    for edge in edges2:
        G.add_edge(edge.clone(from_idx=idx1))
    remove_out_edge(G, node, idx2)

def swap_out_edges(G, node, idx1, idx2):
    edges = G.indexed_out_edges(node)
    edges1 = edges[idx1]
    edges2 = edges[idx2]
    for edge in edges1+edges2:
        G.remove_edge(edge)
    for edge in edges2:
        G.add_edge(edge.clone(from_idx=idx1))
    for edge in edges1:
        G.add_edge(edge.clone(from_idx=idx2))

def sort_and_merge_outs(G, node: SplitNode):
    # Bubble sort out edges and merge duplicate splits
    is_sorted=False
    while not is_sorted:
        is_sorted = True
        idx1 = 0
        idx2_offset = 1
        while idx1 + idx2_offset < len(node.act_slices):
            idx2 = idx1 + idx2_offset
            sl1 = node.act_slices[idx1][node.axis]
            sl2 = node.act_slices[idx2][node.axis]
            if sl1[0] < sl2[0]:
                idx1 += 1
                continue
            if sl1[0] == sl2[0]:
                if (sl1[1] - sl1[0]) < (sl2[1] - sl2[0]):
                    idx1 += 1
                    continue
                if (sl1[1] == sl2[1]):
                    del node.act_slices[idx2]
                    del node.out_shapes[idx2]
                    merge_out_edges(G, node, idx1, idx2)
                    continue
            is_sorted = False
            node.act_slices[idx1], node.act_slices[idx2] = node.act_slices[idx2], node.act_slices[idx1]
            node.out_shapes[idx1], node.out_shapes[idx2] = node.out_shapes[idx2], node.out_shapes[idx1]
            swap_out_edges(G, node, idx1, idx2)
            idx1 += 1

def compact_unused(G: GraphView, node: SplitNode):
    idx = 0
    act_slices, out_shapes, edge_bundles = node.act_slices, node.out_shapes, list(G.indexed_out_edges(node))
    while idx < len(node.act_slices) - 1:
        if edge_bundles[idx]:
            idx += 1
            continue
        this_slice, next_slice = list(act_slices[idx][node.axis]), act_slices[idx+1][node.axis]
        previous_slice = act_slices[idx - 1][node.axis] if idx > 0 else (0, 0, 1)
        update_shape = False

        # make the unused slice fit between the one before and the one after
        if this_slice[0] < previous_slice[1]:
            this_slice[0] = previous_slice[1]
            update_shape = True

        if this_slice[1] > next_slice[0]:
            this_slice[1] = next_slice[0]
            update_shape = True

        # if its length is less than or equal to zero we can get rid of it otherwise maybe update its shape
        if this_slice[0] < this_slice[1]:
            if update_shape:
                shape = out_shapes[idx]
                out_shapes[idx] = tuple(shape[:node.axis]) + (this_slice[1] - this_slice[0],) + shape[node.axis+1:]
                act_slices[idx] = tuple(act_slices[idx][:node.axis]) + (tuple(this_slice),) + tuple(act_slices[idx][node.axis+1:])
            idx += 1
            continue

        for edge_bundle in edge_bundles[idx+1:]:
            G.remove_edges(edge_bundle)
            for edge in edge_bundle:
                G.add_edge(edge.clone(from_idx=edge.from_idx-1))
        del act_slices[idx]
        del out_shapes[idx]
        del edge_bundles[idx]

def insert_unused_outputs(G, node: SplitNode):
    for idx, bundle in enumerate(G.indexed_out_edges(node)):
        if bundle:
            continue
        G.add_edge(NNEdge(from_node=node, from_idx=idx, to_node=G.add_output(not_used=True)))

@match_name("combine_splits")
@description("Combine splits on 0 axis together")
@run_before('insert_copies')
@run_after('slice_to_split')
@groups('*')
@needs_valid_dimension
@modifies_dimensions(True)
@run_qtune_on_match
class CombineSplits(Matcher):

    def _match(self, G: GraphView, **kwargs):
        modified_graph = False
        run_again = True
        while run_again:
            run_again = False
            # sorted to ensure uniform ordering for tests
            splits = sorted(G.nodes(node_classes=SplitNode), key=attrgetter('name'))
            splits_modified = set()
            splits_to_process = []
            while splits:
                split = splits.pop(0)
                if split in splits_modified:
                    continue

                if split.axis != 0:
                    continue
                edge_path, keep_edges = find_split_up(G, split)
                if not edge_path:
                    continue


                split_above = edge_path[0].from_node
                split_below = edge_path[-1].to_node

                keep_split = bool(keep_edges or (len(G.indexed_out_edges(split_above)[edge_path[0].from_idx]) > 1))

                if split_below in splits_modified or split_above in splits_modified:
                    continue

                split_above_edge_idx = edge_path[0].from_idx
                split_above_in_dim = split_above.in_dims[0].shape
                split_above_out_dim = split_above.out_dims[split_above_edge_idx].shape
                split_below_in_dim = split_below.in_dims[0].shape

                splits_modified.add(split_above)
                splits_modified.add(split_below)
                run_again = True
                modified_graph = True

                LOG.info(
                    f"Merging split {split_below.name} into {split_above.name}")
                splits_to_process.append(split_above)

                # work out if we need to change the shape of the first split to integrate the second
                if split_above_out_dim[0] < split_below_in_dim[0] or len(split_above_out_dim) != len(split_below_in_dim):
                    apply_up_mul=True
                    apply_down_mul=False
                    # need to multiply upper split dim
                    mul_factor = split_below_in_dim[0]//split_above_out_dim[0]
                    split_above_in_dim = (
                        split_above_in_dim[0]*mul_factor, np.prod(split_above_in_dim[1:])//mul_factor)
                elif split_above_out_dim[0] > split_below_in_dim[0]:
                    # need to divide lower split dim
                    apply_up_mul=False
                    apply_down_mul=True
                    mul_factor = split_below_in_dim[0]/split_above_out_dim[0]
                else:
                    apply_up_mul=False
                    apply_down_mul=False
                    mul_factor = 1
                act_slice = split_above.act_slices[split_above_edge_idx]

                # save the existing edges
                edges_after = G.indexed_out_edges(
                    split_above)[split_above_edge_idx+1::]
                slices_after = split_above.act_slices[split_above_edge_idx+1::]
                shapes_after = split_above.out_shapes[split_above_edge_idx+1::]

                indexed_out_edges_below = G.indexed_out_edges(split_below)

                # get rid of everything before the insert point
                if keep_split:
                    split_above_edge_idx += 1
                split_above.act_slices = split_above.act_slices[:split_above_edge_idx]
                split_above.out_shapes = split_above.out_shapes[:split_above_edge_idx]

                G.remove_edges([edge for edge_list in edges_after for edge in edge_list])
                G.remove_edges([edge for edge_list in indexed_out_edges_below for edge in edge_list])
                G.remove_all(edge.to_node for edge in edge_path if edge.to_node.name in G and edge not in keep_edges)
                for out_edges_below in indexed_out_edges_below:
                    if len(out_edges_below) == 1 and isinstance(out_edges_below[0].to_node, OutputNode) and out_edges_below[0].to_node.not_used:
                        G.remove(out_edges_below[0].to_node)
                        del out_edges_below[0]

                # if the upper split needs mult to be applied to axis 0 reduce to (mult * dim0, rest) shape
                if apply_up_mul:
                    rest_dim = split_above_in_dim[1]
                    split_above.act_slices = [
                        ((sl[0][0] * mul_factor, sl[0][1] *
                          mul_factor, 1), (0, rest_dim, 1))
                        for sl in split_above.act_slices]
                    split_above.out_shapes = [
                        tuple(sl[1] - sl[0] for sl in act_slice) for act_slice in split_above.act_slices
                    ]
                    reshape_before = ReshapeNode(G.unique_name(
                        f'{split_above.name}_reshape_in'), shape=split_above_in_dim)
                    G.insert_node_before(
                        reshape_before, split_above, edge_class=NNEdge)
                    for idx, _ in enumerate(split_above.act_slices):
                        reshape_after = ReshapeNode(G.unique_name(
                            f'{split_above.name}_reshape_out'),
                            shape=split_above.out_dims[idx])
                        G.insert_node_after(
                            split_above, reshape_after, from_idx=idx,
                            edge_class=NNEdge)
                # offset is correct if mult <= 1
                offset = act_slice[0][0] * \
                    (mul_factor if mul_factor > 1 else 1)

                # add merged slices
                for slice_below, shape_below, out_edges_below in zip(
                        split_below.act_slices, split_below.out_shapes, indexed_out_edges_below):
                    sl = slice_below[0]
                    for out_edge in out_edges_below:
                        G.add_edge(out_edge.clone(
                            from_node=split_above, from_idx=split_above_edge_idx))
                    if apply_up_mul or apply_down_mul: # in mult > 1 case offset has also been modified
                        if out_edges_below:
                            reshape_after = ReshapeNode(G.unique_name(
                                f'{split_below.name}_reshape_out'), shape=shape_below)
                            G.insert_node_after(
                                split_above, reshape_after, from_idx=split_above_edge_idx,
                                edge_class=NNEdge)
                        start = sl[0] * min(mul_factor, 1) + offset
                        end = sl[1] * min(mul_factor, 1) + offset
                        slice_below = ((start, end, 1), (0, rest_dim, 1))
                        shape_below = (end-start, rest_dim)
                    else:
                        slice_below = ((sl[0] + offset, sl[1] + offset, 1),) + tuple(slice_below[1::])

                    split_above.act_slices.append(slice_below)
                    split_above.out_shapes.append(shape_below)
                    split_above_edge_idx += 1

                # add original slices after
                for slice_below, shape_below, out_edges_below in zip(
                        slices_after, shapes_after, edges_after):
                    sl = slice_below[0]
                    for out_edge in out_edges_below:
                        G.add_edge(out_edge.clone(
                            from_node=split_above, from_idx=split_above_edge_idx))
                    if apply_up_mul:
                        if out_edges_below:
                            reshape_after = ReshapeNode(G.unique_name(
                                f'{split_below.name}_reshape_out'), shape=shape_below)
                            G.insert_node_after(
                                split_above, reshape_after, from_idx=split_above_edge_idx,
                                edge_class=NNEdge)
                        start = sl[0] * mul_factor
                        end = sl[1] * mul_factor
                        slice_below = ((start, end, 1), (0, rest_dim, 1))
                        shape_below = (end-start, rest_dim)
                    split_above.act_slices.append(slice_below)
                    split_above.out_shapes.append(shape_below)
                    split_above_edge_idx += 1
            if run_again:
                for split in splits_to_process:
                    sort_and_merge_outs(G, split)
                    compact_unused(G, split)
                    insert_unused_outputs(G, split)
                G.add_dimensions()
        return modified_graph
