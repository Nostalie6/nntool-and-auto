# Copyright (C) 2020  GreenWaves Technologies, SAS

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
from typing import Tuple
import numpy as np
from nntool.graph.dim import Dim
from nntool.graph.types import ConcatNode, NNEdge, SplitNode, TransposeNode, ReshapeNode
from nntool.graph.types.misc import (CopyNode, NoOPNode)
from nntool.utils.compatible_transposes import find_combination
from nntool.utils.graph import GraphView

from ..match_utils import search_down
from ..matcher import Matcher, description, groups, match_name, run_before, run_again_on_match

LOG = logging.getLogger(__name__)


def reduce_slices(slices, shapes):
    res_slice = []
    res_shape = []
    for slice_axis, shape_axis in zip(zip(*slices), zip(*shapes)):
        if slice_axis[0] == slice_axis[1]:
            res_slice.append(slice_axis[0])
            res_shape.append(shape_axis[0])
        else:
            res_slice.append(
                (slice_axis[0][0],
                 slice_axis[-1][1],
                 slice_axis[0][2]))
            res_shape.append(sum(shape_axis))
    return tuple(res_slice), tuple(res_shape)


def remove_edges(G, edges):
    if not edges:
        return
    edges = edges.copy()
    while len(edges) > 1:
        edge = edges.pop(0)
        G.remove(edge.to_node)
        if G.quantization:
            nid = edge.to_node.name
            if nid in G.quantization:
                del G.quantization[nid]
    try:
        G.remove_edge(edges[0])  # @IgnoreException
    except KeyError:
        pass

def get_possible_axes(shape: Tuple[int], axis: int, all_ones) -> Tuple[int]:
    axes = [axis]
    for test_axis in range(axis-1, -1, -1):
        if shape[test_axis] == 1:
            axes.append(test_axis)
        else:
            if all_ones:
                axes.append(test_axis)
            break
    for test_axis in range(axis+1, len(shape)):
        if shape[test_axis] == 1:
            axes.append(test_axis)
        else:
            break
    return tuple(sorted(axes))

def search_concat(G, edge: NNEdge, left_side):
    to_node = edge.to_node
    go_further = False
    if isinstance(to_node, ConcatNode):
        if to_node.axis == 0:
            if left_side == 1:
                return [edge]
        if np.prod(to_node.in_dims[edge.to_idx].shape[:to_node.axis]) == left_side:
            return [edge]
    elif isinstance(to_node, CopyNode):
        go_further = True
    elif isinstance(to_node, ReshapeNode):
        # logic here is that we can pass if the reshape if the left side i.e. the shape
        # before the split axis is still identifiable
        if left_side == 1: # special case for axis 0 (and 1s in all dims up to axis)
            go_further = True
        else:
            # reduce the new shape from the LHS to match the old LHS
            red = 1
            for dim in to_node.shape.shape:
                red *= dim
                if red == left_side:
                    go_further = True
                    break
    elif isinstance(to_node, TransposeNode) and to_node.no_model_code:
        go_further = True
    if go_further:
        out_edges = G.out_edges(to_node)
        if len(out_edges) == 1:
            res = search_concat(G, out_edges[0], left_side)
            if res:
                return [edge] + res
    return []

@groups('*')
@match_name("split_concat")
@run_before('remove_copies')
@description("removes splits that go to concats where all the out edges of the split are in sequence in the concat")
@run_again_on_match('remove_noops', 'remove_not_used')
class SplitConcatMatch(Matcher):
    def _match(self, G: GraphView, **kwargs) -> bool:
        edge_groups = []
        for node in G.nodes(node_classes=SplitNode):
            if node.in_dims is None:
                continue
            cur_group = None # groups of split edges that could be joined
            left_size = 1 if node.axis == 0 else np.prod(node.in_dims[0].shape[:node.axis])
            for out_edge_bundle in G.indexed_out_edges(node):
                if len(out_edge_bundle) == 1:
                    out_edge = out_edge_bundle[0]
                    concat_node_edges = search_concat(G, out_edge, left_size)
                    if concat_node_edges:
                        if cur_group:
                            this_concat_edge = concat_node_edges[-1]
                            last_concat_edge = cur_group[-1][-1]
                            if (this_concat_edge.to_node == last_concat_edge.to_node and
                                    this_concat_edge.to_idx == last_concat_edge.to_idx + 1):
                                cur_group.append(concat_node_edges)
                                continue
                            if len(cur_group) > 1:
                                edge_groups.append(cur_group)
                        cur_group = [concat_node_edges]
                        continue
                if cur_group:
                    if len(cur_group) > 1:
                        edge_groups.append(cur_group)
                    cur_group = None
            if cur_group:
                if len(cur_group) > 1:
                    edge_groups.append(cur_group)
                cur_group = None
        # we leave the splits and concats after this since they will be cleared up by remove_noops
        for edge_group in edge_groups:
            split_node = edge_group[0][0].from_node
            concat_node = edge_group[0][-1].to_node
            from_idx = edge_group[0][0].from_idx
            to_idx = edge_group[-1][0].from_idx
            from_concat_idx = edge_group[0][-1].to_idx
            to_concat_idx = edge_group[1][-1].to_idx
            LOG.info(
                f"combining outputs {from_idx}:{to_idx} on split node {split_node.name} "
                f"followed by concat {concat_node.name}")
            # combine slices and shapes on edges in group
            new_slice, new_slice_shape = reduce_slices(
                split_node.act_slices[from_idx:to_idx+1],
                split_node.out_shapes[from_idx:to_idx+1]
            )
            new_concat_shape = Dim.combine(
                [concat_node.in_dims[idx]
                    for idx in range(from_concat_idx, to_concat_idx+1)],
                concat_node.axis)
            split_node.act_slices = list(split_node.act_slices[:from_idx]) + [
                new_slice] + list(split_node.act_slices[to_idx+1:])

            # the slice may need to reshape since we will remove everything in between
            split_node.out_shapes = (
                list(split_node.out_shapes[:from_idx]) +
                [list(new_slice_shape)] +
                list(split_node.out_shapes[to_idx+1:])
            )

            # remove all edges and intermediate nodes on all edge groups
            for edge_list in edge_group:
                remove_edges(G, edge_list)

            edge_from_node = split_node
            edge_from_idx = edge_group[0][0].from_idx
            if tuple(new_concat_shape) != split_node.out_shapes:
                # There was a reshape so put it back
                reshape = ReshapeNode(f"{split_node.name}_reshape", shape=new_concat_shape)
                G.add_edge(NNEdge(from_node=edge_from_node,
                            from_idx=edge_from_idx,
                            to_node=reshape,
                            to_idx=0))
                edge_from_node = reshape
                edge_from_idx = 0

            # add back a direct edge to the first idx
            G.add_edge(NNEdge(from_node=edge_from_node,
                            from_idx=edge_from_idx,
                            to_node=concat_node,
                            to_idx=edge_group[0][-1].to_idx))

            out_edge_bundles = G.indexed_out_edges(split_node)
            # move edges beyond the edge group after the first index
            for offset, edge_list in enumerate(out_edge_bundles[to_idx+1:]):
                assert len(edge_list) == 1
                edge = edge_list[0]
                G.remove_edge(edge)
                G.add_edge(NNEdge.clone(edge, from_idx=from_idx+1+offset))
            # reindex the in edges in the concat
            from_idx = edge_group[0][-1].to_idx
            to_idx = edge_group[-1][-1].to_idx
            in_edges = G.indexed_in_edges(concat_node)
            for offset, in_edge in enumerate(in_edges[to_idx+1:]):
                G.remove_edge(in_edge)
                G.add_edge(NNEdge.clone(in_edge, to_idx=from_idx+1+offset))
            G.add_dimensions()

        return bool(edge_groups)
