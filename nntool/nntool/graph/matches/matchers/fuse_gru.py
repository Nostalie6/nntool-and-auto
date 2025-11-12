# Copyright (C) 2020, 2023  GreenWaves Technologies, SAS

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
from typing import TYPE_CHECKING, Optional, Sequence, Tuple, Union

import numpy as np

from nntool.graph.nngraph_graph_matcher import NNGraphMatcher
from nntool.graph.types import (ConstantInputNode, MatrixAddNode,
                                MatrixMulNode, MatrixSubNode, NNEdge,
                                SigmoidNode, SplitNode, TanHNode)
from nntool.graph.types.base import NNNodeBase
from nntool.graph.types.linear import LinearNode
from nntool.graph.types.tensor_shape import ReshapeNode
from nntool.utils.graph import GraphView
from nntool.utils.graph_matcher_base import (MatchResult, NodePattern,
                                             RepeatNodePattern, trace_func)

from ..matcher import (Matcher, description, groups, match_name,
                       run_qtune_on_match)

if TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph

LOG = logging.getLogger(__name__)


def maybe_reshape_then(pattern) -> NodePattern:
    return RepeatNodePattern(
        repeat_element=NodePattern(ReshapeNode),
        then_element=pattern
    )


def maybe_reshape_then_split(split_match_name) -> NodePattern:
    return maybe_reshape_then(NodePattern(SplitNode, name=split_match_name))


def check_split(match, split_name1, split_name2, split_x, split_ht_1) -> Union[Tuple[MatchResult, MatchResult], None]:
    split_ops = match.get_ops(split_name1, split_name2)
    if len(split_ops) != 2:
        return None, None
    if split_ops[0] != split_x or split_ops[1] != split_ht_1:
        if split_ops[1] != split_x or split_ops[0] != split_ht_1:
            return None, None
        return split_ops[1], split_ops[0]
    return split_ops


def find_linear(G: "NNGraph", split_node_name) -> MatchResult:
    # pattern = NodePattern(SplitNode, name="split", inputs=[
    #     maybe_reshape_then(NodePattern(LinearNode, name="linear", all_exclusive=False, inputs=[
    #         NodePattern('*', name="input"),
    #         NodePattern(ConstantInputNode, name="weights"),
    #         NodePattern(ConstantInputNode, name="biases")
    #     ]))
    # ])
    pattern = maybe_reshape_then(NodePattern(LinearNode, name="linear", all_exclusive=False, inputs=[
        NodePattern('*', name="input"),
        NodePattern(ConstantInputNode, name="weights"),
        NodePattern(ConstantInputNode, name="biases")
    ]))
    matches = list(NNGraphMatcher(pattern).match_graph(
        G, start_at_name=split_node_name))
    if len(matches) != 1:
        return None
    return matches[0]


def find_split_idx(G: "NNGraph", edge: NNEdge) -> Optional[int]:
    if isinstance(edge.from_node, SplitNode):
        return edge.from_idx
    if isinstance(edge.from_node, ReshapeNode):
        return find_split_idx(G, G.in_edges(edge.from_node)[0])
    return None


def find_split_idx_on_edges(G: "NNGraph", edges: Sequence[NNEdge]) -> Optional[int]:
    for edge in edges:
        split_idx = find_split_idx(G, edge)
        if split_idx is not None:
            return split_idx
    return None


def walk_up_from(G: "NNGraph", node: NNNodeBase, to_nodes: Sequence[NNNodeBase], min_step_idx) -> Sequence[NNNodeBase]:
    if node in to_nodes:
        return []
    if node.step_idx < min_step_idx:
        raise ValueError()
    result = []
    for edge in G.in_edges(node):
        result.extend(walk_up_from(G, edge.from_node, to_nodes, min_step_idx))
    return result


@match_name('fuse_gru')
@description('Fuse GRU operators')
@run_qtune_on_match
class FuseBatchnorm(Matcher):

    def _match(self, G: GraphView, **kwargs):

        has_modified_graph = False
        pattern = NodePattern(MatrixAddNode, name="Ht", allow_reorder=True, inputs=[
            NodePattern(MatrixMulNode, name="zt.ht-1", allow_reorder=True, all_exclusive=False, inputs=[
                NodePattern('*', name="ht-1"),
                NodePattern(SigmoidNode, name="zt1")
            ]),
            NodePattern(MatrixMulNode, name="(1-zt).ht", allow_reorder=True, inputs=[
                NodePattern(MatrixSubNode, name="(1-zt)", all_exclusive=False, inputs=[
                    NodePattern(ConstantInputNode, name="1"),
                    NodePattern(SigmoidNode, name="zt2", inputs=[
                        NodePattern(MatrixAddNode, name="zt_act", allow_reorder=True, inputs=[
                            maybe_reshape_then_split("zt_split_x"),
                            maybe_reshape_then_split("zt_split_ht-1")
                        ])
                    ])
                ]),
                NodePattern(TanHNode, name="ht_act", inputs=[
                    NodePattern(MatrixAddNode, name="ht_add", allow_reorder=True, inputs=[
                        maybe_reshape_then_split("wh_split_x"),
                        NodePattern(MatrixMulNode, name="ht_mul", allow_reorder=True, inputs=[
                            NodePattern(SigmoidNode, name="rt", inputs=[
                                NodePattern(MatrixAddNode, allow_reorder=True, name="rt_act", inputs=[
                                    maybe_reshape_then_split("rt_split_x"),
                                    maybe_reshape_then_split("rt_split_ht-1"),
                                ])
                            ]),
                            maybe_reshape_then_split("wh_split_ht-1")
                        ])
                    ])
                ])
            ])
        ])
        for match in NNGraphMatcher(pattern).match_graph(G, trace=trace_func):
            zts = match.get_ops("zt1", "zt2")
            # check zt is on same node
            if len(zts) != 2 or zts[0] != zts[1]:
                continue
            # wh splits are guaranteed to be in the right order since they are in different
            # places in the matcher. Use them to label the splits x and ht-1
            split_ops = match.get_ops("wh_split_x", "wh_split_ht-1")
            if len(split_ops) != 2 or split_ops[0] == split_ops[1]:
                continue
            split_x, split_ht_1 = split_ops
            splits = {}
            split_idx = {}
            error_seen = False
            num_cells = None
            # now verify and shuffle the other matches
            for match_name1, match_name2, idx_match in [
                ("zt_split_x", "zt_split_ht-1", "zt_act"),
                ("rt_split_x", "rt_split_ht-1", "rt_act"),
                    ("wh_split_x", "wh_split_ht-1", "ht_mul")]:
                split_x_match, split_ht_1_match = check_split(
                    match, match_name1, match_name2, split_x, split_ht_1)
                splits[match_name1] = split_x_node = split_x_match.nngraph_op
                splits[match_name2] = split_ht_1_node = split_ht_1_match.nngraph_op
                # get the order of the different gates in the splits
                split_idx[idx_match[0:2]] = find_split_idx_on_edges(
                    G, match.get_op(idx_match).input)
                for node in [split_x_node, split_ht_1_node]:
                    node_num_cells = np.prod(node.in_dims[0].shape)
                    if num_cells is not None and node_num_cells != num_cells:
                        break
                    num_cells = node_num_cells
                else:
                    continue
                error_seen = True
                break
            if error_seen or num_cells % 3 != 0:
                continue
            num_cells = num_cells//3

            # TODO - Find linear is buggy
            filter_x = find_linear(G, split_x.name)
            if not filter_x:
                continue
            filter_x_node = filter_x.get_op("linear").nngraph_op
            filter_x_input = filter_x.get_op("input").nngraph_op
            filter_x_weights = filter_x.get_op("weights").nngraph_op
            filter_x_biases = filter_x.get_op("biases").nngraph_op
            filter_ht_1 = find_linear(G, split_ht_1.name)
            if not filter_ht_1:
                continue
            filter_ht_1_node = filter_ht_1.get_op("linear").nngraph_op
            filter_ht_1_input = filter_ht_1.get_op("input").nngraph_op
            filter_ht_1_weights = filter_ht_1.get_op("weights").nngraph_op
            filter_ht_1_biases = filter_ht_1.get_op("biases").nngraph_op
            if num_cells != np.prod(filter_ht_1_node.in_dims[0].shape):
                continue
            num_inputs = np.prod(filter_x_node.in_dims[0].shape)
            input_nodes = [filter_x_input, filter_ht_1_input]
            min_step_idx = min(
                input_nodes, key=attrgetter("step_idx")).step_idx
            try:
                contained_nodes = walk_up_from(G, match.get_op(
                    "Ht").nngraph_op, input_nodes, min_step_idx)
            except ValueError:
                continue
            x = 0
            # split the weights and biases
            # calculate number of cells and input size
            # linear_before_reset = 1 for this match pattern
            # build GRU op

        return has_modified_graph
