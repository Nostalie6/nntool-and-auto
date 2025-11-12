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

import numpy as np

from nntool.graph.matches.match_utils import reshape_moves_axis
from nntool.graph.nngraph_graph_matcher import NNGraphMatcher
from nntool.graph.types import (ConstantInputNode, ConvFusionNode,
                                FilterNodeBase, LinearFusionNode,
                                MatrixAddNode, MatrixMulNode, OutputNode,
                                ReluNode, ReshapeNode, SplitNode,
                                TransposeNode)
from nntool.utils.graph import GraphView
from nntool.utils.graph_matcher_base import (NodePattern,
                                             NonExclusiveEdgePattern,
                                             RepeatNodePattern)

from ..matcher import (Matcher, description, groups, match_name, run_before,
                       run_qtune_on_match)

LOG = logging.getLogger(__name__)

# TODO - verify with quantized constants

OPS = {
    MatrixAddNode: (np.add, False),
    MatrixMulNode: (np.multiply, True)
}

def fuse_bias(G, filter_node, other_idx, op, flat_value, idx):
    edge = G.indexed_in_edges(filter_node.name)[idx]
    node = edge.from_node
    # flat value is dequantized so we operate on the dequantized value
    # on the weights or biases node
    if other_idx == 0:
        node.dqvalue = op(flat_value, node.dqvalue)
    else:
        node.dqvalue = op(node.dqvalue, flat_value)

def track_out_c(G, node, bias_node, filter_container=None, out_c=None):
    if out_c is None:
        out_c = node.filter_dim.get_order_idx('out_c')
        if filter_container is not None:
            node = filter_container
    elif isinstance(node, TransposeNode):
        out_c = node.transpose.index(out_c)
    elif isinstance(node, SplitNode):
        if out_c == node.axis:
            return None
    elif isinstance(node, ReshapeNode):
        out_c = reshape_moves_axis(
            node.old_shape.shape,
            node.shape.shape,
            out_c
        )
        if out_c is None:
            return out_c
    elif isinstance(node, ReluNode):
        pass
    elif node == bias_node:
        return out_c
    else:
        raise NotImplementedError("unexpected node")
    out_node = next(edge.to_node for edge in G.out_edges(node) if not(isinstance(edge.to_node, OutputNode)))
    return track_out_c(G, out_node, bias_node, out_c=out_c)

def ones_broadcast_to(from_shape, to_shape):
    return ([1] * (len(to_shape) - len(from_shape))) + list(from_shape)


@match_name('fuse_external_bias')
@description('Fuse bias addition after filter with filter bias')
@groups('scaled', 'symmetric')
@run_before('fuse_gap_convs', 'fuse_op_activation_scale8', 'fuse_op_activation_pow2', 'move_pooling_scale8',
            'fuse_gap_linear',
            'move_activations_up')
@run_qtune_on_match
class MatchExternalBias(Matcher):
    def _match(self, G: GraphView, **kwargs):
        pattern = NodePattern((MatrixAddNode, MatrixMulNode), name="bias_node", allow_reorder=True, inputs=[
            NonExclusiveEdgePattern(NodePattern(
                ConstantInputNode, name='bias_constant')),
            RepeatNodePattern(
                (
                    NodePattern(ReshapeNode, name='reshape') |
                    NodePattern( # pass splits that have only one real output
                        SplitNode,
                        name='split').where(lambda G, node: (
                            sum(1 for edge in G.out_edges(node)
                                if not (isinstance(edge.to_node, OutputNode) and edge.to_node.not_used)) == 1)) |
                    NodePattern(TransposeNode, name='transpose')
                    # NodePattern(ReluNode, name="relu").where(
                    #     lambda G, node: node.lower_bound == 0 and node.upper_bound is None)
                ),
                then_element=NodePattern((ConvFusionNode, LinearFusionNode, FilterNodeBase), name="filter")
            )
        ])
        has_modified_graph = False
        for match in NNGraphMatcher(pattern).match_graph(G):
            constant_node = match.get_nngraph_op('bias_constant')
            filter_node = match.get_nngraph_op('filter')
            bias_node = match.get_nngraph_op('bias_node')
            if isinstance(filter_node, (ConvFusionNode, LinearFusionNode)):
                inner_nodes = filter_node.contained_nodes()
                if len(inner_nodes) != 2 or not isinstance(inner_nodes[1], ReluNode):
                    continue
                if isinstance(bias_node, MatrixAddNode) or np.any(constant_node.dqvalue < 0):
                    continue
                filter_container = filter_node
                filter_node = inner_nodes[0]
                relu_node = inner_nodes[1]
            else:
                filter_container = filter_node
                relu_node = match.get_nngraph_op('relu_node')
            const_size = constant_node.value.size
            if const_size != 1 and const_size != filter_node.filter_dim.out_c:
                continue
            # Can't fuse additive bias via relu. Can't fuse negative mul constant via relu
            if relu_node and (isinstance(bias_node, MatrixAddNode) or np.any(constant_node.value < 0)):
                continue
            out_c_idx_at_bias_node = track_out_c(G, filter_node, bias_node, filter_container=filter_container)
            if out_c_idx_at_bias_node is None:
                continue
            in_edges = G.indexed_in_edges(bias_node)
            out_edges = G.out_edges(bias_node)
            const_idx = next(
                iter(edge.to_idx for edge in in_edges if edge.from_node ==
                     constant_node)
            )
            other_idx = 0 if const_idx else 1
            other_shape = bias_node.in_dims[other_idx].shape
            const_shape = constant_node.value.shape
            if len(other_shape) > len(const_shape):
                const_shape = ones_broadcast_to(const_shape, other_shape)
            if const_shape[out_c_idx_at_bias_node] != const_size and \
                not (np.prod(const_shape) == const_size and const_size in const_shape):
                continue
            G.remove(constant_node)
            G.remove(bias_node)
            if len(const_shape) > len(other_shape):
                reshape = ReshapeNode(G.unique_name(f'{bias_node}_reshape'),
                                      old_shape=other_shape,
                                      shape=ones_broadcast_to(other_shape, const_shape))
                G.add_edge(in_edges[other_idx].clone(
                    to_node=reshape, to_idx=0))
                for edge in out_edges:
                    G.add_edge(edge.clone(from_node=reshape, from_idx=0))
            else:
                for edge in out_edges:
                    G.add_edge(edge.clone(
                        from_node=in_edges[other_idx].from_node, from_idx=in_edges[other_idx].from_idx))

            op, weights_and_biases = OPS[bias_node.__class__]
            has_modified_graph = True
            LOG.info("fusing bias in %s into %s",
                     constant_node.name, filter_node.name)
            fuse_bias(G, filter_container, other_idx, op,
                           constant_node.dqvalue.flatten(), 2)
            if weights_and_biases:
                LOG.info("fusing multiplicative bias in %s into %s",
                         constant_node.name, filter_node.name)
                weights_shape = [dim if axis == filter_node.filter_dim.get_order_idx('out_c') else 1
                                 for axis, dim in enumerate(filter_node.filter_dim)]
                value = constant_node.dqvalue.reshape(weights_shape) if constant_node.dqvalue.size != 1 else constant_node.dqvalue.flatten()
                fuse_bias(G, filter_container, other_idx, op, value, 1)

        return has_modified_graph
