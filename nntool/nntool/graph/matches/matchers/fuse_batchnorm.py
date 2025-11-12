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

import numpy as np

from nntool.graph.nngraph_graph_matcher import NNGraphMatcher
from nntool.graph.types import (ConstantInputNode, FilterNodeBase,
                                MatMulOpNode, MatMulTransposedNode, NNEdge,
                                ReshapeNode, TransposeNode)
from nntool.graph.types.conv2d import BatchNormalizationNode, Conv2DNode
from nntool.graph.types.fusions import FusionNodeBase
from nntool.graph.types.linear import LinearNode
from nntool.utils.graph import GraphView
from nntool.utils.graph_matcher_base import NodePattern, RepeatNodePattern

from ..matcher import (Matcher, description, groups, match_name, run_before,
                       run_qtune_on_match)

LOG = logging.getLogger(__name__)


def can_fuse_bn(bn_node, filt_node, w_shape, conv_after=False):
    bn_rank = len(bn_node.scale)
    if isinstance(filt_node, FilterNodeBase):
        if (bn_rank != 1 and
                bn_rank != (filt_node.filter_dim.in_c if conv_after else filt_node.filter_dim.out_c)):
            LOG.info(
                f'{filt_node.name} - weights shape does not match batch norm')
            return False
        if conv_after and isinstance(filt_node, Conv2DNode) and (filt_node.padding.h > 0 or filt_node.padding.w > 0):
            LOG.info(
                f'{filt_node.name} - Cannot fuse BN + Conv if padding present')
            return False
    else:
        if bn_rank > 1:
            w_rank = w_shape[-2] if not conv_after and isinstance(
                filt_node, MatMulTransposedNode) else w_shape[-1]
            if w_rank != bn_rank:
                LOG.info(
                    f'{filt_node.name} - weights shape does not match batch norm')
                return False
    return True


def fuse_bn(G, bn_node, filt_node, weights_node, biases_node):
    bn_rank = len(bn_node.scale)
    w_bn = bn_node.scale / np.sqrt(bn_node.epsilon + bn_node.running_variance)
    if weights_node.qtype and len(weights_node.qtype.scale) == len(w_bn):
        weights_node.qtype.scale *= w_bn
    else:
        weights = weights_node.dqvalue
        if isinstance(filt_node, FilterNodeBase):
            axis = filt_node.filter_dim.get_order_idx('out_c')
            weights_rank = len(filt_node.filter_dim)
            w_bn = w_bn.reshape([bn_rank] + ([1] * (weights_rank - axis - 1)))
            weights = weights * w_bn
        else:
            if bn_rank > 1 and not isinstance(filt_node, MatMulTransposedNode):
                weights = np.swapaxes(weights.copy(), -2, -1)
            # fold batch norm into conv weights and biases
            if bn_rank > 1:
                w_bn = np.diag(w_bn)
                weights = np.matmul(w_bn, weights)
            else:
                weights = weights * w_bn
            if bn_rank > 1 and not isinstance(filt_node, MatMulTransposedNode):
                weights = np.swapaxes(weights, -2, -1)
        weights_node.dqvalue = weights

    if biases_node is None:
        biases = np.zeros((weights.shape[-1],))
        biases_node = ConstantInputNode(
            G.unique_name(f'{filt_node.name}_biases'), value=biases)
        G.add_edge(NNEdge(from_node=biases,
                          to_node=filt_node, to_idx=2))
    elif not isinstance(biases_node, ConstantInputNode):
        return False
    else:
        biases = biases_node.dqvalue

    biases = bn_node.bias + ((biases - bn_node.running_mean) *
                             bn_node.scale / np.sqrt(bn_node.running_variance + bn_node.epsilon))
    biases_node.dqvalue = biases
    # if quantization is present copy the BN node quant to the filter output
    if G.quantization:
        bn_qrec = G.quantization.get(bn_node.name)
        filt_qrec = G.quantization.get(filt_node.name)
        if bn_qrec and bn_qrec.out_qs and filt_qrec:
            filt_qrec.out_qs = bn_qrec.out_qs
            del G.quantization[bn_node.name]
    return True


def fuse_bn_down(G, bn_node, filt_node, weights_node, biases_node):
    bn_w = bn_node.scale / np.sqrt(bn_node.epsilon + bn_node.running_variance)
    bn_bias = bn_node.bias - (bn_node.running_mean * bn_node.scale /
                              np.sqrt(bn_node.running_variance + bn_node.epsilon))
    org_weights = weights_node.dqvalue.copy()

    if biases_node is None:
        biases = np.zeros((filt_node.filter_dim.out_c,))
        biases_node = ConstantInputNode(
            G.unique_name(f'{filt_node.name}_biases'), value=biases)
        G.add_edge(NNEdge(from_node=biases,
                          to_node=filt_node, to_idx=2))
    else:
        biases = biases_node.dqvalue.copy()

    if isinstance(filt_node, Conv2DNode):
        new_weights = org_weights.transpose(
            filt_node.filter_dim.transpose_to_order(['out_c', 'in_c', 'h', 'w']))
        for o_c in range(filt_node.filter_dim.out_c):
            for i_c in range(filt_node.filter_dim.in_c):
                for fh in range(filt_node.filter_dim.h):
                    for fw in range(filt_node.filter_dim.w):
                        biases[o_c] += bn_bias[i_c] * \
                            new_weights[o_c, i_c, fh, fw]
                        new_weights[o_c, i_c, fh, fw] = new_weights[o_c,
                                                                    i_c, fh, fw] * bn_w[i_c]
        weights_node.dqvalue = new_weights.transpose(
            filt_node.filter_dim.transpose_from_order(['out_c', 'in_c', 'h', 'w']))
    elif isinstance(filt_node, LinearNode):
        new_weights = org_weights.transpose(
            filt_node.filter_dim.transpose_to_order(['out_c', 'in_c']))
        for o_c in range(filt_node.filter_dim.out_c):
            for i_c in range(filt_node.filter_dim.in_c):
                biases[o_c] += bn_bias[i_c] * new_weights[o_c, i_c]
                new_weights[o_c, i_c] = new_weights[o_c, i_c] * bn_w[i_c]
        weights_node.dqvalue = new_weights.transpose(
            filt_node.filter_dim.transpose_from_order(['out_c', 'in_c']))
    else:
        LOG.warning(f"{filt_node.name} do not support fold down batchnorm")
        return False
    biases_node.dqvalue = biases
    return True


def track_outc(nodes):
    """ Track the out_c axis of the filter to make sure that we can apply batch norm to the correct axis

    Args:
        nodes (List[NNNode]): Nodes to traverse in reverse order

    Returns:
        bool: True if BN can be fused
    """
    axis = None
    for node in [match.nngraph_op for match in reversed(nodes)]:
        if isinstance(node, FilterNodeBase):
            axis = node.out_dims[0].get_order_idx('c')
        elif isinstance(node, MatMulOpNode):
            axis = len(node.out_dims[0]) - 1
        elif isinstance(node, ReshapeNode):
            if axis is None:
                return False
            in_shape = node.in_dims[0].shape
            out_shape = node.out_dims[0].shape
            in_before = np.prod(in_shape[:axis], initial=1)
            in_after = np.prod(in_shape[axis+1:], initial=1)
            in_axis_dim = in_shape[axis]
            if in_axis_dim not in out_shape:
                return False
            axis = out_shape.index(in_axis_dim)
            out_before = np.prod(out_shape[:axis], initial=1)
            out_after = np.prod(out_shape[axis+1:], initial=1)
            if in_before != out_before or in_after != out_after:
                return False
        elif isinstance(node, TransposeNode):
            if axis is None:
                return False
            try:
                axis = node.transpose.index(axis)
            except ValueError:
                return False
        elif isinstance(node, BatchNormalizationNode):
            return axis == node.axis
        else:
            return False

def contains_fusable(G, op, tensor):
    node = op.nngraph_op
    return (node.quantize_internals and
            isinstance(node.contained_nodes()[0], (FilterNodeBase, MatMulOpNode)))


@match_name('fuse_batchnorm')
@description('Fuse batch normalization into MatMul/Conv')
@run_before('fuse_op_activation_scale8', 'fuse_op_activation_pow2',
            'fuse_gap_convs', 'fuse_gap_linear')
@groups('scaled', 'symmetric')
@run_qtune_on_match
class FuseBatchnorm(Matcher):

    def _match(self, G: GraphView, **kwargs):

        has_modified_graph = False
        pattern = NodePattern(BatchNormalizationNode, name="bn_node", inputs=[
            RepeatNodePattern(
                (
                    NodePattern(ReshapeNode, name='reshape') |
                    NodePattern(TransposeNode, name='transpose')
                ),
                then_element=(
                    NodePattern((FilterNodeBase, MatMulOpNode), name="filt_node") |
                    NodePattern(FusionNodeBase,
                                name="fusion_node",
                                where=contains_fusable)
                )
            )
        ])
        for match in NNGraphMatcher(pattern).match_graph(G):
            if not track_outc(match.nodes):
                continue
            filt_node, bn_node, weights_node, biases_node = self.get_nodes(
                G, match)
            if not isinstance(weights_node, ConstantInputNode):
                continue
            if biases_node is not None and not isinstance(biases_node, ConstantInputNode):
                continue
            if not can_fuse_bn(bn_node, filt_node, weights_node.dqvalue.shape):
                continue
            fuse_bn(G, bn_node, filt_node, weights_node, biases_node)
            G.remove_and_reconnect(bn_node, edge_class=NNEdge)
            has_modified_graph = True

        pattern = (
            NodePattern(
                (FilterNodeBase, MatMulOpNode),
                name="filt_node",
                inputs=[NodePattern(BatchNormalizationNode, name="bn_node")],
                match_all=False) |
            NodePattern(
                FusionNodeBase,
                name="fusion_node",
                where=contains_fusable,
                inputs=[NodePattern(BatchNormalizationNode, name="bn_node")],
                match_all=False
            ))
        for match in NNGraphMatcher(pattern).match_graph(G, trace=False):
            filt_node, bn_node, weights_node, biases_node = self.get_nodes(
                G, match)
            if not isinstance(weights_node, ConstantInputNode):
                continue
            if biases_node is not None and not isinstance(biases_node, ConstantInputNode):
                continue
            if isinstance(filt_node, MatMulOpNode):
                LOG.warning("MatMul Batchnorm fuse down not supported yet")
                continue
            if not can_fuse_bn(bn_node, filt_node, weights_node.dqvalue.shape, conv_after=True):
                continue
            fuse_bn_down(G, bn_node, filt_node, weights_node, biases_node)
            G.remove_and_reconnect(bn_node, edge_class=NNEdge)
            has_modified_graph = True

        return has_modified_graph

    def get_nodes(self, G, match):
        filt_node = match.get_nngraph_op('filt_node')
        if not filt_node:
            container_node = match.get_nngraph_op('fusion_node')
            filt_node = container_node.contained_nodes()[0]
        else:
            container_node = filt_node
        bn_node = match.get_nngraph_op('bn_node')
        filt_in_edges = G.indexed_in_edges(container_node.name)
        weights_node = filt_in_edges[1].from_node
        biases_node = filt_in_edges[2].from_node if len(
            filt_in_edges) > 2 else None

        return filt_node, bn_node, weights_node, biases_node
