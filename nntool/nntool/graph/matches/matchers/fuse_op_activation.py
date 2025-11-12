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
from abc import abstractmethod

from nntool.graph.types import (ActivationFusionNode, ActivationNodeBase,
                         BroadcastableActivationFusionNode,
                         ExpressionFusionNode, GlobalPoolingNodeBase,
                         HSigmoidNode,
                         HSwishNode, LeakyNode,
                         MatMulOpFusionNode, MatMulOpNode,
                         MatrixAddNode, NNEdge, PoolingNodeBase,
                         ReluNode, SigmoidNode)
from nntool.graph.types.tensor_arithmetic import MatMulTransposedNode
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, groups, match_name,
                       run_adjust_on_match, run_after, run_again_on_match,
                       run_qtune_on_match)
from .fuse_gap_convs import fuse_expression_activation

LOG = logging.getLogger(__name__)


VALID_GEN_ACTIVATIONS_POW2 = (
    ReluNode,
)

VALID_GEN_ACTIVATIONS_SQ8 = (
    ReluNode,
    LeakyNode,
    HSigmoidNode,
    HSwishNode,
    SigmoidNode,
)

VALID_MATMUL_ACTIVATIONS_POW2 = (
    ReluNode,
    LeakyNode,
    HSigmoidNode,
    HSwishNode,
    SigmoidNode
)

VALID_GEN_ACTIVATIONS_FLOAT = (
    ReluNode,
    LeakyNode,
    HSigmoidNode,
    HSwishNode,
    SigmoidNode
)

EXPR = (
    ExpressionFusionNode,
)

def not_broadcasted(node):
    return all(tuple(node.in_dims[0]) == tuple(in_dim) for in_dim in node.in_dims[1:])


VALID_FUSIONS = {
    PoolingNodeBase: {
        'scaled': (VALID_GEN_ACTIVATIONS_SQ8+EXPR, ActivationFusionNode),
        'symmetric': (VALID_GEN_ACTIVATIONS_POW2+EXPR, ActivationFusionNode),
        'float': (VALID_GEN_ACTIVATIONS_FLOAT+EXPR, ActivationFusionNode),
    },
    GlobalPoolingNodeBase: {
        'scaled': (VALID_GEN_ACTIVATIONS_SQ8+EXPR, ActivationFusionNode),
        'symmetric': (VALID_GEN_ACTIVATIONS_POW2, ActivationFusionNode),
        'float': (VALID_GEN_ACTIVATIONS_FLOAT+EXPR, ActivationFusionNode),
    },
    MatMulOpNode: {
        'scaled': (VALID_GEN_ACTIVATIONS_SQ8+EXPR, MatMulOpFusionNode),
        'symmetric': (VALID_GEN_ACTIVATIONS_POW2+EXPR, MatMulOpFusionNode),
        'float': (VALID_GEN_ACTIVATIONS_FLOAT+EXPR, MatMulOpFusionNode),
    },
    MatMulTransposedNode: {
        'scaled': (VALID_GEN_ACTIVATIONS_SQ8+EXPR, MatMulOpFusionNode),
        'symmetric': (VALID_GEN_ACTIVATIONS_POW2+EXPR, MatMulOpFusionNode),
        'float': (VALID_GEN_ACTIVATIONS_FLOAT+EXPR, MatMulOpFusionNode),
    }
}

VALID_FUSIONS_POST_EXPRESSIONS = {
    MatrixAddNode: {
        'scaled': (VALID_GEN_ACTIVATIONS_SQ8, BroadcastableActivationFusionNode, not_broadcasted),
        'symmetric': (VALID_GEN_ACTIVATIONS_POW2, BroadcastableActivationFusionNode, not_broadcasted),
        'float': (VALID_GEN_ACTIVATIONS_FLOAT, BroadcastableActivationFusionNode, not_broadcasted),
    },
}

ALL_VALID_FUSIONS = {}
ALL_VALID_FUSIONS.update(VALID_FUSIONS)
ALL_VALID_FUSIONS.update(VALID_FUSIONS_POST_EXPRESSIONS)

class FusionMatch():
    def __init__(self, default_ktype, valid_fusions) -> None:
        self.node = None
        self.active = None
        self.default_ktype = default_ktype
        self.match_rec = None
        self.fusions_class = None
        self.order = []
        self.valid_fusions = valid_fusions

    def add_node(self, G, params):
        if self.node is None:
            if params.__class__ in self.valid_fusions:
                self.node = params
                nid = params.name
                if G.quantization and nid in G.quantization:
                    qrec = G.quantization[nid]
                    current_ktype = qrec.ktype
                else:
                    current_ktype = self.default_ktype
                if current_ktype not in self.valid_fusions[params.__class__]:
                    return None
                match_rec = self.valid_fusions[params.__class__][current_ktype]
                if len(match_rec) == 3:
                    if not match_rec[2](params):
                        return None
                self.match_rec = match_rec
                self.order.append(params)
                return self
            return None
        if params.__class__ not in self.match_rec[0]:
            return None
        if isinstance(params, ExpressionFusionNode) and not fuse_expression_activation(params):
            return None
        self.order.append(params)
        self.active = params
        self.fusions_class = self.match_rec[1]
        return self

    @property
    def fusion_type(self):
        return '_'.join([params.CLS_OP_NAME if not isinstance(params, ActivationNodeBase)
                         else 'active' for params in self.order])


@run_qtune_on_match
@run_adjust_on_match
class MatchOpActivation(Matcher):
    VALID_FUSIONS=None

    @property
    @abstractmethod
    def _default_ktype(self):
        raise NotImplementedError()

    def get_node_list(self, G, params, result):
        if not result.add_node(G, params):
            return result
        out_edges = G.out_edges(params.name)
        if len(out_edges) > 1:
            return result
        return self.get_node_list(G, out_edges[0].to_node, result)

    def _match(self, G: GraphView, **kwargs):
        has_modified_graph = False

        for node in G.nodes(node_classes=tuple(self.VALID_FUSIONS.keys())):
            node_list = self.get_node_list(
                G, node, FusionMatch(self._default_ktype, self.VALID_FUSIONS))
            if node_list is None or len(node_list.order) < 2:
                continue
            LOG.info("fusing nodes %s", ",".join(
                (node.name for node in node_list.order)))
            has_modified_graph = True
            subgraph = GraphView()
            last_node = None
            for snode in node_list.order:
                if last_node is not None:
                    subgraph.add_edge(
                        NNEdge(from_node=last_node, to_node=snode))
                last_node = snode
            # assumption here is that the first node could have multiple inputs but definitely has only
            # one output
            input_mapping = [[(node_list.node, idx)]
                             for idx in range(G.num_in_edges(node_list.node.name))]
            output_mapping = [(last_node, 0)]
            pnode = node_list.fusions_class(
                node_list.node.name + '_fusion',
                fusion_type=node_list.fusion_type,
                subgraph=subgraph,
                input_mapping=input_mapping,
                output_mapping=output_mapping)
            if G.quantization:
                # TODO - stats
                for fnode in pnode.contained_nodes():
                    G.quantization.move_to_fusion(fnode, pnode)
            in_edges = G.in_edges(node_list.node.name)
            out_edges = G.out_edges(last_node.name)
            for snode in node_list.order:
                G.remove(snode)
            for edge in in_edges:
                G.add_edge(NNEdge(edge.from_node, pnode,
                                  from_idx=edge.from_idx, to_idx=edge.to_idx))
            for edge in out_edges:
                G.add_edge(NNEdge(pnode, edge.to_node,
                                  from_idx=edge.from_idx, to_idx=edge.to_idx))



        return has_modified_graph


@groups('scaled')
@match_name("fuse_op_activation_scale8")
@description('Fuse non-filter nodes and activations to match GAP AutoTiler SQ8 kernels')
@run_after('fuse_gap_pool', 'fuse_external_bias_matmul')
@run_again_on_match('common_fused_expressions')
class MatchOpActivationScaleKernels(MatchOpActivation):
    VALID_FUSIONS=ALL_VALID_FUSIONS
    @property
    def _default_ktype(self):
        return 'scaled'

# TODO - Check this with v3 quantizer (MC)
# @groups('scaled')
# @match_name("fuse_op_activation_postexp_scale8")
# @description('Fuse non-filter nodes and activations after expression fuser to match GAP AutoTiler SQ8 kernels')
# @run_again_on_match('common_fused_expressions')
# @run_after('expression_matcher')
# class MatchOpActivationScaleKernelsPostExpression(MatchOpActivation):
#     VALID_FUSIONS=VALID_FUSIONS_POST_EXPRESSIONS
#     @property
#     def _default_ktype(self):
#         return 'scaled'

@groups('symmetric')
@match_name("fuse_op_activation_pow2")
@description('Fuse non-filter nodes and activations to match GAP AutoTiler POW2 kernels')
@run_after('fuse_gap_pool', 'fuse_external_bias_matmul')
@run_again_on_match('common_fused_expressions')
class MatchOpActivationPow2Kernels(MatchOpActivation):
    VALID_FUSIONS=ALL_VALID_FUSIONS
    @property
    def _default_ktype(self):
        return 'symmetric'
