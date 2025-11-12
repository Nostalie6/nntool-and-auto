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

from nntool.graph.dim import Dim
from nntool.graph.matches.matchers.remove_unnecessary_quantize_operators import \
    RemoveUnnecessaryQuantizeOperators
from nntool.graph.types import (ConstantInputNode, MatrixAddNode, MatrixDivNode,
                         MatrixMulNode, NNEdge, TransposeNode, ReshapeNode)
from nntool.graph.types.tensor_arithmetic import MatMulOpNode, MatMulTransposedNode
from nntool.utils.graph import GraphView

from ..matcher import Matcher, description, groups, match_name, run_after

LOG = logging.getLogger(__name__)


@match_name('fuse_external_pwop_matmul')
@description('Fuse piecewise operation after matmul')
@groups('scaled', 'symmetric')
@run_after('fuse_external_bias_matmul')
class MatchExternalPWMatmul(Matcher):

    def _match(self, G: GraphView, **kwargs):
        has_modified_graph = False
        has_transposed = False
        for params in G.nodes(node_classes=MatMulOpNode):
            matmul = params
            seen_reshape = []
            while True:
                out_edges = G.out_edges(params.name)
                # can't fuse if there is a branch
                if len(out_edges) > 1:
                    break
                params_in = G.indexed_in_edges(matmul.name)[0:2]
                consts = [edge.from_node for edge in params_in if isinstance(edge.from_node, ConstantInputNode)]
                if len(consts) == 0:
                    break
                out_edge = out_edges[0]
                op_node = out_edge.to_node
                if isinstance(op_node, ReshapeNode):
                    seen_reshape.append(op_node)
                    params = op_node
                    continue

                # must be a valid matrix op
                if not isinstance(op_node, (MatrixMulNode, MatrixAddNode, MatrixDivNode)):
                    break

                # other edge to the op must be a constant
                other_idx = 1 if out_edge.to_idx == 0 else 0
                other_in_edge = G.indexed_in_edges(op_node.name)[other_idx]
                if not isinstance(other_in_edge.from_node, ConstantInputNode):
                    break
                const_node = other_in_edge.from_node
                remove_constant = len(G.out_edges(const_node.name))

                flat_value = const_node.dqvalue.flatten()
                out_shape = matmul.out_dims[0].shape
                if len(flat_value) != out_shape[-1] and len(flat_value) != 1:
                    LOG.info("can't fuse %s into %s - value shape is not correct for op",
                             const_node.name, matmul.name)
                    break

                out_edges = G.out_edges(op_node.name)
                G.remove(op_node)
                if remove_constant:
                    G.remove(const_node)
                out_node = seen_reshape[-1] if seen_reshape else matmul
                for edge in out_edges:
                    G.add_edge(NNEdge(from_node=out_node,
                                      to_node=edge.to_node, to_idx=edge.to_idx))

                matmul_weights = consts[0]
                matmul_biases = G.indexed_in_edges(matmul.name)[2].from_node
                if isinstance(op_node, MatrixMulNode):
                    matmul_weights.value = matmul_weights.dqvalue * flat_value
                    matmul_biases.value = matmul_biases.dqvalue * flat_value
                elif isinstance(op_node, MatrixDivNode):
                    matmul_weights.value = matmul_weights.dqvalue / flat_value
                    matmul_biases.value = matmul_biases.dqvalue / flat_value
                elif isinstance(op_node, MatrixAddNode):
                    matmul_biases.value = matmul_biases.dqvalue + flat_value
                G.add_dimensions()
                if G.quantization:
                    G.quantize(None)
                    RemoveUnnecessaryQuantizeOperators().match(G)

        if has_transposed:
            G.adjust_order()

        return has_modified_graph
