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
from itertools import groupby

import numpy as np

from nntool.graph.nngraph_graph_matcher import NNGraphMatcher
from nntool.graph.types import ExpressionFusionNode, QuantizeNode, NNEdge
from nntool.quantization.quantizer.quantizer_v3 import QuantizerV3
from nntool.utils.graph import GraphView
from nntool.utils.graph_matcher_base import (NodePattern,
                                             NonExclusiveEdgePattern)

from ..matcher import (Matcher, description, groups, match_name, run_before,
                       run_qtune_on_match)

LOG = logging.getLogger(__name__)


@match_name('fuse_quantize_to_expression')
@description('Create new outputs for expressions with multiple quantizers')
# @groups('scaled', 'symmetric')
# @run_qtune_on_match
class FuseQuantizeToExpression(Matcher):

    def _match(self, G: GraphView, **kwargs):
        has_modified_graph = False
        if not G.quantization:
            return has_modified_graph

        pattern = NodePattern(
            QuantizeNode,
            name="quantize_node", inputs=[
                NonExclusiveEdgePattern(
                    NodePattern(
                        ExpressionFusionNode, name='expression'))])
        for expr_node, quantizers in NNGraphMatcher(pattern).match_graph(G, group_by_name="expression"):
            exp_edges = set()
            for quant in quantizers:
                exp_edges |= quant.get_tensor("expression")

            expr_node_stats = G.quantization and G.quantization.stats.get(expr_node.name)
            has_modified_expression = False
            qtypes = {
                edge.to_pair: G.quantization[edge.to_node.name].in_qs[edge.to_idx]
                for edge_bundle in G.indexed_out_edges(expr_node)
                for edge in edge_bundle
            }
            for out_idx, grouped_edges in groupby(exp_edges, lambda x: x.from_idx):
                out_symbol_name = expr_node.output_symbols[out_idx]
                # create an intermediary symbol pointing to out_symbol. Return created symbol name.
                inter_symbol_name, inter_func = expr_node.move_out_to_inter(out_symbol_name)
                if expr_node_stats:
                    expr_stats =expr_node_stats['expression']
                    expr_stats[inter_symbol_name] = expr_stats[inter_func.name]
                for edge in grouped_edges:
                    has_modified_graph = True
                    has_modified_expression = True
                    quant_node = edge.to_node
                    old_edges = G.out_edges(quant_node)
                    G.remove(quant_node)
                    if out_symbol_name:
                        new_output_name, new_idx = out_symbol_name, out_idx
                        out_symbol_name = None
                        LOG.info("removing quantizer %s", 
                                quant_node.name)
                    else:
                        new_output_name, new_idx = expr_node.copy_inter_to_new_output(inter_symbol_name)
                        LOG.info("removing quantizer %s and adding extra expression output %s", 
                                quant_node.name, new_output_name)
                    if expr_node_stats:
                        expr_node_stats['range_out'].append(expr_node_stats['range_out'][out_idx])
                    for quant_out_edge in old_edges:
                        G.add_edge(NNEdge(from_node=expr_node, from_idx=new_idx,
                                          to_node=quant_out_edge.to_node, to_idx=quant_out_edge.to_idx))
                        qtypes[quant_out_edge.to_pair] = G.quantization[
                            quant_out_edge.to_node.name].in_qs[quant_out_edge.to_idx]

            if has_modified_expression:
                G.add_dimensions()
                quantizer = QuantizerV3.from_quantized_graph(G)
                quantizer.visit_node(expr_node, qtypes)

        if has_modified_graph:
            quantizer = QuantizerV3.from_quantized_graph(G)
            quantizer.eliminate_quantizers()

        return has_modified_graph
