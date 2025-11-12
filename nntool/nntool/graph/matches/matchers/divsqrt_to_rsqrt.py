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
from nntool.graph.types import SqrtOpNode, MatrixDivNode, MatrixMulNode, RSqrtOpNode 
from nntool.utils.graph import GraphView
from nntool.utils.graph_matcher_base import NodePattern

from ..matcher import (Matcher, description, groups, match_name, run_before,
                       run_qtune_on_match)

LOG = logging.getLogger(__name__)


@match_name('divsqrt_to_rsqrt')
@description('Fuse bias addition after filter with filter bias')
@run_before('expression_matcher')
@groups('symmetric', 'scaled')
@run_qtune_on_match
class MatchDivSqrtToRsqrt(Matcher):
    def _match(self, G: GraphView, **kwargs):
        has_modified = False
        for sqrt_node in G.nodes(SqrtOpNode):
            out_edges = G.out_edges(sqrt_node)
            if not all([isinstance(edge.to_node, MatrixDivNode) for edge in out_edges]):
                continue
            for out_edge in out_edges:
                div_node = out_edge.to_node
                G.replace_node(sqrt_node, RSqrtOpNode(f"Inv_{sqrt_node.name}"))
                G.replace_node(div_node, MatrixMulNode(f"Inv_{div_node.name}"))
                has_modified = True
                if G.quantization and G.quantization.stats:
                    G.quantization.stats[f"Inv_{sqrt_node.name}"] = G.quantization.stats[div_node.name]
                    G.quantization.stats[f"Inv_{div_node.name}"] = G.quantization.stats[div_node.name]

        return has_modified

