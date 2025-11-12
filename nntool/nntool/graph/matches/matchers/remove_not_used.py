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

from nntool.graph.types import CopyNode, OutputNode
from nntool.graph.types.base import NNEdge
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, groups, match_name,
                       run_adjust_on_match, run_after)

LOG = logging.getLogger(__name__)



@match_name("remove_not_used")
@description("Remove 'not used' outputs that are unnecessary")
@run_after('*')
@groups('symmetric', 'scaled')
@run_adjust_on_match
class RemoveNotUsed(Matcher):

    def _match(self, G: GraphView, **kwargs) -> bool:
        has_modified_graph = False
        found_nodes = True
        while found_nodes:
            found_nodes = False
            for out_node in G.nodes(node_classes=OutputNode):
                if not out_node.not_used:
                    continue
                out_in_edge = G.in_edges(out_node, expect_single=True)[0]
                if isinstance(out_in_edge.from_node, CopyNode):
                    has_modified_graph = True
                    found_nodes = True
                    if len(G.indexed_out_edges(out_in_edge.from_node)[out_in_edge.from_idx]) > 1:
                        G.remove(out_node)
                        LOG.info(f'removing {out_node.name} that does nothing')
                    else:
                        LOG.info(f'removing {out_in_edge.from_node.name} that does nothing')
                        G.remove_and_reconnect(out_in_edge.from_node, edge_class=NNEdge)
                elif len(G.indexed_out_edges(out_in_edge.from_node)[out_in_edge.from_idx]) > 1:
                    has_modified_graph = True
                    found_nodes = True
                    G.remove(out_node)
                    LOG.info(f'removing {out_node.name} that does nothing')

        return has_modified_graph
