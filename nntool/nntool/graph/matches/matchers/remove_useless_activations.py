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

from nntool.graph.types import NNEdge, ReluNode, LeakyNode
from nntool.utils.graph import GraphView

from ..matcher import Matcher, description, groups, match_name, run_before, run_adjust_on_match

LOG = logging.getLogger(__name__)



@match_name("remove_useless_activations")
@description("Remove silly activation patterns")
@run_before('*')
@groups('symmetric', 'scaled')
@run_adjust_on_match
class RemoveUselessActivations(Matcher):

    def _match(self, G: GraphView, **kwargs) -> bool:
        has_modified_graph = False
        nodes_to_look_at = G.nodes(node_classes=LeakyNode)
        while nodes_to_look_at:
            node = nodes_to_look_at.pop(0)
            in_edge = G.in_edges(node)[0]
            if isinstance(in_edge.from_node, ReluNode):
                LOG.info(f'removing LEAKY {node.name} preceeded by a RELU that does nothing')
                G.remove_and_reconnect(node, edge_class=NNEdge)
                has_modified_graph = True
                continue
            out_edges = G.out_edges(node)
            if len(out_edges) != 1 or not isinstance(out_edges[0].to_node, ReluNode):
                continue
            LOG.info(f'removing LEAKY {node.name} followed by a RELU that does nothing')
            G.remove_and_reconnect(node, edge_class=NNEdge)
            has_modified_graph = True

        return has_modified_graph
