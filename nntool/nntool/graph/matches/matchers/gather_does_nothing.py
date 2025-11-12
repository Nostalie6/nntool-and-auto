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

from nntool.graph.types import GatherNode, NNEdge
from nntool.graph.types.tensor_shape import ReshapeNode
from nntool.utils.graph import GraphView

from ..matcher import Matcher, match_name, description, groups, run_before

LOG = logging.getLogger(__name__)

@match_name("gather_does_nothing")
@description("eliminate gathers that don't change anthing. Perhaps replacing with a reshape")
@groups('*')
@run_before('gather_to_split')
class GatherDoesNothingMatch(Matcher):

    def _match(self, G: GraphView, **kwargs) -> bool:
        has_modified_graph = False
        for node in G.nodes(node_classes=GatherNode):
            indices = node.indices.flatten()
            axis_dim = node.in_dims[0].shape[node.axis]
            if len(indices) != axis_dim:
                continue
            if not all(idx==seq for idx, seq in enumerate(indices)):
                continue
            gather_shape = node.indices.shape
            if len(gather_shape) > 1:
                in_shape = node.in_dims[0].shape
                reshape = ReshapeNode(
                    G.unique_name(f'{node.name}_reshape'),
                    old_shape=in_shape,
                    shape=tuple(in_shape[0:node.axis]) + tuple(gather_shape) + tuple(in_shape[node.axis+1:]))
                G.replace_node(node, reshape)
                LOG.info(f"replacing gather {node.name} with reshape {reshape.name}")
            else:
                G.remove_and_reconnect(node, edge_class=NNEdge)
                LOG.info(f"removing gather {node.name} that does nothing")
            has_modified_graph = True

        return has_modified_graph
