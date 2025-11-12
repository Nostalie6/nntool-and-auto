# Copyright (C) 2023  GreenWaves Technologies, SAS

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

from nntool.graph.types import ConstantInputNode, MatrixAddNode
from nntool.graph.types.base import NNEdge
from nntool.graph.types.tensor_shape import ReshapeNode
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, groups, match_name,
                       needs_valid_dimension, run_before)

LOG = logging.getLogger(__name__)

def true_broadcast(*shapes):
    max_len = max(len(shape) for shape in shapes)
    shapes = [tuple((1,) * (max_len-len(shape))) + tuple(shape) for shape in shapes]
    return not all(shapes[0] == shape for shape in shapes[1:])

@match_name("remove_pointless_math")
@description("Remove add 0 and other pointless math operations")
@run_before('expression_matcher')
@groups('symmetric', 'scaled')
@needs_valid_dimension
class RemovePointlessMath(Matcher):

    def _match(self, G: GraphView, **kwargs) -> bool:
        has_modified_graph = False
        for node in G.nodes(node_classes=MatrixAddNode):
            in_edges = G.indexed_in_edges(node.name)
            if isinstance(in_edges[0].from_node, ConstantInputNode) and np.all(in_edges[0].from_node.value == 0):
                keep_idx = 1
            elif isinstance(in_edges[1].from_node, ConstantInputNode) and np.all(in_edges[1].from_node.value == 0):
                keep_idx = 0
            else:
                continue
            shape_change = node.in_dims[keep_idx].shape != node.out_dims[0].shape
            if shape_change and true_broadcast(node.in_dims[keep_idx].shape, node.out_dims[0].shape):
                continue
            LOG.info(f'removing {node.name} that does nothing (adding zero)')
            has_modified_graph = True
            in_edge = in_edges[keep_idx]
            out_edges = G.indexed_out_edges(node.name)
            assert len(out_edges) == 1
            out_edges = out_edges[0]
            G.remove(node)
            G.remove(in_edges[0 if keep_idx else 1].from_node)
            if shape_change:
                reshape = ReshapeNode(
                    G.unique_name(f'{node.name}_reshape'),
                    old_shape=node.in_dims[keep_idx].shape,
                    shape=node.out_dims[0].shape)
                G.add_edge(NNEdge.from_pairs(in_edge.from_pair, (reshape, 0)))
                for out_edge in out_edges:
                    G.add_edge(NNEdge.from_pairs((reshape, 0), out_edge.to_pair))
            else:
                for out_edge in out_edges:
                    G.add_edge(out_edge.clone(from_node=in_edge.from_node, from_idx=in_edge.from_idx))

        return has_modified_graph
