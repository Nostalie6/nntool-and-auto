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

from nntool.graph.manipulations.eliminate_transposes.transpose_helpers import (
    apply_transpose, reverse_transpose)
from nntool.graph.types import Conv2DNode, NNEdge, ReshapeNode, TransposeNode
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, groups, match_name,
                       needs_valid_dimension, run_adjust_on_match, run_before)

LOG = logging.getLogger(__name__)


@match_name('batched_1dconv_to_2dconv')
@description('Move batch dimension of 1D convs to spatial dimension')
@groups('*')
@run_before('fuse_gap_convs')
@needs_valid_dimension
@run_adjust_on_match
class Batched1dconvTo2dconv(Matcher):

    def _match(self, G: GraphView, **kwargs):

        has_modified_graph = False
        for node in G.nodes(node_classes=Conv2DNode):
            if not node.batch or node.batch == 1:
                continue
            in_dim = node.in_dims[0]
            w_one = in_dim.w == 1
            h_one = in_dim.h == 1
            if not (w_one or h_one):
                continue
            if w_one:
                if node.filter_dim.w != 1 or node.padding.w != 0:
                    continue
            else:
                if node.filter_dim.h != 1 or node.padding.h != 0:
                    continue
            swap_idx = in_dim.get_order_idx('w' if w_one else 'h')
            trans_in = [swap_idx] + [0 if idx ==
                                     swap_idx else idx for idx in range(1, 4)]
            trans_out = reverse_transpose(trans_in)
            node.in_dims_hint[0] = node.in_dims_hint[0][1:]
            node.out_dims_hint[0] = node.out_dims_hint[0][1:]
            node.ker_in_order[0] = node.ker_in_order[0][1:]
            node.ker_out_order[0] = node.ker_out_order[0][1:]
            node.batch = None
            trans_in_shape = apply_transpose(in_dim.shape, trans_in)
            trans_out_shape = apply_transpose(node.out_dims[0].shape, trans_in)
            G.insert_node_before(
                from_node=TransposeNode(G.unique_name(
                    f'{node.name}_tin'), transpose=trans_in),
                to_node=node,
                edge_class=NNEdge)
            G.insert_node_before(
                from_node=ReshapeNode(G.unique_name(
                    f'{node.name}_rin'), shape=trans_in_shape[1:]),
                to_node=node,
                edge_class=NNEdge)
            G.insert_node_after(
                from_node=node,
                to_node=TransposeNode(G.unique_name(
                    f'{node.name}_tout'), transpose=trans_out),
                edge_class=NNEdge)
            G.insert_node_after(
                from_node=node,
                to_node=ReshapeNode(G.unique_name(
                    f'{node.name}_rout'), shape=trans_out_shape),
                edge_class=NNEdge)
            has_modified_graph = True

        return has_modified_graph
