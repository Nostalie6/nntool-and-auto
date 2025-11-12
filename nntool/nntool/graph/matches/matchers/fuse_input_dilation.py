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
from typing import Sequence

import numpy as np

from nntool.graph.dim import DilationDim
from nntool.graph.types import (Conv2DNode, DilateResizeNode, NNEdge,
                                ReshapeNode)
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, match_name,
                       run_adjust_on_match, run_before)

LOG = logging.getLogger(__name__)

@match_name("fuse_input_dilation")
@run_adjust_on_match
@run_before('fuse_gap_convs')
@description("""Fuse zero padded input dilation into convolution (experimental)""")
class FuseInputDilation(Matcher):

    @staticmethod
    def preserves_dilated_axis(in_shape: Sequence, out_shape: Sequence, dilated_axis: int):
        """Check if dilated axis is preserved and return its new position

        Args:
            in_shape (Sequence): Shape before reshape
            out_shape (Sequence): Shape after reshape
            dilated_axis (int): Axis that is dilated

        Returns:
            int: New dilated axis position
        """
        # size must be preserved
        assert np.all(np.prod(in_shape) == np.prod(out_shape))
        # size up to dilated axis and dilated axis dim must be preserved
        size_before = np.prod(in_shape[:dilated_axis])
        axis, dim = 0, 1
        while (dim < size_before or out_shape[axis] != in_shape[dilated_axis]) and axis < len(out_shape):
            dim *= out_shape[axis]
            axis += 1
        if axis >= len(out_shape) or dim != size_before or out_shape[axis] != in_shape[dilated_axis]:
            return None
        return axis

    def _match(self, G: GraphView, **kwargs):
        modified_graph = False
        for dilate_node in G.nodes(node_classes=DilateResizeNode):
            if not len(dilate_node.spatial_axes) == 1:
                continue
            # dilate one axis
            dilated_axis = dilate_node.spatial_axes[0]
            found_conv = False
            edges = []
            cur_node = dilate_node
            while True:
                out_edges = G.out_edges(cur_node)
                if len(out_edges) > 1:
                    break
                # store the current dilated axis. it could change.
                edges.append((dilated_axis, out_edges[0]))
                cur_node = edges[-1][1].to_node
                if isinstance(cur_node, Conv2DNode):
                    found_conv = True
                    break
                # must be reshape
                if not isinstance(cur_node, ReshapeNode):
                    break
                # must preserve dilated axis
                dilated_axis = self.preserves_dilated_axis(
                        cur_node.old_shape.shape, cur_node.shape.shape, dilated_axis)
                if dilated_axis is None:
                    break
            if not found_conv:
                continue
            conv_in_dim = cur_node.in_dims[0]
            if not (conv_in_dim.is_ordered or conv_in_dim.is_named):
                continue
            if conv_in_dim.order[dilated_axis].lower() != 'w':
                continue
            # Fuse input dilation
            cur_node.input_dilation = True
            cur_node.dilation = DilationDim(1, dilate_node.strides[0])
            # Change to hwc
            cur_node.ker_in_order = [['h', 'w', 'c'], ['out_c', 'h', 'w', 'in_c'], ['out_c']]
            cur_node.ker_out_order = [['h', 'w', 'c']]
            # Set the undilated dim in any reshapes in between
            undilated_dim = dilate_node.in_dims[0].shape[dilate_node.spatial_axes[0]]
            for idx, (dilated_axis, edge) in enumerate(edges):
                to_node = edge.to_node
                if isinstance(to_node, ReshapeNode):
                    in_shape = to_node.old_shape.shape
                    out_shape = to_node.shape.shape
                    to_node.old_shape = in_shape[:dilated_axis] + [undilated_dim] + in_shape[dilated_axis + 1:]
                    out_dilated_axis = edges[idx+1][0]
                    to_node.shape = out_shape[:out_dilated_axis] + [undilated_dim] + out_shape[out_dilated_axis + 1:]
            modified_graph = True
            G.remove_and_reconnect(dilate_node, edge_class=NNEdge)

        return modified_graph
