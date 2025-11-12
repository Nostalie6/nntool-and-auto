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

from nntool.graph.types import (BilinearResizerNode, DilateResizeNode,
                                NearestNeighborResizerNode, ResizerNodeBase)

from ..adjust_base import AdjusterBase, handles

LOG = logging.getLogger(__name__)

@handles(BilinearResizerNode, NearestNeighborResizerNode, DilateResizeNode)
class ResizerAdjuster(AdjusterBase):
    def needs_adjust(self, G, node):
        # Can only handle spatial axes first or last
        n_dims = len(node.in_dims[0].shape)
        axes = tuple(node.spatial_axes)
        n_spatial = len(axes)
        if n_spatial > 2 or n_spatial < 0:
            LOG.warning(f"incorrect number of spatial dimensions {n_spatial} in node {node.name}")
        return axes != tuple(range(n_spatial)) and axes != tuple(range(n_dims-n_spatial, n_dims))

    def adjust(self, G, node: ResizerNodeBase):
        modified = False
        if self.needs_adjust(G, node):
            trans = node.transpose_spatial_axes_first(node.in_dims[0].shape)
            self.apply_input_trans(G, node, trans)
            self.apply_output_trans(G, node, self.invert(trans), index=0)
            node.spatial_axes = tuple(range(len(node.spatial_axes)))
            modified = True

        return modified
