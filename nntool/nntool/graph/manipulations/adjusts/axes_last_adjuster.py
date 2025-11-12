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

from nntool.graph.manipulations.eliminate_transposes.transpose_helpers import apply_transpose
from nntool.graph.types import LayerNormNode

from ..adjust_base import AdjusterBase, handles

LOG = logging.getLogger(__name__)


@handles(LayerNormNode)
class AxesLastAdjuster(AdjusterBase):
    def needs_adjust(self, G, node):
        in_shape = node.in_dims[0].shape
        transpose = tuple(idx for idx in range(len(in_shape)) if idx not in node.axes) + tuple(node.axes)
        return transpose != tuple(range(len(in_shape)))

    def adjust(self, G, node):
        if not self.needs_adjust(G, node):
            return False
        in_shape = node.in_dims[0].shape
        transpose = tuple(idx for idx in range(len(in_shape)) if idx not in node.axes) + tuple(node.axes)
        self.apply_input_trans(G, node, transpose)
        node.axes = tuple(transpose.index(dim) for dim in node.axes)
        return True
