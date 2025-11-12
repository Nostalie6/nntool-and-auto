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

from nntool.graph.dim import Dim

from .base import ComparableNodeMixin, SensitiveToOrderMixin, SingleInputAndOutputMixin, NNNodeBase, cls_op_name

LOG = logging.getLogger(__name__)

#pylint: disable=abstract-method

class ISPNodeBase(NNNodeBase, SingleInputAndOutputMixin, SensitiveToOrderMixin, ComparableNodeMixin):

    def __init__(self, name, inout_order=["h", "w", "c"], **kargs):
        assert len(inout_order) == 3 and "h" in inout_order and "w" in inout_order and "c" in inout_order
        self._ker_order = inout_order
        super(ISPNodeBase, self).__init__(name, **kargs)

    @property
    def ker_order(self):
        return self._ker_order

    @ker_order.setter
    def ker_order(self, val):
        self._ker_order = val

    def graph_label(self):
        label = super().graph_label() +[
            f'ker order: {"".join(self.ker_order)}',
        ]
        return label
class DemosaicNodeBase(ISPNodeBase):

    SUPPORTED_ORDERS = [
        "RGGB", "BGGR", "GBRG", "GRBG"
    ]

    def __init__(self, name, pixel_order="RGGB", inout_order=["h", "w", "c"], **kargs):
        if not pixel_order in self.SUPPORTED_ORDERS:
            raise NotImplementedError(f"{pixel_order} not supported")
        self._pixel_order = pixel_order
        super(DemosaicNodeBase, self).__init__(name, inout_order=inout_order, **kargs)

    @property
    def pixel_order(self):
        return self._pixel_order

    @pixel_order.setter
    def pixel_order(self, val):
        self._pixel_order = val

    def graph_label(self):
        label = super().graph_label() + [f'pixel order: {self._pixel_order}']
        return label

    def get_parameter_size(self):
        return 0

@cls_op_name('demosaic_and_downsample')
class DemosaicAndDownsampleNode(DemosaicNodeBase):

    def get_output_size(self, in_dims, **kwargs):
        out_dim = in_dims[0].clone()
        out_dim.h = out_dim.h // 2
        out_dim.w = out_dim.w // 2
        out_dim.c = 3
        return [out_dim]

@cls_op_name('demosaic_and_downsample')
class DemosaicNode(DemosaicNodeBase):

    def get_output_size(self, in_dims, **kwargs):
        out_dim = in_dims[0].clone()
        return [out_dim]

@cls_op_name("white_balance")
class WhiteBalanceNode(ISPNodeBase):

    def __init__(self, name, percentile, inout_order=["h", "w", "c"], **kargs):
        self._percentile = percentile
        super(WhiteBalanceNode, self).__init__(name, inout_order=inout_order, **kargs)

    @property
    def percentile(self):
        return self._percentile

    @percentile.setter
    def percentile(self, val):
        self._percentile = val

    def get_output_size(self, in_dims, **kwargs):
        out_dim = in_dims[0].clone()
        return [out_dim]

    def graph_label(self):
        label = super().graph_label() + [f'percentile: {self._percentile}']
        return label

