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
def force_tuple(a):
    if a is None:
        return None
    if isinstance(a, int):
        return (a, )
    return tuple(a)

class ResizerNodeBase(NNNodeBase, SingleInputAndOutputMixin, ComparableNodeMixin):
    def __init__(self, name, new_shape=None, spatial_axes=None, **kwargs):
        super(ResizerNodeBase, self).__init__(name, **kwargs)
        self._new_shape = force_tuple(new_shape)  # always (new_H, new_W) order
        self._spatial_axes = force_tuple(spatial_axes)

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "new_shape", "spatial_axes"
        ] if getattr(self, k)})
        return super_attrs

    @property
    def new_shape(self):
        return self._new_shape

    @property
    def spatial_axes(self):
        return self._spatial_axes

    @spatial_axes.setter
    def spatial_axes(self, val):
        self._spatial_axes = val

    def get_output_size(self, in_dims, **kwargs):
        out_dim = in_dims[0].clone()
        for i, w in enumerate(self.new_shape):
            out_dim[self.spatial_axes[i]] = w
        return [out_dim]

    def get_parameter_size(self):
        return 0

    @property
    def can_equalize(self):
        return False

    def graph_label(self):
        return super().graph_label() + \
            [f"Spatial Axis: {self._spatial_axes}"]

    def transpose_spatial_axes_first(self, in_shape):
        return tuple(
            list(self.spatial_axes) +
            [idx for idx in range(len(in_shape)) if idx not in self.spatial_axes])

class SpatialResizerNodeBase(ResizerNodeBase, SensitiveToOrderMixin):

    SUPPORTED_OP_TYPES = ['BILINEAR', 'NEAREST']

    def __init__(self, name, coordinate_transformation_mode="align_corners", scales=None, **kwargs):
        super(SpatialResizerNodeBase, self).__init__(name, **kwargs)
        self._coordinate_transformation_mode = coordinate_transformation_mode
        self._scales = scales

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "coordinate_transformation_mode"
        ] if getattr(self, k)})
        return super_attrs

    @property
    def scales(self):
        return self._scales

    @scales.setter
    def scales(self, val):
        self._scales = val

    @property
    def coordinate_transformation_mode(self):
        return self._coordinate_transformation_mode

    def is_same_operation_as(self, G, other, allow_reshape_insertion=False):
        if not isinstance(other, self.__class__):
            return False
        return (self.new_shape == other.new_shape and
                self.coordinate_transformation_mode == other.coordinate_transformation_mode)

    def graph_label(self):
        return super().graph_label() + \
            ([f"Transform Mode: {self.coordinate_transformation_mode}"] if self.coordinate_transformation_mode else []) + \
                ([f"Scales: {self.scales}"] if self.scales is not None else [])

    def __str__(self):
        return "Resizer {} {}".format(
            self.op_name,
            self.at_options
        )


@cls_op_name('nearest_neighbor')
class NearestNeighborResizerNode(SpatialResizerNodeBase):

    def __init__(self, name, nearest_mode="round_prefer_floor", **kwargs):
        self._nearest_mode = nearest_mode
        super().__init__(name, **kwargs)

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "nearest_mode"
        ] if getattr(self, k)})
        return super_attrs

    @property
    def nearest_mode(self):
        return self._nearest_mode

    def is_same_operation_as(self, G, other, allow_reshape_insertion=False):
        return super().is_same_operation_as(G, other, allow_reshape_insertion=allow_reshape_insertion) and self.nearest_mode == other.nearest_mode

    def compute_load(self):
        # 2 rounding (2op) + 1 ass
        return self.new_shape[0] * self.new_shape[1] * 3


@cls_op_name('bilinear')
class BilinearResizerNode(SpatialResizerNodeBase):

    def compute_load(self):
        return self.new_shape[0] * self.new_shape[1] * 19

@cls_op_name('dilate')
class DilateResizeNode(ResizerNodeBase):

    def __init__(self, *args,
                 axes=None,
                 strides=None,
                 **kwargs):
        super().__init__(*args, spatial_axes=axes)
        self.strides = force_tuple(strides)

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "strides"
        ] if getattr(self, k)})
        return super_attrs

    def is_same_operation_as(self, G, other: "DilateResizeNode", allow_reshape_insertion=False):
        if not isinstance(other, self.__class__):
            return False
        return (self.strides == other.strides and self.spatial_axes == other.spatial_axes)

    def graph_label(self):
        return super().graph_label() + [f'Strides {self.strides}']

    def get_output_size(self, in_dims, **kwargs):
        out_shape = list(in_dims[0].shape)
        for axis, stride in zip(self.spatial_axes, self.strides):
            out_shape[axis] = out_shape[axis] * stride - stride + 1
        self._new_shape = out_shape
        return [Dim.unnamed(out_shape)]

    def __str__(self):
        return "Resizer {} {}".format(
            self.op_name,
            self.at_options
        )
