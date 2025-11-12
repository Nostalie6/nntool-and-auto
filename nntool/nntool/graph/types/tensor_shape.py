# Copyright (C) 2020, 2023  GreenWaves Technologies, SAS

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

import math
from functools import reduce

import numpy as np

from nntool.graph.dim import Dim
from nntool.graph.manipulations.eliminate_transposes.transpose_helpers import (
    leading_real, transpose_does_nothing)
from nntool.graph.types import (InsensitiveToQuantizationMixin, NNNodeBase,
                                SensitiveToOrderMixin,
                                SingleInputAndOutputMixin)
from nntool.graph.types.base import (ComparableNodeMixin, cls_op_name,
                                     nargs, not_generated)
from nntool.reports.reporter_constants import MAX_PORTS
from nntool.utils.batch_to_space import (batch_to_space_shape_nd,
                                         space_to_batch_shape_nd)
from nntool.utils.real_transpose import real_transpose
from nntool.utils.tensor_stacks import TensorStack


@cls_op_name('transpose')
class TransposeNode(NNNodeBase, SingleInputAndOutputMixin, InsensitiveToQuantizationMixin, ComparableNodeMixin):

    def __init__(self, *args, transpose=None, **kwargs):
        super(TransposeNode, self).__init__(*args, **kwargs)
        try:
            self._transpose = tuple(transpose)
        except TypeError as ex:
            raise ValueError(f'{transpose} is not a valid transpose') from ex

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs['transpose'] = self.transpose
        return super_attrs

    @property
    def transpose(self):
        return self._transpose

    @transpose.setter
    def transpose(self, val):
        self._transpose = val

    @property
    def graph_anon_label(self):
        return ['Transpose', f'{self.transpose}']

    def graph_label(self):
        return super().graph_label() + [f'{self.transpose}']

    def get_parameter_size(self):
        return 0

    def permute(self, val):
        return [val[i] for i in self.transpose]

    @property
    def no_model_code(self):
        if not self.transpose:
            return True
        if not self.in_dims or not self.in_dims[0]:
            return False
        return transpose_does_nothing(self.transpose, self.in_dims[0].shape)

    def does_nothing(self, G) -> bool:
        return self._transpose is None

    def is_same_operation_as(self, G, other, allow_reshape_insertion=False):
        if not isinstance(other, TransposeNode):
            return False
        if self.transpose is None:
            return other.transpose is None
        if other.transpose is None:
            return self.transpose is None
        return tuple(self.transpose) == tuple(other.transpose)

    @property
    def can_equalize(self):
        return False

    def real_shape(self):
        return real_transpose(self.in_dims[0].shape, self.transpose)

    @property
    def transpose_dimension(self):
        if self._transpose is None:
            return 1
        return len(self.transpose)

    def get_output_size(self, in_dims, **kwargs):
        out_dim = in_dims[0].clone()
        if self.transpose:
            out_dim = out_dim.transpose(self.transpose)
        return [out_dim]

    def __str__(self):
        return "T {} {}".format(
            self.transpose and ','.join(
                [str(i) for i in self.transpose]) or "None",
            self.at_options
        )


@cls_op_name('expand')
class ExpandNode(NNNodeBase, SensitiveToOrderMixin, InsensitiveToQuantizationMixin):
    def __init__(self, *args, shape=None, **kwargs):
        super(ExpandNode, self).__init__(*args, **kwargs)
        self.shape = shape

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "shape",
        ] if getattr(self, k)})
        return super_attrs

    def get_parameter_size(self):
        return 0

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        in_shape = list(in_dims[0].shape)
        exp_shape = list(self.shape)
        if len(in_shape) > len(exp_shape):
            exp_shape = in_shape[:(
                len(in_shape) - len(exp_shape)):] + exp_shape
        elif len(exp_shape) > len(in_shape):
            in_shape = exp_shape[:(len(exp_shape) - len(in_shape)):] + in_shape
        out_shape = []
        for exp_dim, in_dim in zip(exp_shape, in_shape):
            if in_dim == 1:
                out_shape.append(exp_dim)
            elif exp_dim == 1:
                out_shape.append(in_dim)
            elif in_dim != exp_dim:
                raise ValueError(
                    f'{self.name} invalid expand {in_dims[0]} {self.shape}')
            else:
                out_shape.append(in_dim)
        return [Dim.unnamed(out_shape)]

    def __str__(self):
        return f"{self.shape}"


@cls_op_name('reverse')
class ReverseNode(NNNodeBase, InsensitiveToQuantizationMixin):

    def __init__(self, *args, axis=0, **kwargs):
        super(ReverseNode, self).__init__(*args, **kwargs)
        self.axis = axis

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "axis",
        ] if getattr(self, k)})
        return super_attrs

    def get_parameter_size(self):
        return 0

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        return [in_dims[0].clone()]

    def __str__(self):
        return "A {}".format(self.axis)


@cls_op_name('reshape')
@not_generated
class ReshapeNode(NNNodeBase, SingleInputAndOutputMixin, InsensitiveToQuantizationMixin, ComparableNodeMixin):

    def __init__(self, *args, old_shape=None, shape=None, **kwargs):
        super(ReshapeNode, self).__init__(
            *args, **kwargs)
        if not isinstance(shape, Dim):
            shape = Dim.unnamed(shape)
        if old_shape is not None and not isinstance(old_shape, Dim):
            old_shape = Dim.unnamed(old_shape)
        assert shape.is_ordered and (old_shape is None or old_shape.is_ordered)
        self._shape = shape
        self._old_shape = old_shape

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "old_shape", "shape"
        ] if getattr(self, k)})
        return super_attrs

    def graph_label(self):
        return super().graph_label() + [f'{self.old_shape} to {self.shape}']

    @property
    def graph_anon_label(self):
        return ['Reshape', f'{self.old_shape} to {self.shape}']

    def does_nothing(self, G):
        return tuple(self.shape.shape) == tuple(self.old_shape.shape)

    @property
    def no_model_code(self) -> bool:
        return True

    def get_parameter_size(self):
        return 0

    @property
    def is_exp_red_pattern(self):
        return (tuple(dim for dim in self._shape if dim != 1) ==
                tuple(dim for dim in self._old_shape if dim != 1))

    def exp_red_pattern(self):
        """ If the reshape is an expand or reduce dim i.e. adds or removes 1 size axes then
        return a pattern with True indicating an added axis, False a removed axis and None
        an unchanged axis"""
        if not self.is_exp_red_pattern:
            return None
        res = []
        s1 = self._old_shape.shape.copy()
        s2 = self._shape.shape.copy()
        while s1 and s2:
            if not s1:
                top = s2.pop(0)
                assert top == 1
                res.append(True)
            elif not s2:
                top = s1.pop(0)
                assert top == 1
                res.append(False)
            else:
                if s1[0] == s2[0]:
                    s1.pop(0)
                    s2.pop(0)
                    res.append(None)
                elif s1[0] == 1:
                    s1.pop(0)
                    res.append(False)
                elif s2[0] == 1:
                    s2.pop(0)
                    res.append(True)
                else:
                    raise ValueError('shape issue in exp_red_pattern')
        return res

    def is_same_operation_as(self, G, other, allow_reshape_insertion=False):
        if not isinstance(other, ReshapeNode):
            return False
        if tuple(self.old_shape.shape) != tuple(other.old_shape.shape):
            return False
        if tuple(self.shape.shape) != tuple(other.shape.shape):
            return False
        return True

    def get_output_size(self, in_dims, **kwargs):
        assert len(in_dims) == 1
        in_dim = in_dims[0]
        if in_dim.size() != self.shape.size():
            raise NotImplementedError("bad reshape %s: in dim %s does not match reshape %s" %
                                      (self.name, in_dim, self.shape))
        self.old_shape = in_dim
        out = self.shape.clone()
        return [out]

    @property
    def shape(self):
        return self._shape

    @shape.setter
    def shape(self, shape):
        if not isinstance(shape, Dim):
            shape = Dim.unnamed(shape)
        assert shape.is_ordered
        self._shape = shape

    @property
    def old_shape(self):
        return self._old_shape

    @old_shape.setter
    def old_shape(self, shape):
        if not isinstance(shape, Dim):
            shape = Dim.unnamed(shape)
        assert shape.is_ordered
        self._old_shape = shape

    @property
    def can_equalize(self):
        return False

    def __str__(self):
        return f"{self.old_shape}->{self.shape}"


@cls_op_name('scatternd')
class ScatterNdNode(NNNodeBase, SensitiveToOrderMixin, InsensitiveToQuantizationMixin):
    def __init__(self, *args, indices=None, updates=None, reduction=None, **kwargs):
        super(ScatterNdNode, self).__init__(*args, **kwargs)
        self.indices = indices
        self.updates = updates
        self.reduction = reduction

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "indices", "updates", "reduction"
        ] if getattr(self, k)})
        return super_attrs

    def get_parameter_size(self):
        return 0

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        return [Dim.unnamed(in_dims[0].shape)]

    def __str__(self):
        return ""

@cls_op_name('repeat')
class RepeatNode(NNNodeBase, SensitiveToOrderMixin, InsensitiveToQuantizationMixin):
    def __init__(self, *args, n_repeats=None, repeat_axis=None, **kwargs):
        super(RepeatNode, self).__init__(*args, **kwargs)
        self.n_repeats = n_repeats
        self.repeat_axis = repeat_axis

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "n_repeats", "repeat_axis"
        ] if getattr(self, k)})
        return super_attrs

    def get_parameter_size(self):
        return 0

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        new_shape = [s * self.n_repeats if i == self.repeat_axis else s for i, s in enumerate(in_dims[0].shape)]
        return [Dim.unnamed(new_shape)]

    def __str__(self):
        return f"A:{self.repeat_axis} N:{self.n_repeats}"

class StackedEdgeMixin():
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stack = None

    @property
    def stack(self) -> TensorStack:
        return self._stack

    @stack.setter
    def stack(self, val: TensorStack):
        self._stack = val

    @property
    def creates_stack(self):
        return self._stack is None or self._stack.primary_node == self


@cls_op_name('concat')
@nargs({'*'})
class ConcatNode(NNNodeBase, StackedEdgeMixin, InsensitiveToQuantizationMixin):
    """Concatenates multiple tensors into a single output along the specified axis

    Parameters
    ==========
        - name: (str)
            name of the node
        - axis: (int)
            axis on which concatenating the output

    Example
    =======

        Remove output nodes and replace them with a single concatenated output
    
        >>> concat_out = ConcatNode("ConcatOut", axis=0)
        >>> for i, node in enumerate(before_output_nodes):
        >>>     G.remove(f"output_{i+2}")
        >>>     # in this case the output was connected to the edge=1 of the before_node
        >>>     G.add_edge(NNEdge(from_node=G[node], from_idx=1, to_node=concat_out, to_idx=i))
        >>> out = G.add_output()
        >>> G.add_edge(NNEdge(concat_out, out))

    """

    def __init__(self, *args, axis=None, **kwargs):
        super(ConcatNode, self).__init__(*args, **kwargs)
        if axis is None:
            raise ValueError("axis must be set")
        self._axis = axis

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs['axis'] = self.axis
        return super_attrs

    def graph_label(self):
        label = [self.name, f'Axis {self.axis}']
        if self.stack and len(self.stack.nodes) > 1:
            label.append(f'Stack {self.stack.id}')
        return label

    @property
    def graph_anon_label(self):
        return ['Concat', f'Axis {self.axis}']

    @property
    def axis(self):
        return self._axis

    @axis.setter
    def axis(self, val):
        self._axis = val

    def does_nothing(self, G) -> bool:
        return self.in_dims and len(self.in_dims) == 1

    @property
    def no_model_code(self) -> bool:
        if not self.out_dims or not self.out_dims[0]:
            return False
        return self._axis in leading_real(self.out_dims[0].shape)

    @property
    def exclude_from_generation(self) -> bool:
        return self.does_nothing(None)

    def get_parameter_size(self):
        return 0

    @property
    def can_equalize(self):
        return False

    @property
    def offsets(self):
        return reduce(
            lambda state, in_dim: (
                state[0] + [state[1]], state[1] + in_dim.shape[self.axis]),
            self.in_dims,
            ([], 0)
        )[0]

    def get_output_size(self, in_dims, **kwargs):
        out_dim = Dim.combine([in_dim for in_dim in in_dims], self.axis)
        return [out_dim]

    def __str__(self):
        return f"A {self.axis} {self.at_options}"


@cls_op_name('split')
@not_generated
class SplitNode(NNNodeBase, StackedEdgeMixin, InsensitiveToQuantizationMixin):
    """Splits the given input into subparts. There can be overlaps between consecutive splits.

    Parameters
    ==========
        - name: (str)
            name of the node
        - act_slices: (tuple)
            a list of slices (one for each split output), each representing the slice
            of that output for each axis. For example, if you want to split the input of shape
            4x128 into 2 consecutive slice of shape 2x128, act_slices=([(0,2,1), (0,128,1)], [(2,4,1), (0,128,1)]).
            The slice list syntax is equivalent to the python slice (slice(start, stop, step)) in the form of list.
        - output_shapes: (list)
            list of lists, each representing the output shape (NOTE: len(out_shapes) must be equal to len(act_slices))
        - axis: (int)
            axis on which it splits

    Example
    =======

        If you want to split an input of shape 256 into 4 consecutive slices of 64 elements:

        >>> split_states_in = SplitNode(
        >>>     "SplitStatesIn",
        >>>     # 4 outputs
        >>>     act_slices=(
        >>>         [(0,   64,  1)], # one axis
        >>>         [(64,  128, 1)],
        >>>         [(128, 192, 1)],
        >>>         [(192, 256, 1)],        
        >>>     ),
        >>>     out_shapes=[[64], [64], [64], [64]],
        >>>     axis=0
        >>> )

        Then remove the old inputs and replace them with a single one attached to the split node you created:

        >>> for i, node in enumerate(rnn_nodes_names):
        >>>     in_node = G[f"h_state_{node}"]
        >>>     old_edge = G.out_edges(in_node)[0]
        >>>     G.remove(in_node)
        >>>     G.add_edge(NNEdge(from_node=split_states_in, to_node=G[node], from_idx=i, to_idx=old_edge.to_idx))
        >>> new_input = G.add_input([256])
        >>> G.add_edge(NNEdge(new_input, split_states_in))

    """

    def __init__(self, name,
                 act_slices=None,
                 out_shapes=None,
                 axis=None,
                 **kwargs):

        super(SplitNode, self).__init__(name, **kwargs)
        self.act_slices = act_slices
        self.out_shapes = out_shapes
        self.axis = axis

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "act_slices", "out_shapes", "axis"
        ]})
        return super_attrs

    def __call__(self, *args, **kwargs):
        return super().__call__(*args, num_outputs=len(self.act_slices), always_return_array=True, **kwargs)

    def does_nothing(self, G) -> bool:
        return self.out_dims and len(self.out_dims) == 1

    @property
    def exclude_from_generation(self) -> bool:
        return self.does_nothing(None)

    @property
    def in_shape(self):
        sum_split = sum(shape[self.axis] for shape in self.out_shapes)
        return tuple(list(self.out_shapes[0][:self.axis]) + [sum_split] + list(self.out_shapes[0][self.axis+1:]))

    @property
    def no_model_code(self) -> bool:
        return self.axis in leading_real(self.in_shape)

    def graph_label(self):
        label = [self.name, f'Axis {self.axis}']
        if self.stack and len(self.stack.nodes) > 1:
            label.append(f'Stack {self.stack.id}')
        if self.has_overlaps and (len(self.act_slices) > MAX_PORTS):
            label.append("has overlaps")
        label.append(list(repr(sl[self.axis][:2]) for sl in self.act_slices))
        return label

    @property
    def graph_anon_label(self):
        return ['Split', f'Axis {self.axis}']

    @property
    def has_overlaps(self):
        return any(
            x[self.axis][0] < y[self.axis][1] and
            y[self.axis][0] < x[self.axis][1]
            for x, y in zip(self.act_slices, self.act_slices[1:]))

    def numpy_split(self, arr: np.ndarray):
        slice_specs = [tuple([slice(elem[0], elem[1], elem[2])
                              for elem in act_slice])
                       for act_slice in self.act_slices]
        return [arr[spec] for spec in slice_specs]

    @classmethod
    def from_splits(cls, name, in_shape, axis, splits=None, num_splits=None, **kwargs):
        act_slices, out_shapes, axis = cls.get_splits(in_shape, axis, splits=splits, num_splits=num_splits)
        return cls(name=name, act_slices=act_slices, out_shapes=out_shapes, axis=axis, **kwargs)

    @staticmethod
    def get_splits(in_shape, axis, splits=None, num_splits=None):
        assert splits or num_splits, "no split parameters provided"
        assert in_shape[axis] is not None, "split on undefined axis"
        in_idx = 0
        act_slices = []
        out_shapes = []
        if splits:
            if in_shape[axis] is not None and any(split == -1 for split in splits):
                rest_sz = sum(split for split in splits if split > 0)
                splits = (split if split >
                          0 else in_shape[axis] - rest_sz for split in splits)
            for sz in splits:
                act_slices.append([(in_idx, in_idx + sz, 1) if idx == axis else (0, shape, 1)
                                   for idx, shape in enumerate(in_shape)
                                   if shape is not None])
                out_shapes.append([sz if shape is not None and idx == axis else shape
                                   for idx, shape in enumerate(in_shape)])
                in_idx += sz
        elif num_splits:
            assert in_shape[axis] % num_splits == 0, "dimension of split is not divisible by number of splits"
            sz = in_shape[axis] // num_splits
            while in_idx < in_shape[axis]:
                act_slices.append([(in_idx, in_idx + sz, 1) if idx == axis else (0, shape, 1)
                                   for idx, shape in enumerate(in_shape)
                                   if shape is not None])
                out_shapes.append([sz if shape is not None and idx == axis else shape
                                   for idx, shape in enumerate(in_shape)])
                in_idx += sz
        count_nones = sum(1 if dim is None else 0 for dim in in_shape[:axis:])
        axis -= count_nones
        return act_slices, out_shapes, axis

    @property
    def num_splits(self):
        return len(self.act_slices)

    def transpose_params(self, order):
        self.act_slices = [
            [act_slice[idx] for idx in order] for act_slice in self.act_slices
        ]
        self.out_shapes = [
            [shape[idx] for idx in order] for shape in self.out_shapes
        ]

    def get_parameter_size(self):
        return 0

    def get_output_size(self, in_dims, **kwargs):
        assert all(len(shape) == len(self.out_shapes[0]) for shape in self.out_shapes[1:]), f"{self.name}: Something is wrong with the shapes"
        assert all(len(sl) == len(self.out_shapes[0]) for sl in self.act_slices), f"{self.name}: Something is wrong with the shapes"
        out_size = [Dim.unnamed(shape) for shape in self.out_shapes]
        return out_size

    @property
    def can_equalize(self):
        return False

    def __str__(self):
        return f"A {self.axis} {self.at_options}"


@cls_op_name('gather')
class GatherNode(NNNodeBase, InsensitiveToQuantizationMixin):

    def __init__(self, *args,
                 axis=None,
                 indices=None,
                 **kwargs):

        super().__init__(*args, **kwargs)
        self.axis = axis
        self.indices = np.array(indices)

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "indices", "axis"
        ]})
        return super_attrs

    def get_parameter_size(self):
        return 0

    def get_output_size(self, in_dims, **kwargs):
        in_dim = in_dims[0]
        new_shape = in_dim.shape[:self.axis] + \
            list(self.indices.shape) + in_dim.shape[self.axis + 1:]
        return [Dim.unnamed(new_shape)]

    @property
    def rank(self):
        return len(self.in_dims[0].shape) + len(self.indices.shape) - 1

    @property
    def can_equalize(self):
        return False

    def __str__(self):
        return f"A {self.axis} I {self.indices.shape}"

@cls_op_name('gather_elements')
class GatherElementsNode(NNNodeBase, InsensitiveToQuantizationMixin):

    def __init__(self, *args,
                 axis=None,
                 indices=None,
                 **kwargs):

        super().__init__(*args, **kwargs)
        self.axis = axis
        self.indices = np.array(indices)

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "indices", "axis"
        ]})
        return super_attrs

    def get_parameter_size(self):
        return 0

    def get_output_size(self, in_dims, **kwargs):
        in_dim = in_dims[0]
        return [Dim.unnamed(in_dim.shape)]

    @property
    def can_equalize(self):
        return False

    def __str__(self):
        return f"A {self.axis} I {self.indices.shape}"

@cls_op_name('gathernd')
class GatherNDNode(NNNodeBase, SensitiveToOrderMixin, InsensitiveToQuantizationMixin):

    def __init__(self, *args,
                 indices=None,
                 batch_dims=0,
                 **kwargs):

        super(GatherNDNode, self).__init__(*args, **kwargs)
        self.indices = np.array(indices)
        self.batch_dims = batch_dims

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "indices"
        ]})
        return super_attrs

    def get_parameter_size(self):
        return 0

    def get_output_size(self, in_dims, **kwargs):
        y_shape = self.indices.shape
        y_shape_batch = y_shape[:self.batch_dims]
        y_shape_rest = y_shape[self.batch_dims:]
        x_shape_res = tuple(in_dims[0].shape[self.batch_dims:])

        r_1 = y_shape_rest[-1]

        out_shape = y_shape_batch + y_shape_rest[:-1] + x_shape_res[r_1:]
        return [Dim.unnamed(out_shape)]

    @property
    def can_equalize(self):
        return False

    def __str__(self):
        return f"I {self.indices} B {self.batch_dims}"

@cls_op_name('strided_slice')
class StridedSliceNode(NNNodeBase, SingleInputAndOutputMixin, ComparableNodeMixin, InsensitiveToQuantizationMixin):

    def __init__(self, *args,
                 act_slice=None,
                 out_shape=None,
                 **kwargs):
        super(StridedSliceNode, self).__init__(*args, **kwargs)
        self.act_slice = act_slice
        self.out_shape = tuple(out_shape)

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "act_slice", "out_shape"
        ]})
        return super_attrs

    def graph_label(self):
        return super().graph_label() + ["(%s,%s,%s)" % elem for elem in self.act_slice]

    @property
    def graph_anon_label(self):
        return ['Slice'] + ["(%s,%s,%s)" % elem for elem in self.act_slice]

    @property
    def slice_shape(self):
        return tuple(
            int(abs(math.ceil((max(sl[1], -1) - max(sl[0], -1))/sl[2]))) for sl in self.act_slice)

    @property
    def slices_axes(self):
        in_shape = self.in_dims[0].shape
        return tuple(idx for idx, shapes in enumerate(zip(self.slice_shape, in_shape)) if shapes[0] != shapes[1])

    @property
    def changes_shape(self):
        return self.slice_shape != self.out_shape

    @property
    def can_equalize(self):
        return False

    def numpy_slice(self, arr: np.ndarray):
        slice_spec = [slice(elem[0], elem[1], elem[2])
                      for elem in self.act_slice if len(elem) == 3]
        return arr[tuple(slice_spec)].reshape(self.out_shape)

    def only_slices_axis(self, axis):
        """check if there is a slice on only one axis"""
        in_shape = self.in_dims[0].shape
        return all(sl[0] == 0 and sl[1] == in_shape[idx] and sl[2] == 1
                   for idx, sl in enumerate(self.act_slice) if idx != axis)

    def is_unit_slice(self, axis):
        """check if the slice on one axis returns shape of 1"""
        slce = self.act_slice[axis]
        if slce[1] > slce[0]:
            return slce[1] - slce[0] == 1 and slce[2] == 1
        else:
            return slce[0] - slce[1] == 2 and slce[2] == -1

    def is_same_operation_as(self, G, other, allow_reshape_insertion=False):
        if not isinstance(other, StridedSliceNode):
            return False
        if len(self.act_slice) != len(other.act_slice):
            return False
        if tuple(self.out_shape) != tuple(other.out_shape) and not allow_reshape_insertion:
            return False
        return all(tuple(elem) == tuple(oelem) for elem, oelem in zip(self.act_slice, other.act_slice))

    def only_slices(self, axis):
        return all(dim == self.act_slice[idx][1] and self.act_slice[idx][0] == 0 and self.act_slice[idx][2] == 1
                   for idx, dim in enumerate(self.in_dims[0].shape) if axis != idx)

    def does_nothing(self, G) -> bool:
        return self.no_model_code and not self.changes_shape

    @property
    def has_neg_stride(self) -> bool:
        # if the slice is negative but the size is one treat as positive
        return any(sl[2] < 0 and self.slice_shape[axis] > 1 for axis, sl in enumerate(self.act_slice))

    @property
    def no_model_code(self) -> bool:
        if not self.in_dims:
            return False
        return self.slice_shape == tuple(self.in_dims[0].shape) and not self.has_neg_stride

    def get_parameter_size(self):
        return 0

    def get_output_size(self, in_dims, **kwargs):
        return [Dim.unnamed(self.out_shape)]

    def __str__(self):
        return ",".join("(%s,%s,%s)" % elem for elem in self.act_slice)

@cls_op_name('batch_to_space')
class BatchToSpaceNode(NNNodeBase, SensitiveToOrderMixin, InsensitiveToQuantizationMixin):

    def __init__(self, *args,
                 block_shape=None,
                 crops=None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.block_shape = block_shape
        self.crops = crops

    def graph_label(self):
        return super().graph_label() + [f'blocks {self.block_shape!r}', f'crops {self.crops!r}']

    def get_parameter_size(self):
        return 0

    def get_output_size(self, in_dims, **kwargs):
        shape = batch_to_space_shape_nd(in_dims[0].shape, self.block_shape, self.crops)
        return [Dim.unnamed(shape)]

    @property
    def can_equalize(self):
        return False

    def __str__(self):
        return ""

@cls_op_name('space_to_batch')
class SpaceToBatchNode(NNNodeBase, SensitiveToOrderMixin, InsensitiveToQuantizationMixin):

    def __init__(self, *args,
                 block_shape=None,
                 pads=None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.block_shape = block_shape
        self.pads = pads

    def graph_label(self):
        return super().graph_label() + [f'blocks {self.block_shape!r}', f'pads {self.pads!r}']

    def get_parameter_size(self):
        return 0

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        shape = space_to_batch_shape_nd(in_dims[0].shape, self.block_shape, self.pads)
        return [Dim.unnamed(shape)]

    def __str__(self):
        return ""

@cls_op_name('tile')
class TileNode(NNNodeBase, SensitiveToOrderMixin, InsensitiveToQuantizationMixin):

    def __init__(self, *args,
                 reps=None,
                 pads=None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.reps = reps

    def get_parameter_size(self):
        return 0

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        out_shape = tuple([
            dim * rep
            for dim, rep in zip(in_dims[0].shape, self.reps)])
        return [Dim.unnamed(out_shape)]

    def __str__(self):
        return ""

