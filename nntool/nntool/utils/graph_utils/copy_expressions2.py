# Copyright (C) 2022  GreenWaves Technologies, SAS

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
from abc import ABC, abstractproperty
from functools import cached_property, cmp_to_key, reduce
from operator import attrgetter
from typing import Mapping, Sequence, Tuple
import collections.abc

from nntool.graph.types import (ConcatNode, FusionInputNode, SplitNode,
                                StridedSliceNode, TransposeNode)
from nntool.graph.types.base import NNNodeBase
from nntool.utils.graph import GraphView
from nntool.utils.graph_utils.copy_expressions import do_transpose

def overlaps(start1, start2, stride, end1, end2):
    if stride < 0:
        # negative indicates that the element is at index 0 inclusive
        temp = 0 if start2 < 0 else start2
        start2 = start1 + 1
        start1 = temp
    return start1 < end2 and end1 < start2

class AxisRange(collections.abc.Sequence):
    def __init__(self, start, stop, step=None) -> None:
        self._start = start
        self._stop = stop
        self._step = step

    def equal_bounds(self, other: object) -> bool:
        if not isinstance(other, AxisRange):
            return False
        return all(self[idx] == other[idx] for idx in range(2))

    def __len__(self) -> int:
        return 3

    def __getitem__(self, key):
        if key == 0:
            return self._start
        if key == 1:
            return self._stop
        if key == 2:
            if self._step is None:
                return 1
            return self._step
        raise KeyError()

    def __repr__(self) -> str:
        if self._step is None:
            return f'({self._start}, {self._stop})'
        return f'({self._start}, {self._stop}, {self._step})'

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AxisRange):
            return False
        return all(self[idx] == other[idx] for idx in range(3))

    def __lte__(self, other):
        if self[2] > 0:
            if other[2] > 0:
                return self[0] >= other[0] and self[1] <= other[1]
            else:
                return self[0] > other[1] and self[1] < other[0]
        else:
            if other[2] > 0:
                return self[1] > other[0] and self[0] < other[1]
            else:
                return self[0] <= other[0] and self[1] >= other[1]

class AxisSlice():
    def __init__(self, axis, axis_slice) -> None:
        self._axis = axis
        if not isinstance(axis_slice, AxisRange):
            axis_slice = AxisRange(*axis_slice)
        self._axis_slice = axis_slice

    @property
    def axis_slice(self):
        return self._axis_slice

    @property
    def axis(self):
        return self._axis

    def new_slice(self, axis_slice):
        return AxisSlice(self._axis, axis_slice)        

    def __repr__(self) -> str:
        return f"{self._axis}: {self._axis_slice}"


class TensorSliceBase(ABC):
    @abstractproperty
    def input_name(self):
        pass

    @abstractproperty
    def input_start(self) -> int:
        """ The actual start element from which this slice can be extracted

        Returns:
            int: element index
        """

    @abstractproperty
    def input_end(self) -> int:
        """ The actual end element from which this slice can be extracted

        Returns:
            int: element index
        """

    @cached_property
    def input_length(self) -> int:
        """ The length of the continuous elements from which this slice can be extracted

        Returns:
            int: element length
        """
        return self.input_end - self.input_start

    @abstractproperty
    def output_start(self) -> int:
        """ The actual start element produced

        Returns:
            int: element index
        """

    @abstractproperty
    def output_end(self) -> int:
        """ The actual end element produced

        Returns:
            int: element index
        """

    @cached_property
    def output_length(self) -> int:
        """ The length of the continuous elements which are produced

        Returns:
            int: element length
        """
        return self.output_end - self.output_start

    @staticmethod
    def cmp_func_in_order(ts1, ts2):
        if not isinstance(ts1, TensorSliceBase) or not isinstance(ts2, TensorSliceBase):
            raise ValueError()
        if ts1.input_name != ts2.input_name:
            return -1 if ts1.input_name < ts2.input_name else 1
        this_start, other_start, this_end, other_end = ts1.input_start, ts2.input_start, ts1.input_end, ts2.input_end
        if this_start < other_start:
            if this_end < other_end:
                return -1
            return 1
        elif this_start > other_start:
            return 1
        elif this_end < other_end:  # this_start == other_start
            return -1
        elif this_end == other_end:  # this_start == other_start
            return 0
        else:  # this_start == other_start and this_end > other_end
            return 1

    @staticmethod
    def cmp_func_out_order(ts1, ts2):
        if not isinstance(ts1, TensorSliceBase) or not isinstance(ts2, TensorSliceBase):
            raise ValueError()
        # outputs cannot overlap so just consider start
        this_st, oth_st = ts1.output_start, ts2.output_start
        if this_st < oth_st:
            return -1
        elif this_st > oth_st:
            return 1
        return 0


class TensorSlice(TensorSliceBase):
    """
    Represents a segment of a tensor as a slice of an input. A Tensor is a list of one or more of these slices.
    """

    def __init__(self, input_name, input_full_shape, slice_pat, slice_shape,
                 output_name, output_full_shape, output_slice) -> None:
        assert input_name
        self._params = (input_name, tuple(input_full_shape), slice_pat, tuple(
            slice_shape), output_name, tuple(output_full_shape), output_slice)

    @staticmethod
    def full_slice(shape):
        return tuple(AxisSlice(axis, AxisRange(0, dim, 1)) for axis, dim in enumerate(shape))

    @classmethod
    def from_shape(cls, name, shape):
        return cls(name, shape, cls.full_slice(shape), shape, name,
                   shape, tuple(zip([0]*len(shape), shape)))

    def from_slice(self, output_slice=None, output_full_shape=None, output_name=None):
        if output_slice is None:
            output_slice = self.output_slice
        if output_full_shape is None:
            output_full_shape = self.output_full_shape
        if output_name is None:
            output_name = self.output_name
        return self.__class__(
            self.input_name, self.input_full_shape, self.input_slice,
            self.shape, output_name, output_full_shape, output_slice)

    @cached_property
    def input_axis_lengths(self) -> Tuple[int]:
        return tuple(reduce(lambda s, x: [x*s[0]] + s if s else [x], reversed(self.input_full_shape[1:]), []) + [1])

    @cached_property
    def output_axis_lengths(self) -> Tuple[int]:
        return tuple(reduce(lambda s, x: [x*s[0]] + s if s else [x], reversed(self.output_full_shape[1:]), []) + [1])

    @property
    def input_name(self):
        return self._params[0]

    @property
    def input_full_shape(self):
        return self._params[1]

    @property
    def input_slice(self):
        return self._params[2]

    @property
    def input_axes(self):
        return [elem.axis for elem in self._params[2]]

    @property
    def input_axes_slice(self):
        return [elem.axis_slice for elem in self._params[2]]

    @property
    def shape(self):
        return self._params[3]

#pylint: disable=invalid-overridden-method
    @cached_property
    def output_start(self):
        return self.linear_start(tuple((sl[0], sl[1], 1)
                                       for sl in self.output_slice), self.output_full_shape)

#pylint: disable=invalid-overridden-method
    @cached_property
    def output_end(self):
        return self.linear_end(tuple((sl[0], sl[1], 1)
                                     for sl in self.output_slice), self.output_full_shape)

    @property
    def output_name(self):
        return self._params[4]

    @property
    def output_full_shape(self):
        return self._params[5]

    @property
    def output_slice(self):
        return self._params[6]

    @cached_property
    def is_transposed(self):
        axes = [input_sl.axis for input_sl in self.input_slice]
        return axes != sorted(axes)

#pylint: disable=invalid-overridden-method
    @cached_property
    def input_start(self) -> int:
        """ The actual start element from which this slice can be extracted

        Returns:
            int: element index
        """
        sorted_slice = [input_slice.axis_slice for input_slice in sorted(
            self.input_slice, key=attrgetter('axis'))]
        return self.linear_start(sorted_slice, self.input_full_shape)

#pylint: disable=invalid-overridden-method
    @cached_property
    def input_end(self) -> int:
        """ The actual end element from which this slice can be extracted

        Returns:
            int: element index
        """
        sorted_slice = [input_slice.axis_slice for input_slice in sorted(
            self.input_slice, key=attrgetter('axis'))]
        return self.linear_end(sorted_slice, self.input_full_shape)

    @staticmethod
    def linear_start(axis_slice, shape):
        start = 0
        mult = 1
        for idx, ax_sl in enumerate(reversed(axis_slice)):
            idx = len(axis_slice) - 1 - idx
            if ax_sl[2] < 0:
                start_dim = ax_sl[1] + 1
            else:
                start_dim = ax_sl[0]
            start += start_dim * mult
            mult *= shape[idx]
        return start

    @staticmethod
    def linear_end(axis_slice, shape):
        end = 0
        mult = 1
        for idx, ax_sl in enumerate(reversed(axis_slice)):
            idx = len(axis_slice) - 1 - idx
            if ax_sl[2] < 0:
                start_dim = ax_sl[2] + 1
                end_dim = ax_sl[1] + 1
                stride = -ax_sl[2]
            else:
                start_dim = ax_sl[0]
                end_dim = ax_sl[1]
                stride = ax_sl[2]
            end += (((1 + (end_dim - start_dim - 1)//stride)
                     * stride) + start_dim - 1) * mult
            mult *= shape[idx]
        return end

    def __repr__(self) -> str:
        return (f"{self.input_name}: {self.input_slice} Shape {list(self.shape)} "
                f"-> {self.output_name}: {self.output_slice}")

class BufferedTensorSlice(TensorSliceBase):
    @classmethod
    def from_tensorslice(cls, ts: TensorSlice):
        return cls(ts.input_name, ts.input_full_shape, ts.input_slice, ts.shape,
                 ts.output_name, ts.output_full_shape, ts.output_slice)

    def __repr__(self) -> str:
        return super().__repr__() + " BUF"

class CopyGroup(TensorSliceBase, collections.abc.Sequence):
    def __init__(self, slices: Sequence[TensorSliceBase]) -> None:
        super().__init__()
        if any(slices[0].input_name != sl.input_name or
               slices[0].output_name != sl.output_name for sl in slices):
            raise ValueError("must be same input and output")
        self._slices = []
        for sl in slices:
            if isinstance(sl, CopyGroup):
                self._slices.extend(sl)
            else:
                self._slices.append(sl)

#pylint: disable=invalid-overridden-method
    @cached_property
    def input_start(self) -> int:
        return min(sl.input_start for sl in self._slices)

#pylint: disable=invalid-overridden-method
    @cached_property
    def input_end(self) -> int:
        if not self._slices:
            return None
        return max(sl.input_end for sl in self._slices)

#pylint: disable=invalid-overridden-method
    @cached_property
    def output_start(self) -> int:
        if not self._slices:
            return None
        return min(sl.output_start for sl in self._slices)

#pylint: disable=invalid-overridden-method
    @cached_property
    def output_end(self) -> int:
        return max(sl.output_end for sl in self._slices)

    @cached_property
    def output_name(self) -> int:
        if not self._slices:
            return None
        return self._slices[0].output_name

#pylint: disable=invalid-overridden-method
    @cached_property
    def input_name(self) -> int:
        if not self._slices:
            return None
        return self._slices[0].input_name

    # TODO: Analysis routines

    @cached_property
    def is_solution(self):
        """ Can any slices be tiled
        """
        return all(tensor_slice in self.buffered_slices or tensor_slice in self.tiled_slices for tensor_slice in self)

    @cached_property
    def buffered_slices(self):
        """ Which slices are buffered
        """
        return filter(lambda x: isinstance(x, BufferedTensorSlice), self)

    @cached_property
    def tiled_slices(self):
        """ Which slices are tiled
        """
        ok_count = 1
        largest_out_idx, largest_out = max(enumerate(self), key=lambda x: x[1].output_length)
        res = [largest_out]
        for slice_idx, tensor_slice in enumerate(self):
            if slice_idx == largest_out_idx:
                continue
            if isinstance(tensor_slice, BufferedTensorSlice):
                ok_count += 1
                continue
            # TODO: In to out mapped differently
            # TODO: How about multi in/multi out
            if tensor_slice.output_start < largest_out.output_slice or tensor_slice.output_start > largest_out.output_slice:
                continue
            res.append(tensor_slice)
        # more work to do
        return res

    @cached_property
    def alloc_size(self):
        """ How much memory does this copy take
        """
        # if all inputs or outputs are strided with the same amount this should be taken into account here
        pass

    # implement Sequence abstracts
    def __getitem__(self, key):
        return self._slices.__getitem__(key)

    def __len__(self) -> int:
        return self._slices.__len__()

    def __repr__(self) -> str:
        return (f"{self.input_name}: ({self.input_start}, {self.input_end}) "
                f"-> {self.output_name}: ({self.output_start}, {self.output_end})")


def slice_overlap(start: int, end: int, slice_in: Tuple[int]) -> Tuple[int]:

    if slice_in[2] < 0:
        if slice_in[0] > end:
            rest = math.ceil(
                (slice_in[0]-(end - 1)) / slice_in[2]) * slice_in[2] - (slice_in[0]-(end - 1))
            out_start = end - 1 - rest
            offset = (out_start - slice_in[0]) // slice_in[2]
        else:
            out_start = slice_in[0]
            offset = 0
        if slice_in[1] < start:
            out_end = max(start-1, out_start - (1 + (out_start -
                                                     1 - (start-1)) // -slice_in[2]) * -slice_in[2])
        else:
            out_end = slice_in[1]
    else:
        if slice_in[0] < start:
            rest = math.ceil(
                (start - slice_in[0]) / slice_in[2]) * slice_in[2] - (start - slice_in[0])
            out_start = start + rest
            offset = (out_start - slice_in[0]) // slice_in[2]
        else:
            out_start = slice_in[0]
            offset = 0
        if slice_in[1] < end:
            out_end = slice_in[1]
        else:
            out_end = min(out_start + (1 + (end - out_start - 1) //
                                       slice_in[2]) * slice_in[2], end)

    length = math.ceil((out_end - out_start) / slice_in[2])
    return (out_start, out_end, slice_in[2]), offset, length


def slice_of_slice(orig_sl, sl, start, end):
    if sl[2] < 0:
        remove_start = end - sl[0]
        remove_end = sl[1] - start
    else:
        remove_start = sl[0] - start
        remove_end = end - sl[1]
    if orig_sl[2] < 0:
        if sl[2] < 0:
            return (
                orig_sl[1] + remove_start,
                orig_sl[0] - remove_end,
                orig_sl[2] * sl[2]
            )
        else:
            return (
                orig_sl[0] - remove_start,
                orig_sl[1] + remove_end,
                orig_sl[2] * sl[2]
            )
    else:
        if sl[2] < 0:
            return (
                orig_sl[1] - remove_start,
                orig_sl[0] + remove_end,
                orig_sl[2] * sl[2]
            )
        else:
            return (
                orig_sl[0] + remove_start,
                orig_sl[1] - remove_end,
                orig_sl[2] * sl[2]
            )


class CopyKernelGenerator():
    def __init__(self) -> None:
        pass

    @classmethod
    def transpose_impl(cls, transpose: Tuple[int], tensor: Sequence[TensorSlice], out_name="") -> Sequence[TensorSlice]:
        return tuple(
            TensorSlice(
                in_slice.input_name,
                in_slice.input_full_shape,
                do_transpose(transpose, in_slice.input_slice),
                do_transpose(transpose, in_slice.shape),
                out_name,
                do_transpose(transpose, in_slice.output_full_shape),
                do_transpose(transpose, in_slice.output_slice))
            for in_slice in tensor)

    @classmethod
    def transpose(cls, node: NNNodeBase, inputs: Sequence[Sequence[TensorSlice]]):
        if not node.transpose:
            return inputs
        return (cls.transpose_impl(node.transpose, inputs[0], out_name=node.name), )

    @classmethod
    def concat_impl(cls, axis, inputs: Sequence[Sequence[TensorSlice]], out_name="") -> Sequence[TensorSlice]:
        # this just adds all the sliced tensors together down an axis
        res, cur_idx = [], 0
        axis_dim = sum(tslice.output_slice[axis][1]-tslice.output_slice[axis][0]
                       for tensor in inputs for tslice in tensor)
        for tensor in inputs:
            for tslice in tensor:
                res.append(tslice.from_slice(
                    output_slice=tuple(axis_sl if axis != idx else (cur_idx, cur_idx + axis_sl[1] - axis_sl[0])
                                       for idx, axis_sl in enumerate(tslice.output_slice)),
                    output_full_shape=tuple(axis_dim if idx == axis else dim for idx, dim in enumerate(
                        tslice.output_full_shape)),
                    output_name=out_name)
                )
                cur_idx += tslice.shape[axis]
        return tuple(res)

    @classmethod
    def concat(cls, node: NNNodeBase, inputs: Sequence[Sequence[TensorSlice]]):
        return (cls.concat_impl(node.axis, inputs, out_name=node.name),)

    @classmethod
    def split_impl(cls, slices, out_shapes,
                   input_tensor: Sequence[TensorSlice], out_name="") -> Sequence[Sequence[TensorSlice]]:
        output = tuple(cls.slice_impl(in_slice, out_shapes[idx], input_tensor, out_name=out_name)
                       for idx, in_slice in enumerate(slices))
        return output

    @classmethod
    def split(cls, node: NNNodeBase, inputs: Sequence[Sequence[TensorSlice]]):
        # TODO: Output reshapes
        return cls.split_impl(node.act_slices, node.out_shapes, inputs[0], out_name=node.name)

    @classmethod
    def slice_impl(cls, slice_pat: Tuple[int], output_shape,
                   tensor: Sequence[TensorSlice], out_name="") -> Sequence[TensorSlice]:
        """ Computes the projection of a slice into a sequence of TensorSlices

        The output projection is always 'forward' i.e. just a start and end for each segment with a stride of 1
        The input slice may be modified by the slice pattern

        Args:
            slice_pat (Tuple[int]): Start, stop and step of slice
            tensor (Sequence[TensorSlice]): Sequence of tensor slices to slice

        Returns:
            Sequence[TensorSlice]: A new sequence of TensorSlices representing the sliced input
        """
        new_elements = []
        for elem in tensor:
            # drop elements that are not in the incomming slice
            if any(not overlaps(sl[0], sl[1], sl[2], out_sl[0], out_sl[1])
                   for sl, out_sl in zip(slice_pat, elem.output_slice)):
                continue

            out_start = []
            out_end = []
            out_slice = []
            out_shape = []
            for incomming_slice, (start, end), elem_sl in zip(slice_pat, elem.output_slice, elem.input_slice):
                axis_slice = elem_sl.axis_slice
                # firstly compute the slice just within this segment
                inner_slice, offset, length = slice_overlap(
                    start, end, incomming_slice)
                # now apply that slice to the original slice
                new_slice = slice_of_slice(axis_slice, inner_slice, start, end)
                out_start.append(offset)
                out_end.append(offset + length)
                out_shape.append(length)
                out_slice.append(elem_sl.new_slice(new_slice))
            new_elements.append(TensorSlice(
                elem.input_name, elem.input_full_shape, out_slice, out_shape,
                out_name, output_shape, tuple(zip(out_start, out_end))))
        new_elements.sort(key=cmp_to_key(TensorSlice.cmp_func_out_order))
        return tuple(new_elements)

    @classmethod
    def slice(cls, node: NNNodeBase, inputs: Sequence[Sequence[TensorSlice]]):
        # TODO: Output reshapes
        return (cls.slice_impl(node.act_slice, node.out_shape, inputs[0], out_name=node.name),)

    @classmethod
    def process_slices(cls, node: NNNodeBase, inputs: Sequence[Sequence[TensorSlice]]):
        if isinstance(node, TransposeNode):
            return cls.transpose(node, inputs)
        if isinstance(node, ConcatNode):
            return cls.concat(node, inputs)
        if isinstance(node, SplitNode):
            return cls.split(node, inputs)
        if isinstance(node, StridedSliceNode):
            return cls.slice(node, inputs)
        return inputs

    @staticmethod
    def get_at_index(node_outputs, node, idx):
        outs = node_outputs.get(node)
        if outs is None or idx >= len(outs):
            return None
        return outs[idx]

    @classmethod
    def walk_down(
            cls,
            subg: GraphView,
            node: NNNodeBase,
            node_outputs: Mapping[NNNodeBase, Sequence[TensorSlice]],
            is_input=False):

        if is_input:
            if isinstance(node, FusionInputNode):
                in_dims = [node.dims]
            else:
                in_dims = node.in_dims
            dim_slices = tuple([(TensorSlice.from_shape(node.name, in_dim.shape),)
                                if in_dim else False
                                for in_dim in in_dims])
        else:
            dim_slices = tuple([cls.get_at_index(
                node_outputs, edge.from_node, edge.from_idx) for edge in subg.indexed_in_edges(node)])
            # all edges not created
            if any(val is None for val in dim_slices):
                return

        # set output edges
        node_outputs[node] = cls.process_slices(node, dim_slices)

        # explore graph
        for edge_set in subg.indexed_out_edges(node.name):
            for edge in edge_set:
                cls.walk_down(subg, edge.to_node, node_outputs)

    @classmethod
    def eval(cls, subg: GraphView) -> Mapping[str, Sequence[Sequence[TensorSlice]]]:
        node_slices = {}
        for inp in subg.inputs():
            cls.walk_down(subg, inp, node_slices, is_input=True)
        return [out_slice.from_slice(output_name=node.name)
                for node in subg.outputs()
                for out_slice in node_slices[node][0]]
