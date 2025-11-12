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

from dataclasses import dataclass
from functools import reduce
from operator import attrgetter
from typing import Optional, Sequence, Tuple
from weakref import WeakKeyDictionary

import numpy as np

from nntool.graph.types import NNNodeBase

@dataclass(frozen=True)
class TensorStackSegment():
    start: int
    end: int
    node: NNNodeBase
    idx: int
    direction: str

    def __getitem__(self, idx):
        if idx == 0:
            return self.start
        if idx == 1:
            return self.end
        if idx == 2:
            return self.node
        if idx == 3:
            return self.idx

    def __len__(self) -> int:
        return 4

    def move_right(self, amount) -> "TensorStackSegment":
        return TensorStackSegment(self.start + amount, self.end + amount, self.node, self.idx, self.direction)

    @staticmethod
    def all_aligned(segs: Sequence["TensorStackSegment"], direction="down") -> bool:
        end_offset = None
        for seg in segs:
            if end_offset is not None and end_offset != seg.start:
                return False
            end_offset = seg.end
        return True

InOutStacks = Tuple[Sequence[TensorStackSegment], Sequence[TensorStackSegment]]

def reduce_slice(s, x):
    cur_start, int_size = s
    seg_start, seg_end, _ = x
    cur_start = seg_start * int_size
    cur_end = seg_end * int_size
    int_size = cur_end - cur_start
    return (cur_start, int_size)

class TensorStack():
    def __init__(self, input_stacks=None, output_stacks=None) -> None:
        if input_stacks is None:
            input_stacks = []
        if output_stacks is None:
            output_stacks = []
        self._input_stacks = input_stacks
        self._output_stacks = output_stacks
        self._nodes = list(set(seg.node for seg in self._input_stacks))
        self._id = None

    @staticmethod
    def segs_from_concat(node: NNNodeBase) -> InOutStacks:
        start = 0
        input_stacks = []
        for idx, in_dim in enumerate(node.in_dims):
            size = np.prod(in_dim.shape)
            input_stacks.append(
                TensorStackSegment(start, start + size, node, idx, "in")
            )
            start += size
        output_stacks = [TensorStackSegment(0, np.prod(node.out_dims[0].shape), node, 0, "out")]
        return input_stacks, output_stacks

    @staticmethod
    def from_concat(node: NNNodeBase) -> "TensorStacks":
        input_stacks, output_stacks = TensorStack.segs_from_concat(node)
        return TensorStack(input_stacks, output_stacks)

    @staticmethod
    def segs_from_split(node: NNNodeBase) ->  InOutStacks:
        in_shape = node.in_dims[0].shape
        input_stacks = [TensorStackSegment(0, np.prod(in_shape), node, 0, "in")]
        output_stacks = []
        for idx, act_slice in enumerate(node.act_slices):
            start, size = reduce(reduce_slice, reversed(act_slice), (0, 1))
            output_stacks.append(
                TensorStackSegment(start, start + size, node, idx, "out")
            )
        return input_stacks, output_stacks

    @staticmethod
    def from_split(node: NNNodeBase) -> "TensorStacks":
        input_stacks, output_stacks = TensorStack.segs_from_split(node)
        return TensorStack(input_stacks, output_stacks)

    @property
    def primary_node(self) -> NNNodeBase:
        max_end = max(self.input, key=attrgetter('end'))
        return max_end.node

    @property
    def id(self) -> int:
        return self._id

    @property
    def nodes(self) -> Sequence[NNNodeBase]:
        return self._nodes

    @property
    def num_nodes(self):
        return len(self._nodes)

    @property
    def input(self) -> Sequence[TensorStackSegment]:
        return self._input_stacks

    @input.setter
    def input(self, val: Sequence[TensorStackSegment]):
        self._input_stacks = val

    @property
    def output(self) -> Sequence[TensorStackSegment]:
        return self._output_stacks

    @output.setter
    def output(self, val: Sequence[TensorStackSegment]):
        self._output_stacks = val

    @property
    def in_size(self):
        return max(elem.end for elem in self.input)

    @property
    def out_size(self):
        return max(elem.end for elem in self.output)

    @property
    def largest_segment(self) -> TensorStackSegment:
        return max((elem for elem in self.input + self.output), key=lambda elem: elem.end - elem.start)

    @property
    def primary_segment(self) -> Optional[TensorStackSegment]:
        largest = self.largest_segment
        if largest.start == 0 and largest.end == self.in_size:
            return largest
        return None

    def set_id(self, val: int):
        if self._id is not None:
            raise ValueError("Id is already set")
        self._id = val

    def input_seg(self, node, idx):
        return next((seg for seg in self.input if seg.node == node and seg.idx == idx), None)

    def input_segs(self, node):
        return sorted((seg for seg in self.input if seg.node == node), key=attrgetter('idx'))

    def output_seg(self, node, idx):
        return next((seg for seg in self.output if seg.node == node and seg.idx == idx), None)

    def output_segs(self, node):
        return sorted((seg for seg in self.output if seg.node == node), key=attrgetter('idx'))

    def merge_stack_at(self, other: "TensorStack", node: NNNodeBase):
        cur_node_input = self.input_segs(node)
        other_node_input = other.input_segs(node)
        offset = other_node_input[0].start - cur_node_input[0].start
        if offset:
            self.input = [seg.move_right(offset) for seg in self.input]
            self.output = [seg.move_right(offset) for seg in self.output]
        self.input += [seg for seg in other.input if seg.node != node]
        self.output += [seg for seg in other.output if seg.node != node]
        self._nodes = list(set(self.nodes + other.nodes))

class TensorStacks(Sequence):
    StackIds = WeakKeyDictionary()

    def __init__(self) -> None:
        self._stacks = []
        self._merged_map = {}

    def __getitem__(self, idx):
        return self._stacks[idx]

    def __len__(self):
        return len(self._stacks)

    def _add_stack(self, stack: TensorStack):
        self._stacks.append(stack)
        self._merged_map[stack] = stack
        return stack

    def number_stacks(self):
        idx = 0
        for stack in self._stacks:
            while idx in self.StackIds.values():
                idx += 1
            self.StackIds[stack] = idx
            stack.set_id(idx)


    def from_concat(self, node: NNNodeBase) -> TensorStack:
        return self._add_stack(TensorStack.from_concat(node))

    def from_split(self, node: NNNodeBase) -> TensorStack:
        return self._add_stack(TensorStack.from_split(node))

    def output_seg(self, node, idx):
        for stack in self._stacks:
            if node in stack.nodes:
                return stack, stack.output_seg(node, idx)
        return None, None

    def apply_stacks(self):
        for stack in self._stacks:
            for node in stack.nodes:
                node.stack = stack

    def concat_on_output(self, node: NNNodeBase, cur_stack: TensorStack, output_segment: TensorStackSegment,
                         all_segments: Sequence[TensorStackSegment], internal_edges, cur_tensor) -> Optional[InOutStacks]:
        """ Add concat node:cur_tensor to stack on output segment (already in stack)

        Args:
            node (NNNodeBase): Concat to add
            cur_tensor (int): input tensor
            output_segment (TensorStackSegment): segment in stack connected to concat input

        Returns:
            Optional[InOutStacks]: Newly created stack segments that have been added (in in and out order)
        """
        assert output_segment in cur_stack.output
        # if a connection is indirect then we do not need to worry about alignment
        # but we do need to worry about it overwriting an input of another segment
        input_segs, output_segs = TensorStack.segs_from_concat(node)
        seg_match = list(zip(all_segments, internal_edges, input_segs))
        in_idx = internal_edges.index(cur_tensor)

        segs = None
        merged_stack = None
        offset = 0
        for idx, (seg_pair, edge, stack_seg) in enumerate(seg_match):
            external_edge = seg_pair is None
            if not external_edge:
                unlinked_edge = seg_pair[2]
                if not segs:
                    if not unlinked_edge:
                        cur_stack = self._merged_map[seg_pair[0]]
                        segs = [(idx, seg_pair[1])]
                    continue

                if not unlinked_edge and self._merged_map[seg_pair[0]] == cur_stack:
                    segs.append((idx, seg_pair[1]))
                    continue

                merged_stack = self.add_segment(node, cur_stack, merged_stack, segs)

                if unlinked_edge:
                    cur_stack = None
                    segs = None
                else:
                    cur_stack = self._merged_map[seg_pair[0]]
                    segs = [(idx, seg_pair[1])]

        merged_stack = self.add_segment(node, cur_stack, merged_stack, segs)

        return merged_stack

    def add_segment(self, node, cur_stack, merged_stack, segs):
        if not segs:
            return merged_stack
        indexes, segments = list(zip(*segs))
        if TensorStackSegment.all_aligned(segments):
            is_left_seg = segments[0].start == 0
            is_right_seg = segments[-1].end == cur_stack.out_size
            is_left_concat = indexes[0] == 0
            is_right_concat = indexes[-1] == len(node.in_dims) - 1
            is_all_concat = is_left_concat and is_right_concat
            if      ((is_left_seg and is_right_seg) or      # is whole incomming stack so will always fit
                    (is_all_concat) or                      # all the segments are consumed by the concat
                    (is_right_concat and is_left_seg) or    # at the end of the concat and lhs of incoming stack
                                                            # i.e. can poke out right
                    (is_left_concat and is_right_seg)):     # at the start of the concat and rhs of incoming stack
                                                            # i.e. can poke out left
                input_segs, output_segs = TensorStack.segs_from_concat(node)
                cur_stack_input_segs = cur_stack.input
                cur_stack_output_segs = cur_stack.output
                if not is_left_concat:
                    offset = input_segs[indexes[0]-1].end
                    cur_stack_input_segs = [seg.move_right(offset) for seg in cur_stack.input]
                    cur_stack_output_segs = [seg.move_right(offset) for seg in cur_stack.output]
                if not is_left_seg:
                    offset = segments[0].start
                    input_segs = [seg.move_right(offset) for seg in input_segs]
                    output_segs = [seg.move_right(offset) for seg in output_segs]
                cur_stack.input = cur_stack_input_segs + input_segs
                cur_stack.output = cur_stack_output_segs + output_segs
                cur_stack.nodes.append(node)
                if merged_stack and cur_stack != merged_stack:
                    merged_stack.merge_stack_at(cur_stack, node)
                    self._stacks.remove(cur_stack)
                    self._merged_map[cur_stack] = merged_stack
                else:
                    merged_stack = cur_stack
        return merged_stack

    def split_on_output(self, node: NNNodeBase, cur_stack: TensorStack,
                        output_segment: TensorStackSegment) -> Optional[Sequence[TensorStackSegment]]:
        # this is subdividing an output so should always be valid
        assert output_segment in cur_stack.output
        input_stacks, output_stacks = TensorStack.segs_from_split(node)
        if output_segment.start:
            input_stacks = [seg.move_right(output_segment.start) for seg in input_stacks]
            output_stacks = [seg.move_right(output_segment.start) for seg in output_stacks]
        cur_stack.input += input_stacks
        cur_stack.output += output_stacks
        cur_stack.nodes.append(node)
        return input_stacks, output_stacks
