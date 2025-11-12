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
#

from abc import ABC, abstractmethod
from functools import cmp_to_key, total_ordering
from itertools import groupby
from typing import Callable, Generator, Optional, Sequence, Union


def distinct_permutations(iterable, r=None):
    """Yield successive distinct permutations of the elements in *iterable*.
        >>> sorted(distinct_permutations([1, 0, 1]))
        [(0, 1, 1), (1, 0, 1), (1, 1, 0)]
    Equivalent to ``set(permutations(iterable))``, except duplicates are not
    generated and thrown away. For larger input sequences this is much more
    efficient.
    Duplicate permutations arise when there are duplicated elements in the
    input iterable. The number of items returned is
    `n! / (x_1! * x_2! * ... * x_n!)`, where `n` is the total number of
    items input, and each `x_i` is the count of a distinct item in the input
    sequence.
    If *r* is given, only the *r*-length permutations are yielded.
        >>> sorted(distinct_permutations([1, 0, 1], r=2))
        [(0, 1), (1, 0), (1, 1)]
        >>> sorted(distinct_permutations(range(3), r=2))
        [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    """
    # Algorithm: https://w.wiki/Qai
    def _full(A):
        while True:
            # Yield the permutation we have
            yield tuple(A)

            # Find the largest index i such that A[i] < A[i + 1]
            for i in range(size - 2, -1, -1):
                if A[i] < A[i + 1]:
                    break
            #  If no such index exists, this permutation is the last one
            else:
                return

            # Find the largest index j greater than j such that A[i] < A[j]
            for j in range(size - 1, i, -1):
                if A[i] < A[j]:
                    break

            # Swap the value of A[i] with that of A[j], then reverse the
            # sequence from A[i + 1] to form the new permutation
            A[i], A[j] = A[j], A[i]
            A[i + 1:] = A[: i - size: -1]  # A[i + 1:][::-1]

    # Algorithm: modified from the above
    def _partial(A, r):
        # Split A into the first r items and the last r items
        head, tail = A[:r], A[r:]
        right_head_indexes = range(r - 1, -1, -1)
        left_tail_indexes = range(len(tail))

        while True:
            # Yield the permutation we have
            yield tuple(head)

            # Starting from the right, find the first index of the head with
            # value smaller than the maximum value of the tail - call it i.
            pivot = tail[-1]
            for i in right_head_indexes:
                if head[i] < pivot:
                    break
                pivot = head[i]
            else:
                return

            # Starting from the left, find the first value of the tail
            # with a value greater than head[i] and swap.
            for j in left_tail_indexes:
                if tail[j] > head[i]:
                    head[i], tail[j] = tail[j], head[i]
                    break
            # If we didn't find one, start from the right and find the first
            # index of the head with a value greater than head[i] and swap.
            else:
                for j in right_head_indexes:
                    if head[j] > head[i]:
                        head[i], head[j] = head[j], head[i]
                        break

            # Reverse head[i + 1:] and swap it with tail[:r - (i + 1)]
            tail += head[: i - r: -1]  # head[i + 1:][::-1]
            i += 1
            head[i:], tail[:] = tail[: r - i], tail[r - i:]

    items = sorted(iterable)

    size = len(items)
    if r is None:
        r = size

    if 0 < r <= size:
        return _full(items) if (r == size) else _partial(items, r)

    return iter(() if r else ((),))


class OpWrapper(ABC):
    @property
    @abstractmethod
    def input(self):
        pass

    @property
    @abstractmethod
    def inputs(self):
        pass

    @property
    @abstractmethod
    def op_type(self):
        pass

    @property
    def name(self):
        return "not implemented"

    def only_output(self, graph, tensor):
        return True

    def is_same(self, match_op_type, match_op_type_set):
        if match_op_type is None:
            return True
        if not isinstance(match_op_type, str):
            raise ValueError('bad match type')
        if match_op_type == "*":
            return True
        if match_op_type_set is not None and self.op_type in match_op_type_set:
            return True
        return False


@total_ordering
class PatternBase(ABC):
    def __init__(self, contents) -> None:
        super().__init__()
        self._contents = contents

    @abstractmethod
    def copy(self, level):
        pass

    @abstractmethod
    def match(self, graph, op: OpWrapper, tensor, depth=0, **kwargs):
        pass

    @property
    def contents(self):
        return self._contents

    def __or__(self, other):
        return OrPattern(self, other)

    def __lt__(self, other):
        return self.__hash__() < other.__hash__()


class OrPattern(PatternBase):
    def __init__(self, *args) -> None:
        super().__init__(args)

    def copy(self, level):
        contents = [elem.copy(level) for elem in self.contents]
        return OrPattern(*contents)

    def match(self, graph, op: OpWrapper, tensor, depth=0, **kwargs):
        res, match_list = False, []
        for pat in self.contents:
            res, match_list = pat.match(
                graph, op, tensor, depth=depth, **kwargs)
            if res:
                return res, match_list
        return res, match_list

    def __str__(self) -> str:
        inner = "|".join(str(elem) for elem in self.contents)
        return f'({inner})'


class RepeatInput(PatternBase):
    def __init__(self, handler=None) -> None:
        super().__init__([])
        self.handler = handler

    def copy(self, level):
        return self

    def match(self, graph, op: OpWrapper, tensor, depth=0, **kwargs):
        return self.handler.match(graph, op, tensor, depth=depth, **kwargs)


class NonExclusiveEdgePattern(PatternBase):
    def __init__(self, arg) -> None:
        super().__init__([arg])

    def copy(self, level):
        NonExclusiveEdgePattern(self.contents[0].copy(level))

    def match(self, graph, op: OpWrapper, tensor, depth=0, **kwargs):
        kwargs['exclusive'] = False
        return self.contents[0].match(graph, op, tensor, depth=depth, **kwargs)


class NodePatternBase(PatternBase):
    @staticmethod
    def _match(graph, pattern, op_type, op_type_set, inputs, op: OpWrapper, tensor,
               depth=0, all_exclusive=True, exclusive=None, match_all=True,
               allow_reorder=False, **kwargs):

        debug = kwargs.get('trace')
        match_list = []

        # exclusive passed indicates that this edge must be the only one on this output
        if exclusive and not op.only_output(graph, op, tensor):
            if debug and depth:
                debug(depth, f'{op} fails only output')
            return False, match_list

        if op_type is None:
            if debug and depth:
                debug(depth, f'{op} matches None')
            return True, match_list

        if op.is_same(op_type, op_type_set):
            match_list.append([pattern, op, tensor])
        else:
            if debug and depth:
                debug(depth, f'{op} fails same {op_type} {op_type_set}')
            return False, match_list

        if not inputs:
            # If pattern.inputs is empty, skips the rest and accepts all the inputs.
            if debug and depth:
                debug(depth, f'{op} matches empty inputs')
            return True, match_list

        if not op.inputs or (match_all and len(op.inputs) != len(inputs)):
            if debug and depth:
                debug(depth, f'{op} fails match has no inputs or wrong count')
            return False, match_list

        if len(op.inputs) == len(inputs):
            if allow_reorder:
                pattern_inputs_list = distinct_permutations(inputs)
            else:
                pattern_inputs_list = [inputs]
        else:
            pattern_inputs_list = distinct_permutations(
                inputs + ([NodePattern(None)] * (len(op.inputs) - len(inputs))))

        if debug:
            debug(depth, f'{op}->')
        for possible_pattern_inputs in pattern_inputs_list:
            pat = list(zip(op.input, op.inputs, possible_pattern_inputs))
            match_flag_of_inputs = []
            match_lists_of_inputs = []
            for input_tensor, input_op, input_pattern in pat:
                if input_pattern is None:
                    match_flag_of_inputs.append(True)
                else:
                    flag, match_list_of_input = input_pattern.match(
                        graph, input_op, input_tensor, depth=depth + 1, exclusive=all_exclusive, **kwargs)
                    match_flag_of_inputs.append(flag)
                    match_lists_of_inputs.extend(match_list_of_input)

            if all(match_flag_of_inputs):
                if debug:
                    debug(depth, f'<-{op} {"MATCH" if depth==0 else "OK"}')
                match_list.extend(match_lists_of_inputs)
                return True, match_list
        if debug:
            debug(depth, f'<-{op} FAIL')
        return False, match_list


class NodePattern(NodePatternBase):
    def __init__(self, op_type, name=None, inputs=None, allow_reorder=None, match_all=True, all_exclusive=True, where=None):
        self._op_type = op_type
        self._name = name
        self.allow_reorder = allow_reorder
        self.all_exclusive = all_exclusive
        self.match_all = match_all
        self._where = where
        if inputs is None:
            inputs = []
        super().__init__([
            input_pattern if isinstance(input_pattern, PatternBase) else
            NodePattern(input_pattern) for input_pattern in inputs
        ])
        if isinstance(op_type, str):
            self.op_type_set = set(op.upper()
                                   for op in op_type.split('|')) if op_type else set()
        else:
            self.op_type_set = None

    def check_where(self, graph, op, tensor):
        if self._where:
            return self._where(graph, op, tensor)
        return True

    def copy(self, level):
        name = f"{self._name}{level}" if self._name else None
        return NodePattern(self._op_type, name,
                           inputs=[elem.copy(level) for elem in self.contents],
                           allow_reorder=self.allow_reorder, match_all=self.match_all,
                           all_exclusive=self.all_exclusive)

    def where(self, cond):
        self._where = cond
        return self

    @property
    def op_type(self):
        return self._op_type

    @property
    def inputs(self):
        return self.contents

    @property
    def name(self):
        return self._name

    def match(self, graph, op: OpWrapper, tensor, depth=0, **kwargs):
        return self._match(graph, op, tensor, depth=depth, **kwargs)

    def _match(self, graph, op: OpWrapper, tensor, depth=0, exclusive=None, **kwargs):
        debug = kwargs.get('trace')
        match_list = []

        # exclusive passed indicates that this edge must be the only one on this output
        if exclusive and op and not op.only_output(graph, tensor):
            if debug and depth:
                debug(depth, f'{op} fails only output')
            return False, match_list

        if self.op_type is None:
            if debug and depth:
                debug(depth, f'{op} matches None')
            return self.check_where(graph, op, tensor), match_list

        if op and op.is_same(self.op_type, self.op_type_set):
            match_list.append([self, op, tensor])
        else:
            if debug and depth:
                debug(depth, f'{op} fails same {self.op_type} {self.op_type_set}')
            return False, match_list

        if not self.inputs:
            # If pattern.inputs is empty, skips the rest and accepts all the inputs.
            if debug and depth:
                debug(depth, f'{op} matches empty inputs')
            return self.check_where(graph, op, tensor), match_list

        if not op.inputs or (self.match_all and len(op.inputs) != len(self.inputs)):
            if debug and depth:
                debug(depth, f'{op} fails match has no inputs or wrong count')
            return False, match_list

        # Nones (match anything) added to inputs for match 
        if len(op.inputs) == len(self.inputs):
            pattern_inputs_list = [self.inputs]
        else:
            pattern_inputs_list = [self.inputs + ([NodePattern(None)] * (len(op.inputs) - len(self.inputs)))]

        # If allow_reorder then match all permutations of input matches
        if self.allow_reorder:
            pattern_inputs_list = distinct_permutations(pattern_inputs_list[0])

        if not self.check_where(graph, op, tensor):
            return False, match_list

        if debug:
            debug(depth, f'{op} ({self.name})->')
        for possible_pattern_inputs in pattern_inputs_list:
            pat = list(zip(op.input, op.inputs, possible_pattern_inputs))
            match_flag_of_inputs = []
            match_lists_of_inputs = []
            for input_tensor, input_op, input_pattern in pat:
                if input_pattern is None:
                    match_flag_of_inputs.append(True)
                else:
                    flag, match_list_of_input = input_pattern.match(
                        graph, input_op, input_tensor, depth=depth + 1, exclusive=self.all_exclusive, **kwargs)
                    match_flag_of_inputs.append(flag)
                    match_lists_of_inputs.extend(match_list_of_input)

            if all(match_flag_of_inputs):
                if debug:
                    debug(depth, f'<-{op} {"MATCH" if depth==0 else "OK"}')
                match_list.extend(match_lists_of_inputs)
                return True, match_list
        if debug:
            debug(depth, f'<-{op} FAIL')
        return False, match_list

class RepeatNodePattern(PatternBase):
    def __init__(self, repeat_element: PatternBase, then_element: PatternBase = None, then_exclusive = True,
                 min_num: int = 0, max_num: int = None, input_types=None) -> None:
        super().__init__([])
        self._repeat_element = repeat_element
        self._then_element = then_element
        self._then_exclusive = then_exclusive
        self._min_num = min_num
        self._max_num = max_num
        self._hook_handler(repeat_element, input_types=input_types)

    def copy(self, level):
        return RepeatNodePattern(self._repeat_element.copy(level), self._then_element.copy(level),
                                 then_exclusive=self._then_exclusive,
                                 min_num=self._min_num, max_num=self._max_num)

    def _hook_handler(self, repeat_element, input_types=None):
        if input_types is None:
            input_types = set()
        if isinstance(repeat_element, RepeatInput):
            repeat_element.handler = self
        elif (isinstance(repeat_element, NodePattern) and
            ((repeat_element.op_type_set and (input_types & repeat_element.op_type_set)) or
             repeat_element.op_type in input_types)):
            pass
        elif isinstance(repeat_element, RepeatNodePattern):
            raise ValueError(
                "A repeat pattern cannot contain a repeat pattern")
        elif isinstance(repeat_element, NodePattern) and not repeat_element.inputs:
            elem = RepeatInput(self)
            repeat_element.inputs.append(elem)
        else:
            for elem in repeat_element.contents:
                RepeatNodePattern._hook_handler(self, elem, input_types=input_types)

    def match(self, graph, op: OpWrapper, tensor, depth=0, num_repeats=0, **kwargs):
        debug = kwargs.get('trace')
        if self._max_num is None or num_repeats < self._max_num:
            pattern = self._repeat_element.copy(num_repeats)
            res, match_list = pattern.match(
                graph, op, tensor, depth=depth, num_repeats=num_repeats+1, **kwargs)
            if res:
                return res, match_list
        if num_repeats < self._min_num:
            if debug:
                debug(depth, f'repeat count {num_repeats} < {self._min_num}')
            return False, match_list
        if self._then_element:
            kwargs['exclusive'] = self._then_exclusive
            res, match_list = self._then_element.match(
                graph, op, tensor, depth=depth, **kwargs)
        if debug:
            debug(depth, f'repeat {"matches" if res else "fails"}')
        return res, match_list


class MatchResult():

    def __init__(self):
        self._pattern_to_op_tensor = {}
        self._name_to_pattern = {}

    @property
    def patterns(self):
        return tuple(self._pattern_to_op_tensor.keys())

    @property
    def names(self):
        return tuple(self._name_to_pattern.keys())

    @property
    def nodes(self):
        return tuple(n[0] for n in self._pattern_to_op_tensor.values())

    @property
    def tensors(self):
        return tuple(n[1] for n in self._pattern_to_op_tensor.values())

    @property
    def has_unique_tensors(self):
        return not any(len(t) > 1 for t in self.tensors)

    @property
    def unique_tensors(self):
        if not self.has_unique_tensors:
            raise ValueError('tensors are not unique')
        return tuple(tuple(t)[0] if t else None for t in self.tensors)

    def add(self, pattern, op, tensor):
        if pattern in self._pattern_to_op_tensor:
            assert self._pattern_to_op_tensor[pattern][0] == op
            if tensor:
                self._pattern_to_op_tensor[pattern][1].add(tensor)
        else:
            self._pattern_to_op_tensor[pattern] = op, {
                tensor} if tensor else {}
        if pattern.name is not None:
            self._name_to_pattern[pattern.name] = pattern

    def _to_pattern(self, pattern_or_name):
        if isinstance(pattern_or_name, NodePattern):
            return pattern_or_name

        if isinstance(pattern_or_name, str):
            return self._name_to_pattern.get(pattern_or_name)

        raise ValueError(f'pattern_or_name has type {type(pattern_or_name)}. Expect OpTypePattern or str.')

    def get_op(self, pattern_or_name, default=None):
        op_and_tensor = self._pattern_to_op_tensor.get(
            self._to_pattern(pattern_or_name))
        if op_and_tensor:
            return op_and_tensor[0]
        return default

    def get_ops(self, *pattern_or_names, default=None):
        return tuple(self.get_op(pat, default=default) for pat in pattern_or_names)

    def get_tensor(self, pattern_or_name, default=None):
        op_and_tensor = self._pattern_to_op_tensor.get(
            self._to_pattern(pattern_or_name))
        if op_and_tensor:
            return op_and_tensor[1]
        return default

    def get_nodes(self):
        return [n[0] for n in self._pattern_to_op_tensor.values()]

    @staticmethod
    def cmp(match_res1: "MatchResult", match_res2: "MatchResult"):
        if match_res1 < match_res2 or match_res2 < match_res1:
            return 0
        if len(match_res1.get_nodes()) < len(match_res2.get_nodes()):
            return -1
        return 1

    def __lt__(self, other):
        if not isinstance(other, MatchResult):
            return False
        return set(self.get_nodes()) < set(other.get_nodes())

    def __gt___(self, other):
        if not isinstance(other, MatchResult):
            return False
        return set(other.get_nodes()) < set(self.get_nodes())

    def __len__(self):
        return len(self._pattern_to_op_tensor.values())


class MatchCondition():
    def __init__(self, func: Callable[[MatchResult], bool]) -> None:
        self.func = func

    def __and__(self, other):
        if not isinstance(other, MatchCondition):
            raise ValueError()
        func = self.func
        ofunc = other.func
        return MatchCondition(lambda res: func(res) and ofunc(res))

    def __or__(self, other):
        if not isinstance(other, MatchCondition):
            raise ValueError()
        func = self.func
        ofunc = other.func
        return MatchCondition(lambda res: func(res) or ofunc(res))

    def __iand__(self, other):
        if not isinstance(other, MatchCondition):
            raise ValueError()
        func = self.func
        ofunc = other.func
        self.func = lambda res: func(res) and ofunc(res)
        return self

    def __ior__(self, other):
        if not isinstance(other, MatchCondition):
            raise ValueError()
        func = self.func
        ofunc = other.func
        self.func = lambda res: func(res) or ofunc(res)
        return self

    def __call__(self, cond) -> bool:
        return self.func(cond)

def trace_func(level, msg):
    print(f"{level} {msg}")

class GraphMatcherBase(ABC):
    MATCH_RESULT_CLASS = MatchResult

    def __init__(self, pattern, allow_reorder=False, pass_nodes=None):
        self._pattern = pattern
        self._allow_reorder = allow_reorder
        self._match_result = None
        self._where = []
        self._pass_nodes = pass_nodes

    @staticmethod
    def filter_greedy(results):
        return (
            max(result_values, key=len) for
            _, result_values in groupby(results, key=cmp_to_key(MatchResult.cmp)))

    @abstractmethod
    def _get_operations(self, graph) -> Sequence[OpWrapper]:
        pass

    def _done_yield(self):
        pass

    def _parse_match_list_to_match_result(self, match_list):
        for pattern, op, tensor in match_list:
            self._match_result.add(pattern, op, tensor)

    def match_op(self, graph, op: OpWrapper, trace=None) -> Optional[MatchResult]:
        self._match_result = self.MATCH_RESULT_CLASS()
        match_flag, match_list = self._pattern.match(
            graph, op, tensor=None, trace=trace)
        if not match_flag:
            return None
        self._parse_match_list_to_match_result(match_list)
        return self._match_result

    def match_ops(self, graph, start_at_name=None, trace=None) -> Generator[MatchResult, None, None]:
        for op in self._get_operations(graph):
            if start_at_name and op.name != start_at_name:
                continue
            match_result = self.match_op(graph, op, trace=trace)
            if match_result:
                yield match_result

    def where(self, cond: Union[MatchCondition, Callable[[MatchResult], bool]]):
        if not isinstance(cond, MatchCondition):
            cond = MatchCondition(cond)
        if self._where:
            self._where = cond and self._where
        self._where = cond
        return self

    def match_graph(self, graph, start_at_name=None, trace=None) -> Generator[MatchResult, None, None]:
        if trace is True:
            trace = trace_func
        for match_result in self.match_ops(graph, start_at_name=start_at_name, trace=trace):
            if self._where and not self._where(match_result):
                continue
            yield match_result
            self._done_yield()
