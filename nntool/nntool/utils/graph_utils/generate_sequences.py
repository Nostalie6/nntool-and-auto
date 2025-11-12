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

from functools import cmp_to_key
from operator import attrgetter
from typing import Mapping, Sequence, Callable, Tuple, MutableMapping, Generator, TypeVar
from nntool.utils.graph_utils.copy_expressions2 import TensorSlice
from itertools import groupby


def generate_sequences(
        arr: Sequence[TensorSlice],
        compute_score: Callable[[Tuple[TensorSlice], MutableMapping], bool],
        memo: MutableMapping = None) -> Generator[Tuple[TensorSlice], None, None]:
    if not arr:
        yield 0, []
    elif len(arr) == 1:
        yield 0, [(arr[0],)]
    else:
        if memo is None:
            memo = {
                "scores": {},
                "score_state": {}
            }
        for idx in range(0, len(arr)):
            start = [tuple(arr[:idx+1])]
            for _, result in generate_sequences(arr[idx+1:], compute_score, memo=memo):
                res = start + result
                score = 0
                for elem in res:
                    if elem not in memo['scores']:
                        memo['scores'][elem] = compute_score(
                            elem, memo['score_state'])
                    score += memo['scores'][elem]
                yield score, res

# Read single input in sequence
# group by strides


def is_compatible(a, b):
    if a.input_axes != b.input_axes:
        return False
    for slice_a, slice_b in zip(a.input_axes_slice, b.input_axes_slice):
        if slice_a == slice_b:
            continue
        if not slice_a.equal_bounds(slice_b):
            return False
        # must both be in the same direction
        neg_a = slice_a[2] < 0
        neg_b = slice_b[2] < 0
        if neg_a != neg_b:
            return False
        # strides must be divisible
        abs_a = abs(slice_a[2])
        abs_b = abs(slice_b[2])
        if abs_a % abs_b == 0 or abs_b % abs_a[2] == 0:
            continue
        # could accept factor here?
        return False
    return True


def compute_score_func() -> Callable[[Tuple[TensorSlice], MutableMapping], bool]:
    def compute_score(arr: Tuple[TensorSlice], memo: MutableMapping) -> bool:
        if len(arr) < 2:
            return 0
        for idx, elem in enumerate(arr):
            for other_elem in arr[idx+1:]:
                if elem not in memo or other_elem not in memo[elem]:
                    ok = is_compatible(elem, other_elem)
                    memo.setdefault(elem, {})[other_elem] = ok
                    memo.setdefault(other_elem, {})[elem] = ok
                else:
                    ok = memo[elem][other_elem]
                if not ok:
                    return -1
        return len(arr) - 1
    return compute_score


def filter_top(
        results: Sequence[TensorSlice]) -> Generator[Tuple[TensorSlice], None, None]:
    best = 0
    for score, result in sorted(results, key=lambda x: x[0], reverse=True):
        if score > best:
            best = score
        elif score < 0 or score < best:
            break
        yield result


def generate_all_groups(results: Tuple[TensorSlice]) -> Sequence[Tuple[TensorSlice]]:
    return [
        list(filter_top(generate_sequences(list(input_set), compute_score_func()))).pop(0)
        for _, output_set in groupby(results, key=attrgetter('output_name'))
        for _, input_set in groupby(output_set, key=attrgetter('input_name'))
    ]


def group_rythm(results: Sequence[Tuple[TensorSlice]]):
    pass
