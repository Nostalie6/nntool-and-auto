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

from functools import cmp_to_key
from typing import Sequence
import numpy as np
from nntool.quantization.qtype import QType


def unique_generator(elems):
    seen = set()
    for elem in elems:
        if elem is None or elem in seen:
            continue
        seen.add(elem)
        yield elem

def precision_key(stat):
    def cmp(a, b):
        a = float(a)
        b = float(b)
        return (a > b) - (a < b)

    def cmp_func(q1: QType, q2: QType):
        if q1.is_floating:
            if q2.is_floating:
                return cmp(q1.bits, q2.bits)
            else:
                return 1  # q1 > q2
        elif q2.is_floating:
            return -1

        if stat:
            # don't let the type overflow
            q1_min_over = stat['min'] - q1.min
            q1_max_over = q1.max - stat['max']
            q2_min_over = stat['min'] - q2.min
            q2_max_over = q2.max - stat['max']

            if q1_min_over >= 0 and q1_max_over >= 0:
                # q1 doesn't overflows
                if q2_min_over >= 0 and q2_max_over >= 0:
                    # q2 doesn't overflows
                    # maximise bits
                    return cmp(np.max(q2.bits), np.max(q1.bits))
                else:
                    # q2 overflows
                    return 1
            elif q2_min_over >= 0 and q2_max_over >= 0:
                # q2 doesn't overflow
                return -1
            else:
                # minimise overflow
                return cmp(q1_min_over + q1_max_over, q2_min_over + q2_max_over)
        # No stats
        if q1.bits != q2.bits:
            return cmp(np.max(q2.bits), np.max(q1.bits))
        return cmp(np.max(q2.scale), np.max(q1.scale))
    return cmp_to_key(cmp_func)

def get_most_precise(qtypes: Sequence[QType], stat):
    # reduce to unique qtypes and sort most precise first
    sorted_qtypes = sorted(
        list(unique_generator(qtypes)),
        key=precision_key(stat), reverse=True)
    return sorted_qtypes[0]

def get_least_precise(qtypes: Sequence[QType], stat):
    # reduce to unique qtypes and sort most precise first
    sorted_qtypes = sorted(
        list(unique_generator(qtypes)),
        key=precision_key(stat), reverse=True)
    return sorted_qtypes[-1]
