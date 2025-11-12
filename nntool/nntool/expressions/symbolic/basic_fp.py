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
import math

import numpy as np

from nntool.expressions.symbolic.basic import Add, Sub

from .function import Function
from .symbol import (Constant, QuantizedConstant, c_headers, copy_props,
                     default_dtype, handles, handlesr, nargs)

LOG = logging.getLogger(__name__)


@nargs(2)
@c_headers('"at_api.h"')
@copy_props('clip_signed')
class ClipBits(Function):
    def __init__(self, *args, clip_signed=True, **kwargs):
        self._clip_signed = clip_signed
        super().__init__(*args, **kwargs)

    def calculate_shape(self):
        self._shape = self._contents[0].calculate_shape()
        return self._shape

    @property
    def clip_signed(self):
        return self._clip_signed

    def get_clip_min_max(self, bits):
        if isinstance(bits, Constant):
            bits = bits.value
        max_val = int(math.pow(2, bits))
        if self._clip_signed:
            min_val = -max_val
            max_val -= 1
        else:
            min_val = 0
            max_val -= 1
        return self.dtype(min_val), self.dtype(max_val)

    def _impl(self, *args, **kwargs):
        clip_min, clip_max = self.get_clip_min_max(args[1])
        return np.maximum(np.minimum(args[0], clip_max, dtype=self.dtype), clip_min, dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        clip_min, clip_max = self.get_clip_min_max(args[1])
        return f"np.maximum(np.minimum({args[0]}, {clip_max}), {clip_min})"

    def _c_expr(self, *args, **kwargs):
        if self._clip_signed:
            return f"gap_clip(({args[0]}), ({args[1]}))"
        return f"gap_clipu(({args[0]}), ({args[1]}))"

    def __repr__(self) -> str:
        try:
            clip_min, clip_max = self.get_clip_min_max(self.contents[1])
            return f"Clip({self.contents[0]!r}, {clip_min}, {clip_max})"
        except TypeError:
            return f"Clip({self.contents[0]!r}, {self.contents[1]!r})"


@copy_props('clip_dtype')
class Clip(ClipBits):
    def __init__(self, *args, clip_dtype=None, clip_signed=None, **kwargs):
        self._clip_dtype = clip_dtype
        clip_bits = math.ceil(math.log2(np.iinfo(clip_dtype).max))
        clip_signed = np.issubdtype(clip_dtype, np.signedinteger)
        super().__init__(args[0],
                         QuantizedConstant(np.atleast_1d(
                             clip_bits).astype(np.int8)),
                         clip_signed=clip_signed,
                         **kwargs)

    @property
    def clip_dtype(self):
        return self._clip_dtype


@nargs(2)
@c_headers('"at_api.h"')
class Norm(Function):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        x = 0

    def calculate_shape(self):
        self._shape = self._contents[0].calculate_shape()
        return self._shape

    def _impl(self, *args, **kwargs):
        dtype = self.dtype
        round_amount = np.where(args[1] == 0, 0, (dtype(
            1) << (args[1].astype(dtype) - dtype(1))))
        return (np.add(args[0], round_amount, dtype=dtype) >> args[1]).astype(dtype)

    def _py_expr(self, *args, **kwargs):
        # this is not correct since it does not take into account unsigned but not used at present
        return f"(({args[0]} + np.where({args[0]} != 0, (1 << ({args[1]}.astype(np.int32) - 1)), 0)) >> {args[0]}.astype(np.int32))"

    def _c_expr(self, *args, **kwargs):
        try:
            num = int(args[1])
            if num:
                assert num <= 31, "Numeric overflow in shift"
                if np.issubdtype(self.dtype, np.signedinteger):
                    return f"gap_roundnorm({args[0]}, {num})"
                return f"gap_roundnormu({args[0]}, {num})"
            return args[0]
        except (TypeError, ValueError):
            if np.issubdtype(self.dtype, np.signedinteger):
                return f"gap_roundnorm_reg({args[0]}, {args[1]})"
            return f"gap_roundnormu_reg({args[0]}, {args[1]})"


    def _eval(self, *args, **kwargs):
        sym = args[0]
        if isinstance(sym, Norm):
            return Norm(sym.contents[0], Add(args[1], sym.contents[1], dtype=np.int32), dtype=np.int32).resolve(**kwargs)
        if isinstance(sym, LShift):
            return Norm(sym.contents[0], Sub(args[1], sym.contents[1], dtype=np.int32), dtype=np.int32).resolve(**kwargs)
        return super()._eval(*args, **kwargs)

@nargs(2)
@handles('__lshift__')
@handlesr('__rlshift__')
@default_dtype(np.int32)
class LShift(Function):

    def _impl(self, *args, **kwargs):
        return np.left_shift(args[0], args[1], dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        return f"np.left_shift({args[0]}, {args[1]})"

    def _c_expr(self, *args, **kwargs):
        return f"({args[0]}<<{args[1]})"

    def _eval(self, *args, **kwargs):
        sym = args[0]
        # if the argument is another scalequantized do the scaling in one step
        # this should be safe as we never go much above Q15 and the scaling step
        # is also a Q15
        if isinstance(sym, LShift):
            return LShift(sym.contents[0], Add(sym.contents[1], args[1], dtype=self.dtype), dtype=self.dtype).resolve(**kwargs)
        if isinstance(sym, Norm):
            return Norm(sym.contents[0], Sub(sym.contents[1], args[1], dtype=self.dtype), dtype=self.dtype).resolve(**kwargs)
        return super()._eval(*args, **kwargs)


@nargs(2)
@handles('__rshift__')
@handlesr('__rrshift__')
@default_dtype(np.int32)
class RShift(Function):

    def _impl(self, *args, **kwargs):
        return np.right_shift(args[0], args[1], dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        return f"np.right_shift({args[0]}, {args[1]})"

    def _c_expr(self, *args, **kwargs):
        return f"({args[0]}>>{args[1]})"
