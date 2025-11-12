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

import math
import logging
from copy import deepcopy

import numpy as np

from nntool.quantization.qtype import DTYPES, QType

from ..quantization_base import QRecBase

LOG = logging.getLogger(__name__)

OUT_Q = {
    np.uint8: 8,
    np.int8: 7,
    np.uint16: 16,
    np.int16: 15,
}

SYMMETRIC_ZERO_POINT = {
    np.uint8: np.uint8(1<<7),
    np.int8: np.int8(0),
    np.uint16: np.uint16(1<<15),
    np.int16: np.int16(0),
    np.uint32: np.uint32(1<<31),
    np.int32: np.int32(0),
}

QRANGE = {
    np.uint8: (0, (1<<8) - 1),
    np.int8: (-(1<<7), (1<<7)-1),
    np.uint16: (0, (1<<16) - 1),
    np.int16: (-(1<<15), (1<<15)-1),
    np.uint32: (0, (1<<32) - 1),
    np.int32: (-(1<<31), (1<<31)-1),
}

class Q15ScaleQRec(QRecBase):
    def __init__(self, dtype: np.dtype, scale: float, q: int, min_val=None, max_val=None, zero_point=0) -> None:
        super().__init__(dtype)
        if isinstance(scale, np.ndarray):
            scale = scale.item()
        assert not math.isnan(scale)
        self._scale = scale
        self._q = q
        self._min_val = self.init_array(min_val)
        self._max_val = self.init_array(max_val)
        self._zero_point = zero_point
        self.check_valid_zero()

    def check_valid_zero(self):
        assert self.dtype, "dtype not present"
        try:
#pylint: disable=not-callable
            if int(self.dtype(self.zero_point)) != int(self.zero_point):
                LOG.warning("zero point not representable in dtype. If fake quantization is being used this can safely be ignored")
        except OverflowError:
            LOG.warning("zero point not representable in dtype. If fake quantization is being used this can safely be ignored")
            self.zero_point = 0
#pylint: disable=not-callable
        self.zero_point = self.dtype(self.zero_point)

    @property
    def scaledq(self):
        if self.q == 0:
            return self.scale
        return self.scale * math.pow(2, -self.q)

    @classmethod
    def from_qtype(cls, qtype: QType):
        # convert between external QType and internal expression QType. Why are their 2
        # - legacy issues. Should be refactored to have one.
        # Internal to expression in fixed point we monitor the Q and scale separately

        q = qtype.bits - (1 if qtype.signed else 0)
        scale = qtype.scale * pow(2, q)
        return Q15ScaleQRec(
            qtype.dtype,
            scale,
            q,
            min_val=qtype.min_val,
            max_val=qtype.max_val,
            zero_point=qtype.zero_point)

    def add_q(self, q):
        return Q15ScaleQRec.override(self, scale=self.scale/pow(2, -q), q=self.q + q)

    def norm(self, norm: int, change_scale=False) -> "Q15ScaleQRec":
        # This triggers often when fake quantization is used
        # assert self.q > norm, "normalization greater than Q"
        if self.q < norm:
            LOG.warning("norm exeeds Q in expression scale operation. If fake quantization is being used this can safely be ignored")
        scale = self.scale
        if change_scale:
            scale *= pow(2, norm)
        return Q15ScaleQRec.override(
            self,
#pylint: disable=not-callable
            zero_point=(self.zero_point + (self.dtype(1)<<(norm-1))) >> norm,
            q=self.q - norm,
            scale=scale
        )

    def get_overflow(self, min_val, max_val):
        iinfo = np.iinfo(self.dtype)
        qmin = np.round(np.power(2.0, self.q) * min_val/self.scale, 0) + self.zero_point
        qmax = np.round(np.power(2.0, self.q) * max_val/self.scale, 0) + self.zero_point
        min_overflow = iinfo.min - qmin if qmin < iinfo.min else 0
        max_overflow = qmax - iinfo.max  if qmax > iinfo.max else 0
        return max(min_overflow, max_overflow)

    def differs_only_in_dtype_from(self, other:"Q15ScaleQRec"):
        return np.allclose(self.scaledq, other.scaledq) and self.zero_point == other.zero_point and self.dtype != other.dtype

    def to_qtype(self) -> QType:
        if self._scale == 1:
            return QType(q=self.q, dtype=self.dtype, min_val=self.min_val, max_val=self.max_val)
        return QType(scale=self.scaledq, dtype=self.dtype, min_val=self.min_val, max_val=self.max_val, zero_point=self.zero_point)

    @classmethod
    def from_range_asymmetric(cls, dtype: np.dtype, q: int, min_val: float, max_val:float):
        qmin, qmax = QRANGE[dtype]
        qrange = qmax - qmin
        rrange = max_val - min_val
        scale = rrange / qrange
        zero_point_from_min = qmin - min_val / scale
        zero_point_from_max = qmax - max_val / scale

        zero_point_error_max = np.abs(
            np.abs(zero_point_from_max) - np.round(np.abs(zero_point_from_max)))
        zero_point_error_min = np.abs(
            np.abs(zero_point_from_min) - np.round(np.abs(zero_point_from_min)))
        if zero_point_error_min < zero_point_error_max:
            zero_point = zero_point_from_min
        else:
            zero_point = zero_point_from_max

        nudged_zero_point = 0
        if zero_point < qmin:
            scale = max_val / (qrange)
            nudged_zero_point = qmin
        elif zero_point > qmax:
            scale = -min_val / qrange
            nudged_zero_point = qmax
        else:
            nudged_zero_point = np.round(zero_point).astype(dtype)

        scale = np.atleast_1d(scale) * pow(2, q)
        scale[scale == 0] = 1
        return Q15ScaleQRec(dtype, scale, q, min_val, max_val, zero_point=nudged_zero_point)

    @classmethod
    def from_range(cls, dtype: np.dtype, q: int, min_val: float, max_val:float, zero_point=0):
        if zero_point is None:
            return cls.from_range_asymmetric(dtype, q, min_val, max_val)
        scale_min = abs(min_val) / pow(2, q)
        scale_max = abs(max_val) / (pow(2, q) - 1)
        if scale_min > scale_max:
            scale = np.abs(min_val)
        else:
            scale = max_val * pow(2, 7) / (pow(2, 7) - 1)
        return Q15ScaleQRec(dtype, scale, q, min_val, max_val, zero_point=zero_point)

    @classmethod
    def inherit(cls, rec, dtype: np.dtype = None, scale: float = None, q: int = None, max_val=None, min_val=None, zero_point=None):
        if rec is None:
            return cls(dtype, scale, q, max_val=max_val, min_val=min_val, zero_point=zero_point)
        if rec.q is None:
            rec.q = q
        if rec.dtype is None:
            rec.dtype = dtype
        if rec.scale is None:
            rec.scale = scale
        if rec.zero_point is None:
            rec.zero_point = zero_point
        return rec

    @classmethod
    def override(cls, rec, dtype: np.dtype = None, scale: float = None, q: int = None, zero_point=None, min_val=None, max_val=None):
        rec = deepcopy(rec)
        if q is not None:
            rec.q = q
        if dtype is not None:
            rec.dtype = dtype
        if scale is not None:
            rec.scale = scale
        if zero_point is not None:
            rec.zero_point = zero_point
        if min_val is not None:
            rec.min_val = min_val
        if max_val is not None:
            rec.max_val = max_val

        rec.check_valid_zero()

        return rec

    @classmethod
    def compute_scales(cls, scale, available_bits=None):
        fac, norm = math.frexp(scale)
        # if fac is .5 then this is just a shift
        if fac == 0.5:
            return 1, -(norm-1)
        fac = math.floor(fac * math.pow(2, available_bits) + 0.5)
        # rshift is positive
        return fac, -(norm-available_bits)

    @classmethod
    def quantized_scale(cls, from_qrec, to_qrec, bits, dtype=np.int32):
        scale = from_qrec.scaledq/to_qrec.scaledq
        return cls.compute_scales(scale, available_bits=bits)

    @staticmethod
    def quantized_scale_zeropoint(zp_in, qbias, qnorm):
        zp_in = np.int64(zp_in)
        zp_in *= qbias
        if qnorm > 0:
            zp_in = (zp_in + (1<<(qnorm - 1))) >> qnorm
        elif qnorm < 0:
            zp_in = zp_in << -qnorm
        return zp_in

    @property
    def min_val(self):
        return self._min_val

    @min_val.setter
    def min_val(self, val):
        self._min_val = val

    @property
    def max_val(self):
        return self._max_val

    @max_val.setter
    def max_val(self, val):
        self._max_val = val

    @property
    def max_abs(self):
        if any(val is None for val in (self._max_val, self._min_val)):
            return None
        return np.max(np.abs([self._max_val, self._min_val]))

    @property
    def zero_point(self):
        return self._zero_point

    @zero_point.setter
    def zero_point(self, val):
        self._zero_point = val


    @property
    def scale(self):
        return self._scale

    @scale.setter
    def scale(self, val):
        self._scale = val

    @property
    def q(self):
        return self._q

    @q.setter
    def q(self, val):
        self._q = val

    @property
    def bits(self):
        return DTYPES.get(self.dtype, (None, None))[0]

    @property
    def signed(self):
        return DTYPES.get(self.dtype, (None, None))[1]

    @property
    def symmetric(self):
        if self.signed:
            return np.all(self.zero_point == 0)
        return np.all(self.zero_point == (1<<(self.bits-1)))

    @property
    def only_positive(self):
        if self.signed:
            return np.all(self.zero_point == ((1<<(self.bits-1)*-1)))
        return np.all(self.zero_point == 0)

    def quantize(self, val):
        if np.all(val == 0):
            return val
        return (np.round(np.power(2.0, self.q) * val/self.scale, 0) + self.zero_point).astype(self.dtype)

    def quantize_and_clip(self, val):
        if np.all(val == 0):
            return val.astype(self.dtype)
        iinfo = np.iinfo(self.dtype)
        return np.clip((np.round(np.power(2.0, self.q) * val/self.scale, 0) + self.zero_point), iinfo.min, iinfo.max).astype(self.dtype)

    def quantize_py_expr(self, val):
        if np.all(val == 0):
            return f"{val}.astype(np.{self.dtype.__name__})"
        return f"np.round((np.power(2.0, {self.q}) * ({val})/{self.scale}, 0) + {self.zero_point}).astype(np.{self.dtype.__name__})"

    def quantize_and_clip_py_expr(self, val):
        if np.all(val == 0):
            return f"{val}.astype(np.{self.dtype.__name__})"
        iinfo = np.iinfo(self.dtype)
        return f"np.clip((np.round(np.power(2.0, {self.q}) * ({val})/{self.scale}, 0) + {self.zero_point}), {iinfo.min}, {iinfo.max}).astype(np.{self.dtype.__name__})"

    def quantize_c_expr(self, val):
        return "((%s)round(2^(%s) * (%s)/(%s), 0))" % (self.ctype, self.q, val, self.scale)

    def quantize_and_clip_c_expr(self, val):
        iinfo = np.iinfo(self.dtype)
        bits = math.ceil(math.log2(iinfo.max))
        return "gap_clip(((%s)round(2^(%s) * (%s)/(%s), 0)), %s)" % (self.ctype, self.q, val, self.scale, bits)

    def dequantize(self, val):
        return (val.astype(np.float32) - self.zero_point) * self.scale * math.pow(2, -self.q)

    def dequantize_py_expr(self, val):
        return "%s.astype(np.float32) * %s * math.pow(2, -%s)" % (val, self.scale, self.q)

    def dequantize_c_expr(self, val):
        return "((float)(%s))*(%s)*(2^(-%s))" % (val, self.scale, self.q)

    def __str__(self) -> str:
        return self.__repr__()

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, Q15ScaleQRec):
            return False
        return np.allclose(self.scaledq, o.scaledq) and self.dtype == o.dtype and self.zero_point == o.zero_point

    def __repr__(self) -> str:
        if self.zero_point != 0:
            return f"({self._dtype.__name__}-{int(self.zero_point)}) {self.scale:.3f} Q{self._q}"
        return f"{self._dtype.__name__} {self.scale:.3f} Q{self._q}"

    def __hash__(self) -> int:
        return (int(self.q), float(self.scale), self.dtype, int(self.zero_point)).__hash__()
