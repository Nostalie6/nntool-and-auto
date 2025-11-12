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
from typing import Sequence

import numpy as np
from nntool.expressions.symbolic.function import Function
from nntool.quantization.qtype import DTYPES

from ..basic import Add, Cast, CompoundFunction, Mul, Sub, copy_props
from ..basic_fp import Norm, Clip, LShift
from ..symbol import Constant, QuantizedConstant, Symbol, Variable, c_headers, nargs
from .q15_scale_q_rec import Q15ScaleQRec


@nargs(2)
@c_headers('"at_api.h"')
@copy_props('norm')
class MulRN(Function):
    def __init__(self, *args, norm=0, **kwargs):
        self._norm = norm
        super().__init__(*args, **kwargs)

    @property
    def norm(self):
        return self._norm

    def _impl(self, *args, **kwargs):
        factor = int(math.pow(2, self._norm - 1))
        si_args = [arg.astype(np.int16) for arg in args]
        return (np.multiply(*si_args, dtype=np.int32) + factor) >> self._norm

    def _py_expr(self, *args, **kwargs):
        factor = int(math.pow(2, self._norm - 1))
        return f'(np.multiply(({args[0]}).astype(np.int16), ({args[1]}).astype(np.int16), dtype=np.int32) + {factor})>>{self._norm}'

    def _c_expr(self, *args, **kwargs):
        return f"gap8_muluRN(({args[0]}),({args[1]}),{self._norm})"


UNSIGNED_TYPES = {
    8: np.uint8,
    16: np.uint16,
    32: np.uint32
}

SIGNED_TYPES = {
    8: np.int8,
    16: np.int16,
    32: np.int32
}


def same_zeropoint(qt0: Q15ScaleQRec, qt1: Q15ScaleQRec, qnorm):
    zp0 = int(qt0.zero_point) + (1 << (qt0.bits-1)
                                 ) if qt0.signed else int(qt0.zero_point)
    zp1 = int(qt1.zero_point) + (1 << (qt1.bits-1)
                                 ) if qt1.signed else int(qt1.zero_point)
    if qnorm > 0:
        return zp0 == (zp1 << qnorm)
    elif qnorm < 0:
        return (zp0 << -qnorm) == zp1
    else:
        return zp0 == zp1


@nargs(1)
@c_headers('"at_api.h"')
@copy_props('from_qrec', 'to_qrec', 'num_bits')
class ScaleQuantized(CompoundFunction):
    def __init__(self, *args: Sequence[Symbol], from_qrec: Q15ScaleQRec = None, to_qrec: Q15ScaleQRec = None, qrec: Q15ScaleQRec = None, num_bits=8, **kwargs):
        assert qrec is None or qrec == to_qrec
        self._from_qrec = from_qrec
        self._to_qrec = to_qrec
        self._qbias, self._qnorm = None, None
        self._num_bits = num_bits
        super().__init__(*args, qrec=self._to_qrec, **kwargs)

    @property
    def from_qrec(self):
        return self._from_qrec

    @property
    def to_qrec(self):
        return self._to_qrec

    @property
    def num_bits(self):
        return self._num_bits

    def _calc_bias(self):
        if self._qbias is None or self._qnorm is None:
            self._qbias, self._qnorm = Q15ScaleQRec.quantized_scale(
                self._from_qrec,
                self._to_qrec,
                self._num_bits)
        return self._qbias, self._qnorm

    def _resolve(self, **kwargs):
        # resolve first tries to look at reductions versus the contents
        sym = self.contents[0]

        # does nothing. return contents
        if self._from_qrec == self._to_qrec:
            return sym.resolve(**kwargs)

        # covert type change to cast
        if self._from_qrec.differs_only_in_dtype_from(self._to_qrec) and self._from_qrec.bits <= self._to_qrec.bits:
            return Cast(
                sym,
                dtype=self.to_qrec.dtype,
                qrec=self.to_qrec,
                tag=self.tag,
                comment=self.comment).resolve(**kwargs)

        # combine scalings - max mult is 8 bits so ALWAYS leave that
        if isinstance(sym, ScaleQuantized):
            return ScaleQuantized(
                sym.contents[0],
                from_qrec=sym.from_qrec,
                to_qrec=self.to_qrec,
                qrec=self.to_qrec,
                num_bits=min(self._num_bits, sym.num_bits),
                tag=self.tag,
                comment=self.comment).resolve(**kwargs)
        elif isinstance(sym, Norm): # If a norm is not there to leave 8bits for a scale then absorb that
            inner_sym = sym.contents[0]
            norm_sym = sym.contents[1]
            norm = int(norm_sym.value) if isinstance(norm_sym, QuantizedConstant) else None
            if inner_sym.qrec and norm is not None and self.from_qrec.q + norm + 8 < 31:
                return ScaleQuantized(
                    sym.contents[0],
                    from_qrec=inner_sym.qrec,
                    to_qrec=self.to_qrec,
                    qrec=self.to_qrec,
                    num_bits=8,
                    tag=self.tag,
                    comment=self.comment).resolve(**kwargs)
        elif isinstance(sym, Variable) and sym.is_external_constant:
            # Symbol is a variable connected to an external constant.
            # We honor the dtype set but can change the scale / zero point perhaps
            # TODO: If dtype is different here need to check if it can fit
            # If the incomming type is bigger or the same size we can push out this exact
            # quantization
            from_q = self.from_qrec
            to_q = self.to_qrec
            if from_q.bits >= to_q.bits:
                sym.qrec = to_q
                return sym
            elif from_q.scaledq < to_q.scaledq:
                if from_q.signed == to_q.signed and from_q.zero_point == to_q.zero_point:
                    # TODO: What if the q means that the scale does not fit?
                    sym.qrec = Q15ScaleQRec.override(from_q, scale=to_q.scale)
                    return ScaleQuantized(
                        sym,
                        from_qrec=sym.qrec,
                        to_qrec=self.to_qrec,
                        qrec=self.to_qrec,
                        num_bits=self._num_bits,
                        tag=self.tag,
                        comment=self.comment).resolve(**kwargs)
                # TODO: Get better here - could figure out more precisely if it fits
        # Now call super which will evaluate contents and pass them to _eval
        return super()._resolve(**kwargs)

    def _eval(self, *args, **kwargs):
        sym = args[0]

        from_qrec = self._from_qrec
        to_qrec = self._to_qrec

        # Check if we do nothing
        if from_qrec == to_qrec:
            return sym.resolve(**kwargs)

        if sym.is_zero(from_qrec):
            return QuantizedConstant(to_qrec.zero_point, dtype=to_qrec.dtype)

        # These are valid but hide bugs in the code below
        # if isinstance(sym, QuantizedConstant):
        #     return QuantizedConstant(
        #         to_qrec.quantize(from_qrec.dequantize(sym.value)),
        #         name = sym.name,
        #         qrec=to_qrec
        #     )

        # if isinstance(sym, Constant):
        #     return QuantizedConstant(
        #         to_qrec.quantize(sym.value),
        #         name = sym.name,
        #         qrec=to_qrec
        #     )

        from_qrec = self._from_qrec

        sym, from_qrec = self.try_rotate_zero_point(sym, from_qrec, to_qrec)

        qbias, qnorm = self._calc_bias()

        if qbias == 1: # no mulbias
            if qnorm < 0: # lshift
                # Casting immediately here to int32 is not great since it blocks zeropoint rotations in 16bit types
                # could be improved
                sym, from_qrec = self.check_int32(sym, from_qrec)
                sym, from_qrec = self.do_lshift(sym, from_qrec, qnorm * -1)
            elif qnorm > 0: # norm
                sym, from_qrec = self.do_norm(sym, from_qrec, qnorm)
            # if 0 do nothing
        elif qnorm < 0: # mulbias + lshift
            sym, from_qrec = self.check_int32(sym, from_qrec)
            sym, from_qrec = self.do_mul_bias(sym, from_qrec, qbias)
            sym, from_qrec = self.do_lshift(sym, from_qrec, qnorm * -1)
        elif qnorm > 0: # mulbias + norm
            sym, from_qrec = self.check_int32(sym, from_qrec)
            sym, from_qrec = self.do_mul_bias(sym, from_qrec, qbias)
            sym, from_qrec = self.do_norm(sym, from_qrec, qnorm)
        else: # mulbias no norm or lshift
            sym, from_qrec = self.check_int32(sym, from_qrec)
            sym, from_qrec = self.do_mul_bias(sym, from_qrec, qbias)

        # zero point adjust
        # first see if we can 'rotate' the zeropoint (i.e. overflow an unsigned type)
        sym, from_qrec = self.try_rotate_zero_point(sym, from_qrec, to_qrec)

        # if there is still a zp diff we need to cast to int32 and do a sub
        zp_diff = int(from_qrec.zero_point) - int(to_qrec.zero_point)
        if np.any(zp_diff != 0):
            sym, from_qrec = self.check_int32(sym, from_qrec)
            from_qrec = Q15ScaleQRec.override(
                from_qrec, zero_point=to_qrec.zero_point)
            sym = Sub(sym, QuantizedConstant(np.int32(zp_diff)),
                      dtype=np.int32, qrec=from_qrec)

        # if reducing bits then clip
        if to_qrec.bits < DTYPES[from_qrec.dtype][0]:
            sym = Clip(sym, clip_dtype=to_qrec.dtype, qrec=from_qrec)

        # if changing dtype then cast
        if to_qrec.dtype != from_qrec.dtype:
            from_qrec = Q15ScaleQRec.override(from_qrec, dtype=to_qrec.dtype)
            sym = Cast(sym, dtype=to_qrec.dtype, qrec=from_qrec)

        # the last symbol keeps the name and comment. tag it so a temp is created and we see the comment
        sym.name = self.name
        sym.tag = self.tag
        sym.comment = self.comment
        sym.qrec = to_qrec
        return sym.resolve(**kwargs)

    def check_int32(self, from_sym, from_qrec):
        if from_qrec.dtype != np.int32:
            from_qrec = Q15ScaleQRec.override(from_qrec, dtype=np.int32)
            from_sym = Cast(from_sym, dtype=np.int32, qrec=from_qrec)
        return from_sym, from_qrec

    def do_mul_bias(self, from_sym, from_qrec, mul_bias):
        # make room for scale if necessary
        prenorm = from_qrec.q - (31 - 8)
        if prenorm > 0:
            from_qrec = from_qrec.norm(prenorm)
            from_sym = Norm(from_sym, QuantizedConstant(prenorm), qrec=from_qrec)
        # scale
        bits = math.floor(math.log2(mul_bias))
        scale = mul_bias/math.pow(2, bits)
        from_qrec = Q15ScaleQRec.override(
            from_qrec,
            scale=from_qrec.scale/scale,
            q=from_qrec.q + bits,
            zero_point=int(from_qrec.zero_point)*mul_bias)
        from_sym = Mul(
            from_sym,
            QuantizedConstant(mul_bias, dtype=np.int32),
            dtype=np.int32,
            qrec=from_qrec
        )
        return from_sym, from_qrec

    def do_norm(self, from_sym: Symbol, from_qrec: Q15ScaleQRec, norm):
        to_qrec = from_qrec.norm(norm)
        from_sym = Norm(
            from_sym,
            QuantizedConstant(np.uint8(norm), dtype=np.uint8),
            qrec=to_qrec
        )
        return from_sym, to_qrec

    def do_lshift(self, from_sym: Symbol, from_qrec: Q15ScaleQRec, lshift):
        to_qrec = Q15ScaleQRec.override(
            from_qrec,
            q=from_qrec.q + lshift,
            zero_point=int(from_qrec.zero_point) << lshift)
        from_sym = LShift(
            from_sym,
            #pylint: disable=invalid-unary-operand-type
            QuantizedConstant(np.uint8(lshift), dtype=np.uint8),
            dtype=np.int32,
            qrec=from_qrec
        )
        return from_sym, to_qrec

    def try_rotate_zero_point(self, sym: Symbol, from_qrec: Q15ScaleQRec, to_qrec: Q15ScaleQRec):
        # scales must be the same otherwise this is not valid.
        # could add something for a qbias == 1 case
        if from_qrec.scaledq != to_qrec.scaledq:
            return sym, from_qrec

        zp_diff = int(from_qrec.zero_point) - int(to_qrec.zero_point)
        if np.any(zp_diff != 0):
            # Can we adjust zero point by overflowing an unsigned from or to dtype by 2 pow its bits-1?
            rotate_from_adjust = pow(2, from_qrec.bits - 1)
            rotate_to_adjust = pow(2, to_qrec.bits - 1)
            rotate_from = abs(zp_diff) == rotate_from_adjust
            rotate_to = abs(zp_diff) == rotate_to_adjust
            if from_qrec.bits <= to_qrec.bits and from_qrec.signed != to_qrec.signed and (rotate_from or rotate_to):
                if rotate_from:
                    rotate_dtype = UNSIGNED_TYPES[from_qrec.bits]
                    rotate_amount = pow(2, from_qrec.bits - 1)
                else:
                    rotate_dtype = UNSIGNED_TYPES[to_qrec.bits]
                    rotate_amount = pow(2, to_qrec.bits - 1)

                if from_qrec.signed:
                    sym = Cast(sym, dtype=rotate_dtype)
                sym = Add(
                    sym,
                    QuantizedConstant(
                        rotate_amount,
                        dtype=rotate_dtype)
                )
                if rotate_dtype != to_qrec.dtype:
                    # double cast is needed if outbits != inbits and unsigned to signed transition
                    # otherwise sign extension is not correct
                    # e.g. (int32)((int8)((uint8)x+128))
                    rotate_bits = DTYPES[rotate_dtype][0]
                    to_bits, to_signed = DTYPES[to_qrec.dtype]
                    if to_signed and rotate_bits != to_bits:
                        sym = Cast(
                            sym,
                            dtype=SIGNED_TYPES[rotate_bits],
                            qrec=Q15ScaleQRec.override(from_qrec, dtype=SIGNED_TYPES[rotate_bits], zero_point=to_qrec.dtype(to_qrec.zero_point))
                        )

                    sym = Cast(sym, dtype=to_qrec.dtype)
                sym.qrec = from_qrec = Q15ScaleQRec.override(
                    from_qrec,
                    dtype=to_qrec.dtype,
                    zero_point=to_qrec.dtype(to_qrec.zero_point))
        return sym, from_qrec

    def __repr__(self) -> str:
        return f"ScaleQuantized({self.contents[0]}, [{self._from_qrec}]->[{self._to_qrec}])"
