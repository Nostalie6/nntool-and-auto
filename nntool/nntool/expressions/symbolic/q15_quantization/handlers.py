# Copyright (C) 2020, 2022  GreenWaves Technologies, SAS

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
from operator import itemgetter
from typing import Sequence, Tuple

import numpy as np
# pylint: disable=no-name-in-module
from bfloat16 import bfloat16

from nntool.expressions.symbolic.float_quantization.float_qrec import FloatQRec
from nntool.quantization.qtype import DTYPES, QType
from nntool.utils.exp_17_15 import exp_fp_17_15
from nntool.utils.np_erf import erf_lut
from nntool.utils.pow_sqrt import (arctan_17_15alt, logn_17_15, pow_17_15,
                                   rsqrt_16_16, sqrt_17_15, square_17_15)
from nntool.utils.sigmoid_tanh_lut import sigmoid_lut, tanh_lut
from nntool.utils.sin_cos import fpcos, fpsin

from ..basic import (Abs, Add, ATan, Cast, Cos, Div, Erf, Exp, GapAbs, GapMax,
                     GapMin, Leaky, Log, Max, Min, Mul, NoOP, Pow, PReLU,
                     RSqrt, Sigmoid, Sin, Sqrt, Square, Sub, TanH)
from ..basic_fp import Clip, ClipBits, LShift, Norm
from ..common.constants import RsqrtLUT, SigmoidLUTTable, SqrtCoeffTable, Sqrt2PowersTable, LognCoeffTable, IntegerExpLUT, FractionExpLUT, ExpCoeffLUT
from ..function import Function
from ..quantization_base import qhandler
from ..symbol import (Constant, QuantizedConstant, QuantizedValue, Rational,
                      Symbol, SymbolStats, Variable, c_headers, copy_props,
                      environment, nargs)
from .q15_scale_float import Q15ScaleFloat
from .q15_scale_q_rec import SYMMETRIC_ZERO_POINT, Q15ScaleQRec
from .q15_scaled_quantization import Q15ScaledQuantization
from .scale_quantized import SIGNED_TYPES, UNSIGNED_TYPES, ScaleQuantized


def normalise_to_q(in_sym: Symbol, in_qrec: Q15ScaleQRec, q: int):
    assert in_qrec.zero_point == 0
    in_q = in_qrec.q
    if in_q < q:
        adjust = q - in_q
        # in_qrec = in_qrec.add_q(adjust)
        in_qrec = Q15ScaleQRec.override(in_qrec, q=q, zero_point=in_qrec.zero_point<<adjust)
        in_sym = LShift(
            in_sym,
            QuantizedConstant(adjust, dtype=np.uint8),
            dtype=np.int32,
            qrec=in_qrec)
    elif in_qrec.q > q:
        adjust = in_q - q
        in_qrec = Q15ScaleQRec.override(in_qrec, q=q, zero_point=(in_qrec.zero_point+(1<<(adjust-1)))>>adjust)
        in_sym = Norm(
            in_sym, QuantizedConstant(adjust),
            dtype=np.int32,
            qrec=in_qrec)
    return in_sym, in_qrec

def normalise_to_17q15(in_sym, in_qrec):
    return normalise_to_q(in_sym, in_qrec, 15)

@qhandler("Q15Scale", Constant, Rational)
class BasicConstantQuant(Q15ScaledQuantization):

    @classmethod
    def _quantize(cls,
                  sym: Symbol, sym_ctrl:
                  SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:
        if isinstance(sym, QuantizedConstant):
            max_val = np.max(sym.value)
            min_val = np.max(sym.value)
            return (sym, Q15ScaleQRec(sym.dtype, 1, 0, min_val=min_val, max_val=max_val))
        if sym.is_zero(qrec):
            return (sym, Q15ScaleQRec(np.int32, 1, 15, min_val=0, max_val=0))
        if len(sym.value) == 1:
            is_neg = sym.value[0] < 0
            value = sym.value[0] * (-1 if is_neg else 1)
            max_val = np.max(sym.value)
            min_val = np.max(sym.value)
            return (QuantizedConstant(-1 if is_neg else 1), Q15ScaleQRec(np.int32, value, 0, min_val=min_val, max_val=max_val))
        # iinfo = np.iinfo(qdtype)
        # if np.all(sym.value == np.floor(sym.value)) and np.all(np.abs(sym.value) < iinfo.max):
        #     return (QuantizedConstant(sym.value.astype(qdtype)), Q15ScaleQRec(qdtype, 1, 0))
        max_val = sym_ctrl.get_max(sym)
        # scale constants to Q15 by default
        qdtype = qrec.dtype if qrec and qrec.dtype else np.int16
        q = cls.get_maxq_from_dtype(qdtype)
        # TODO - Use Override
        qrec = Q15ScaleQRec.inherit(
            qrec, np.int32, max_val, q, max_val=max_val, min_val=-max_val)
        return (QuantizedConstant(qrec.quantize_and_clip(sym.value)), qrec)


@qhandler("Q15Scale", Variable)
class BasicVariableQuant(Q15ScaledQuantization):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        quantize_inputs = kwargs.get('quantize_inputs', None)
        prequantized_variables = kwargs.get('prequantized_variables', {})
        qtypes = kwargs.get('qtypes', {})

        # if the symbol is in prequantized_variables it is probably
        # an output from a previous function so already has a quant record
        if sym.name in prequantized_variables:
            sym.qrec = prequantized_variables[sym.name]
            return (sym, prequantized_variables[sym.name])

        # see if an nntool quantizer qtype is available
        if not qrec and qtypes and sym.name in qtypes:
            in_range = sym_ctrl.get_range(sym)
            qtype = qtypes[sym.name]
            if in_range is None:
                if qtype.max_val is not None and qtype.min_val is None:
                    in_range = (qtype.min_val, qtype.max_val)
                else:
                    in_range = (qtype.min, qtype.max)
            osym, qrec = cls.qrec_from_qtype(sym, qtypes[sym.name], in_range)
            if qrec:
                osym.qrec = qrec
                # if isinstance(qrec, Q15ScaleQRec) and qrec.zero_point != 0:
                #     osym = Sub(Cast(osym, dtype=np.int32), QuantizedConstant(
                #         qrec.zero_point), dtype=np.int32, tag=True)
                #     qrec = Q15ScaleQRec.override(
                #         qrec, dtype=np.int32, zero_point=0)
                return (osym, qrec)

        # figure out the quantization from the maximum value recorded
        max_val = sym_ctrl.get_max(sym)
        assert max_val is not None, f"stats must be present on all variables. {sym.name} is missing."
        qdtype = qrec.dtype if qrec and qrec.dtype else np.int8
        q = cls.get_maxq_from_dtype(qdtype)
        qrec = Q15ScaleQRec.inherit(
            qrec, np.int8, max_val, q, max_val=max_val, min_val=-max_val, zero_point=0)
        # tag the variable with its quantization
        sym.qrec = qrec
        if quantize_inputs:
            return (Q15ScaleFloat(sym, to_qrec=qrec), qrec)
        return (sym, qrec)

    @classmethod
    def qrec_from_qtype(cls, sym, qtype, in_range):
        if qtype.dtype in [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32]:
            if len(qtype.scale) > 1:
                return sym, None
            qrec = Q15ScaleQRec.from_qtype(qtype)
            # max_val, min_val, bitlen = Q15ScaleQRec.dtype_zp_to_min_max(
            #     qtype.dtype, qtype.scale[0], qtype.zero_point[0])
            # qrec = Q15ScaleQRec(qtype.dtype, max_val, bitlen,
            #                     max_val=max_val, min_val=min_val,
            #                     zero_point=qtype.zero_point[0])
            sym.qrec = qrec
            return sym, qrec
        if qtype.dtype in [np.float16, bfloat16, np.float32]:
            qrec = FloatQRec(dtype=qtype.dtype)
            sym.qrec = qrec
            if qtype.dtype == np.float16:
                int_dtype = np.float32
                sym = Cast(sym, dtype=np.float32)
            else:
                int_dtype = qtype.dtype

            max_val = np.max(np.maximum(
                np.abs(in_range[0]), np.abs(in_range[1])))
            return (
                Cast(
                    Add(
                        Mul(
                            sym,
                            Constant(
                                np.atleast_1d(math.pow(2, 15) /
                                              max_val).astype(int_dtype),
                                dtype=int_dtype),
                            dtype=int_dtype),
                        Constant([0.5], dtype=int_dtype),
                        dtype=int_dtype
                    ),
                    dtype=np.int32),
                Q15ScaleQRec(np.int32, max_val, 15,
                             max_val=max_val, min_val=-max_val,
                             zero_point=0))
        raise NotImplementedError(
            "don't know how to convert input type to Q15 quantization")


@qhandler("Q15Scale", QuantizedValue)
class BasicQuantizedQ15QuantizedValue(Q15ScaledQuantization):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:
        return (sym.contents[0], sym.qrec)


@qhandler("Q15Scale", NoOP)
class BasicQuantizedQ15QuantizedNoOP(Q15ScaledQuantization):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:
        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        return NoOP(in_syms[0]), in_qrecs[0]


class BasicFunctionQuant(Q15ScaledQuantization):

    @classmethod
    def _quantize_inner(cls,
                        syms: Sequence[Symbol],
                        sym_ctrl: SymbolStats,
                        qrec: Q15ScaleQRec = None,
                        **kwargs):
        unique_contents = set(syms)
        if len(unique_contents) == len(syms):
            return zip(*[cls.quantize(sym, sym_ctrl, **kwargs)
                         for sym in syms])
        quants = {sym: cls.quantize(sym, sym_ctrl, **kwargs)
                  for sym in syms}
        return zip(*[quants[sym] for sym in syms])

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:
        raise NotImplementedError()

    @staticmethod
    def cast_symbols(in_syms, qrecs, dtype=np.int32, zero_point=0):
        # no scale change so from zp is correct
        inputs = [tuple(pair) for pair in zip(in_syms, qrecs)]
        unique_inputs = set(tuple(elem) for elem in inputs)
        if len(unique_inputs) == len(in_syms):
            return zip(*[
                (
                    ScaleQuantized(
                        sym,
                        from_qrec=qrec,
                        to_qrec=Q15ScaleQRec.override(
                            qrec, dtype=dtype, zero_point=zero_point)),
                    Q15ScaleQRec.override(
                        qrec, dtype=dtype, zero_point=zero_point)
                )
                if (qrec.dtype != dtype or
                    (zero_point is not None and np.any(qrec.zero_point != zero_point))) else (sym, qrec)
                for sym, qrec in inputs])
        unique_res = {
            (sym, qrec):
            (
                ScaleQuantized(
                    sym,
                    from_qrec=qrec,
                    to_qrec=Q15ScaleQRec.override(
                        qrec, dtype=dtype, zero_point=zero_point)),
                Q15ScaleQRec.override(qrec, dtype=dtype, zero_point=zero_point)
            )
            if (qrec.dtype != dtype or
                (zero_point is not None and np.any(qrec.zero_point != zero_point))) else (sym, qrec)
            for sym, qrec in unique_inputs}
        return zip(*[unique_res[pair] for pair in inputs])


def find_range(sym_ctrl: SymbolStats, sym: Symbol, qrecs: Sequence[Q15ScaleQRec]):
    sym_range = sym_ctrl.get_range(sym)
    if sym_range:
        return sym_range
    assert all(
        qrec.min_val is not None and qrec.max_val is not None for qrec in qrecs), 'all values must be set'
    val_range = np.array([
        sym.call_with_constants(qrecs[0].min_val, qrecs[1].min_val),
        sym.call_with_constants(qrecs[0].max_val, qrecs[1].min_val),
        sym.call_with_constants(qrecs[0].min_val, qrecs[1].max_val),
        sym.call_with_constants(qrecs[0].max_val, qrecs[1].max_val),
    ])
    return np.min(val_range), np.max(val_range)


def get_calc_qrec(scale_to, in_qrecs: Sequence[Q15ScaleQRec], out_dtype, zero_point_action, check_upscale_q=False):
    # apply scaling
    out_qrecs = [Q15ScaleQRec.override(
        in_qrec, dtype=out_dtype) for in_qrec in in_qrecs]
    not_scale_to = ~scale_to & 0x1
    if zero_point_action:
        if zero_point_action == "equalize":
            to_zero = in_qrecs[scale_to].zero_point
        elif zero_point_action == "symmetric":
            to_zero = SYMMETRIC_ZERO_POINT[in_qrecs[scale_to].dtype]
            if in_qrecs[scale_to].zero_point != to_zero:
                out_qrecs[scale_to] = Q15ScaleQRec.override(
                    out_qrecs[scale_to], zero_point=to_zero)
        else:
            raise ValueError("unknown zero point action")
        out_qrecs[not_scale_to] = Q15ScaleQRec.override(
            out_qrecs[scale_to], zero_point=to_zero)
    else:
        qbias, qnorm = Q15ScaleQRec.quantized_scale(
            in_qrecs[not_scale_to], in_qrecs[scale_to], 8)
        # express the old zero point in the new scale
        not_to_zero = out_dtype(
            Q15ScaleQRec.quantized_scale_zeropoint(in_qrecs[not_scale_to].zero_point, qbias, qnorm))
        out_qrecs[not_scale_to] = Q15ScaleQRec.override(
            out_qrecs[scale_to], zero_point=not_to_zero)

    if check_upscale_q:
        add_q = math.ceil(math.log2(in_qrecs[not_scale_to].scaledq/in_qrecs[scale_to].scaledq))
        out_qrecs = [qrec.add_q(add_q) for qrec in out_qrecs]
    return out_qrecs


def apply_scale_to(sym, out_qrecs, in_syms, in_qrecs, zero_point_action):
    return tuple([
        ScaleQuantized(
            in_sym,
            from_qrec=in_qrec,
            to_qrec=out_qrec,
            tag=True,
            comment=(f"{sym.name} scale arg {in_idx} ("
                     f"{zero_point_action or 'no'} zp adj)"
                     f" - {in_qrec} -> {out_qrec}"))
        if in_qrecs != out_qrec else in_sym
        for in_idx, (in_sym, in_qrec, out_qrec)
        in enumerate(zip(in_syms, in_qrecs, out_qrecs))
    ]), out_qrecs


def apply_scale(sym, scale_to, in_syms, in_qrecs, out_dtype, zero_point_action):
    if in_qrecs[scale_to].dtype != out_dtype:
        in_syms, in_qrecs = zip(*[
            (in_sym, in_qrec) if in_idx != scale_to else (
                Cast(
                    in_sym,
                    dtype=out_dtype,
                    qrec=in_qrec.override(in_qrec, dtype=out_dtype)),
                in_qrec.override(in_qrec, dtype=out_dtype))
            for in_idx, (in_sym, in_qrec) in enumerate(zip(in_syms, in_qrecs))
        ])
    # apply scaling
    not_scale_to = ~scale_to & 0x1
    apply_scale_on = [not_scale_to]
    if zero_point_action:
        if zero_point_action == "equalize":
            to_zero = in_qrecs[scale_to].zero_point
        elif zero_point_action == "symmetric":
            if SYMMETRIC_ZERO_POINT[in_qrecs[scale_to].dtype] != in_qrecs[scale_to].zero_point:
                apply_scale_on = [scale_to, not_scale_to]
            to_zero = SYMMETRIC_ZERO_POINT[in_qrecs[scale_to].dtype]
        else:
            raise ValueError("unknown zero point action")
    else:
        qbias, qnorm = Q15ScaleQRec.quantized_scale(
            in_qrecs[not_scale_to], in_qrecs[scale_to], 8)
        # express the old zero point in the new scale
        to_zero = in_qrecs[scale_to].dtype(
            Q15ScaleQRec.quantized_scale_zeropoint(in_qrecs[not_scale_to].zero_point, qbias, qnorm))

    to_qrec = Q15ScaleQRec.override(in_qrecs[scale_to], zero_point=to_zero)
    in_syms, in_qrecs = zip(*[
        (
            ScaleQuantized(
                in_sym,
                from_qrec=in_qrec,
                to_qrec=to_qrec,
                tag=True,
                comment=(f"{sym.name} scale arg {in_idx} ("
                         f"{zero_point_action or 'no'} zp adj)"
                         f" - {in_qrecs[in_idx]} -> {to_qrec}")),
            to_qrec)
        if in_idx in apply_scale_on else (in_sym, in_qrec)
        for in_idx, (in_sym, in_qrec) in enumerate(zip(in_syms, in_qrecs))
    ])
    return in_syms, in_qrecs, in_qrecs[scale_to]


def set_dtype_to(in_syms: Sequence[Symbol], in_qrecs: Sequence[Q15ScaleQRec], dtype_to=np.int32):
    if dtype_to is not None:
        change_dtype = [in_qrec.dtype != dtype_to for in_qrec in in_qrecs]
        in_qrecs = [Q15ScaleQRec.override(in_qrec, dtype=dtype_to) if change else in_qrec
                    for change, in_qrec in zip(change_dtype, in_qrecs)]
        in_syms = [Cast(in_sym, dtype=dtype_to, qrec=in_qrec) if change else in_sym
                   for change, in_sym, in_qrec in zip(change_dtype, in_syms, in_qrecs)]
    return in_syms, in_qrecs


def largest_dtype_idx(in_qrecs):
    sizes = set((idx, qrec.bits) for idx, qrec in enumerate(in_qrecs))
    if len(sizes) < 2:
        return None
    return max(sizes, key=itemgetter(1))[0]


def unsigned_to_signed(sym, qrec):
    adjust = 1 << (qrec.bits - 1)
    from_cast_dtype = UNSIGNED_TYPES[qrec.bits]
    to_cast_dtype = SIGNED_TYPES[qrec.bits]
    sym = Cast(Add(Cast(sym, dtype=from_cast_dtype), QuantizedConstant(
        adjust, dtype=from_cast_dtype), dtype=from_cast_dtype), dtype=to_cast_dtype)
    qrec = Q15ScaleQRec.override(
        qrec, dtype=to_cast_dtype, zero_point=SYMMETRIC_ZERO_POINT[to_cast_dtype])
    return sym, qrec

def equalize(sym: Symbol, in_syms: Sequence[Symbol], in_qrecs: Sequence[Q15ScaleQRec], min_val, max_val, equalize_zero_point=None, dtype_to=np.int32):
    if in_qrecs[0] == in_qrecs[1]:
        in_syms, in_qrecs = set_dtype_to(in_syms, in_qrecs, dtype_to=dtype_to)
        return in_syms, in_qrecs, in_qrecs[0]

    # equalize quantization of incoming arguments
    constant_in = None
    if in_syms[0].is_int_ext_constant and not in_syms[1].is_int_ext_constant:
        constant_in = 0
    elif in_syms[1].is_int_ext_constant and not in_syms[0].is_int_ext_constant:
        constant_in = 1

    calc_qrecs = None
    # internal or external constants
    check_upscale_q = False
    if constant_in is not None:
        scale_to = ~constant_in & 0x1
        if dtype_to is None:
            dtype_idx = largest_dtype_idx(in_qrecs)
            dtype_to = in_qrecs[scale_to if dtype_idx is None else dtype_idx].dtype
        final_ezp = "equalize"
        calc_qrecs = get_calc_qrec(
            scale_to, in_qrecs, out_dtype=dtype_to, zero_point_action=final_ezp)
        if isinstance(in_syms[constant_in], QuantizedConstant):
            const_max_val = const_min_val = in_qrecs[constant_in].dequantize(in_syms[constant_in].value)
        elif isinstance(in_syms[constant_in], Constant):
            const_max_val = const_min_val = in_syms[constant_in].value
        elif isinstance(in_syms[constant_in], Variable):
            const_max_val = in_qrecs[constant_in].max_val
            const_min_val = in_qrecs[constant_in].min_val
        max_val = max(const_max_val, max_val)
        min_val = min(const_min_val, min_val)
    # scales differ
    elif in_qrecs[0].scaledq != in_qrecs[1].scaledq:
        if dtype_to is None:
            dtype_to = np.int32
        if all(q.max_val is not None and q.min_val is not None for q in in_qrecs):
            max_val = max(max_val, in_qrecs[0].max_val, in_qrecs[1].max_val)
            min_val = min(min_val, in_qrecs[0].min_val, in_qrecs[1].min_val)
            if in_qrecs[0].scaledq > in_qrecs[1].scaledq:  # increase precision of 0
                add_q = math.ceil(math.log2(in_qrecs[0].scaledq/in_qrecs[1].scaledq))
                if in_qrecs[1].q + add_q < 22:
                    scale_to = 1
                    check_upscale_q = True
                else:
                    scale_to = 0
            else:
                add_q = math.ceil(math.log2(in_qrecs[1].scaledq/in_qrecs[0].scaledq))
                if in_qrecs[0].q + add_q < 22:
                    scale_to = 0
                    check_upscale_q = True
                else:
                    scale_to = 1
        else:
            if in_qrecs[0].scaledq < in_qrecs[1].scaledq:  # reduce precision of 0
                scale_to = 1
            else:
                scale_to = 0
        final_ezp = equalize_zero_point
        calc_qrecs = get_calc_qrec(
            scale_to, in_qrecs, out_dtype=dtype_to, zero_point_action=final_ezp, check_upscale_q=check_upscale_q)

    if calc_qrecs:
        # check overflow swap
        if calc_qrecs[scale_to].get_overflow(min_val, max_val):
            final_ezp = equalize_zero_point
            scale_to = ~scale_to & 0x1
            if scale_to == constant_in:
                calc_qrecs = [Q15ScaleQRec.from_range(
                    np.int32, 15, min_val, max_val)] * 2
            else:
                calc_qrecs = get_calc_qrec(
                    scale_to, in_qrecs, out_dtype=dtype_to, zero_point_action=equalize_zero_point)
                # check overflow scale both
                if calc_qrecs[scale_to].get_overflow(min_val, max_val):
                    calc_qrecs = [Q15ScaleQRec.from_range(
                        np.int32, 15, min_val, max_val)] * 2
        in_syms, in_qrecs = apply_scale_to(
            sym, calc_qrecs, in_syms, in_qrecs, final_ezp)
        return in_syms, in_qrecs, in_qrecs[scale_to]

    if in_qrecs[0].zero_point != in_qrecs[1].zero_point and equalize_zero_point:
        # handle unsigned conversion special case
        if DTYPES[in_qrecs[0].dtype][1] != DTYPES[in_qrecs[1].dtype][1] and all(SYMMETRIC_ZERO_POINT[in_q.dtype] == in_q.zero_point for in_q in in_qrecs):
            if not DTYPES[in_qrecs[0].dtype][1]:
                in_syms, in_qrecs = zip(unsigned_to_signed(
                    in_syms[0], in_qrecs[0]), (in_syms[1], in_qrecs[1]))
            else:
                in_syms, in_qrecs = zip(
                    (in_syms[0], in_qrecs[0]), unsigned_to_signed(in_syms[1], in_qrecs[1]))
            if dtype_to is not None:
                in_syms, in_qrecs = set_dtype_to(
                    in_syms, in_qrecs, dtype_to=dtype_to)
            return in_syms, in_qrecs, in_qrecs[0]

        if dtype_to is None:
            dtype_to = np.int32
        in_syms, in_qrecs = set_dtype_to(in_syms, in_qrecs, dtype_to=dtype_to)
        zero_of = 1 if abs(in_qrecs[1].zero_point) < abs(
            in_qrecs[0].zero_point) else 0
        zero_diff = in_qrecs[zero_of].zero_point - \
            in_qrecs[~zero_of & 0x1].zero_point
        in_syms, in_qrecs = zip(*[
            (in_sym, in_qrec) if zero_of == idx else (
                Add(in_sym, QuantizedConstant(
                    zero_diff, dtype=dtype_to), dtype=dtype_to,
                    qrec=Q15ScaleQRec.override(in_qrec, zero_point=in_qrecs[zero_of].zero_point)),
                Q15ScaleQRec.override(in_qrec, zero_point=in_qrecs[zero_of].zero_point))
            for idx, (in_sym, in_qrec) in enumerate(zip(in_syms, in_qrecs))])
        return in_syms, in_qrecs, in_qrecs[zero_of]

    if in_qrecs[0].dtype != in_qrecs[1].dtype:
        if dtype_to is None:
            dtype_to = in_qrecs[1].dtype if in_qrecs[1].bits > in_qrecs[0].bits else in_qrecs[0].dtype
        in_syms, in_qrecs = set_dtype_to(in_syms, in_qrecs, dtype_to=dtype_to)

    return in_syms, in_qrecs, (in_qrecs[0] if in_qrecs[0] == in_qrecs[1] else None)


def scale_output(sym, out_sym: Symbol, calc_qrec: Q15ScaleQRec, min_val, max_val, **kwargs):
    # if out_qrec.q > 22:  # 31 - 8 - 1
    #     norm = out_qrec.q - 22
    #     out_qrec = out_qrec.norm(norm)
    #     out_sym = Norm(
    #         out_sym,
    #         QuantizedConstant(norm, dtype=np.int32),
    #         tag=True,
    #         dtype=np.int32,
    #         qrec=out_qrec,
    #         comment=f'{sym.name} normalize to give space for scaling - round and norm {norm} bits')
    # return out_sym, out_qrec

    iinfo = np.iinfo(calc_qrec.dtype)
    if calc_qrec.quantize(min_val) < iinfo.min or calc_qrec.quantize(max_val) > iinfo.max:
        log_scale = np.log2(calc_qrec.scale)
        # check if our scale is a power of 2
        if log_scale == np.abs(log_scale) and not kwargs['opts'].get('allow_asymmetric_out'):
            # we just need to norm with one extra bit for overflow
            norm = int(log_scale+1)
            out_qrec = Q15ScaleQRec.override(calc_qrec, q=calc_qrec.q-norm)
            out_sym = Norm(
                out_sym,
                QuantizedConstant(norm),
                tag=True,
                dtype=np.int32,
                qrec=out_qrec,
                comment=f'{sym.name} norm pow2 result {norm}')
        else:
            # scale is not a power of 2 so we need to do a proper scaling
            out_qrec = Q15ScaleQRec.from_range(
                np.int32, 15, min_val, max_val, zero_point=None if kwargs['opts'].get('allow_asymmetric_out') else 0)
            out_sym = ScaleQuantized(
                out_sym,
                from_qrec=calc_qrec,
                to_qrec=out_qrec,
                tag=True,
                comment=f'{sym.name} scale result to output - {calc_qrec} -> {out_qrec}')
    else:
        out_qrec = calc_qrec
    return out_sym, out_qrec


@qhandler("Q15Scale", Add, Sub)
class BasicEqualizeAddSubQ15Quant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:
        sym_cls = sym.__class__

        in_syms, in_qrecs = cls._quantize_inner(
            sym.contents, sym_ctrl, qrec, **kwargs)

        min_val, max_val = find_range(sym_ctrl, sym, in_qrecs)

        # in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        # scale to the larger Q but not more than Q15

        # TODO - if one of the input is zero you might want to remove part of the graph 
        #        (not working properly at the moment)
        # if in_syms[0].is_zero(in_qrecs[0]):
        #     return in_syms[1], in_qrecs[1]
        # if in_syms[1].is_zero(in_qrecs[1]):
        #     return in_syms[0], in_qrecs[0]

        # equalization = False if kwargs['opts'].get(
        #     'allow_asymmetric_out') else "symmetric"
        in_eq_syms, in_eq_qrecs, out_qrec = equalize(
            sym, in_syms, in_qrecs, min_val, max_val, equalize_zero_point=False, dtype_to=np.int32)
        if not out_qrec:
            out_qrec = in_eq_qrecs[0]

        new_zp = np.int32(sum([in_eq_qrec.zero_point for in_eq_qrec in in_eq_qrecs]))

        # if kwargs['opts'].get('allow_asymmetric_out'):
        #     new_zp = np.int32(sum([in_eq_qrec.zero_point for in_eq_qrec in in_eq_qrecs]))
        # else:
        #     new_zp = out_qrec.zero_point

        out_qrec = Q15ScaleQRec.override(
            out_qrec, q=out_qrec.q + 1, min_val=min_val, max_val=max_val, zero_point=new_zp, scale=out_qrec.scale * 2.0)
        out_sym = sym_cls(*in_eq_syms, dtype=np.int32, qrec=out_qrec)


        out_sym, out_qrec = scale_output(
            sym, out_sym, out_qrec, min_val, max_val, **kwargs)

        return out_sym, out_qrec


@qhandler("Q15Scale", Min, Max)
class BasicEqualizeMinMaxQ15Quant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:
        if sym.__class__ == Min:
            sym_cls = GapMin
        elif sym.__class__ == Max:
            sym_cls = GapMax

        # TODO: FIXME - constant is not quantized in range that can represent it
        in_syms, in_qrecs = cls._quantize_inner(
            sym.contents, sym_ctrl, qrec, **kwargs)
        in_ranges = [(in_q.min_val, in_q.max_val)
                     for in_q in in_qrecs if in_q.max_val is not None]
        in_ranges.append(find_range(sym_ctrl, sym, in_qrecs))
        mins_maxes = tuple(zip(*in_ranges))
        min_val, max_val = min(mins_maxes[0]), max(mins_maxes[1])

        in_eq_syms, in_eq_qrecs, calc_qrec = equalize(
            sym, in_syms, in_qrecs, min_val, max_val, equalize_zero_point="equalize", dtype_to=None)

        if in_ranges:
            calc_qrec = Q15ScaleQRec.override(
                calc_qrec, min_val=min_val, max_val=max_val)

        out_sym = sym_cls(*in_eq_syms, dtype=np.int32, qrec=calc_qrec)

        # out_sym, out_qrec = scale_output(
        #     sym, out_sym, calc_qrec, min_val, max_val, **kwargs)

        return out_sym, calc_qrec

@qhandler("Q15Scale", Mul)
class BasicMulQ15Quant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        sym_cls = sym.__class__

        in_syms, in_qrecs = cls._quantize_inner(
            sym.contents, sym_ctrl, qrec, **kwargs)

        # Leave optimisation to the compiler
        # eliminate multiply by zero
        # if any(in_sym.is_zero(in_qrec) for in_sym, in_qrec in zip(in_syms, in_qrecs)):
        #     return (QuantizedConstant(0), Q15ScaleQRec(np.int32, 1, 15))

        # TODO - This caused regression issues that I did not have time to track down
        # # eliminate multiply by one
        # sym_is_one = [idx for idx, sym in enumerate(in_syms) if sym.is_one]
        # if sym_is_one:
        #     idx = sym_is_one[0] if len(sym_is_one) == 1 else 1
        #     idx = 0 if idx == 1 else 1
        #     return (in_syms[idx], in_qrecs[idx])
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        prod_q = in_qrecs[0].q + in_qrecs[1].q
        need = prod_q - 30
        if need > 0:  # need bits for normalization
            norms = [0, 0]
            if in_qrecs[0].q > in_qrecs[1].q:
                norms[0] = min(in_qrecs[0].q - in_qrecs[1].q, need)
                need -= norms[0]
            elif in_qrecs[0].q < in_qrecs[1].q:
                norms[1] = min(in_qrecs[1].q - in_qrecs[0].q, need)
                need -= norms[1]
            if need:
                div_needs = [need//2] * 2
                div_needs[0] += 1 if need%2 else 0
                for idx, (norm, div_need, in_qrec) in list(enumerate(zip(norms, div_needs, in_qrecs))):
                    adjust_by = min(div_need, in_qrec.q - norm)
                    norms[idx] += adjust_by
                    need -= adjust_by
                assert not need

            in_qrecs = tuple(Q15ScaleQRec.norm(in_qrec, norm) if norm > 0 else in_qrec
                             for in_qrec, norm in zip(in_qrecs, norms))

            in_syms = tuple(
                Norm(
                    in_sym,
                    QuantizedConstant(norm),
                    dtype=np.int32,
                    qrec=in_qrec,
                    tag=True,
                    comment=f'normalize input to {in_qrec}'
                ) for in_sym, norm, in_qrec in zip(in_syms, norms, in_qrecs)
            )

        prod_q = in_qrecs[0].q + in_qrecs[1].q
        prod_scale = in_qrecs[0].scale * in_qrecs[1].scale

        min_val, max_val = find_range(sym_ctrl, sym, in_qrecs)
        out_qrec = Q15ScaleQRec(
            np.int32, prod_scale, prod_q, max_val=max_val, min_val=min_val)

        out_sym = sym_cls(*in_syms, dtype=np.int32, qrec=out_qrec)

        if out_qrec.q > 15:
            norm = out_qrec.q - 15
            out_qrec = out_qrec.norm(norm)
            out_sym = Norm(
                out_sym,
                QuantizedConstant(norm),
                qrec=out_qrec
            )

        # out_sym, out_qrec = scale_output(
        #     sym, out_sym, calc_qrec, min_val, max_val, **kwargs)

        return out_sym, out_qrec


@qhandler("Q15Scale", Div)
class BasicDivQ15Quant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])

        if isinstance(in_syms[1], Constant) and np.prod(in_syms[1].shape) == 1:
            value = 1 / in_qrecs[1].dequantize(in_syms[1].value)
            # wrap the incoming value in a QuantizedValue object so that it will
            # return the current quantization
            return BasicMulQ15Quant.quantize(
                Mul(
                    QuantizedValue(
                        in_syms[0], qrec=in_qrecs[0], name=in_syms[0].name),
                    Constant(
                        value, name=in_syms[1].name, shape=in_syms[1].shape),
                    name=sym.name,
                    dtype=np.int32),
                sym_ctrl)

        # LHS and RHS must be Q15 maximum
        # Then move both to the highest Q and shift lhs by that Q
        (lhs, rhs), (lhs_qrec, rhs_qrec) = cls.cast_symbols(in_syms, in_qrecs)
        lhs_adjust = 15 - lhs_qrec.q if lhs_qrec.q > 15 else 0
        rhs_adjust = 15 - rhs_qrec.q if rhs_qrec.q > 15 else 0

        if (lhs_qrec.q + lhs_adjust) < (rhs_qrec.q + rhs_adjust):
            lhs_adjust += (rhs_qrec.q + rhs_adjust) - (lhs_qrec.q + lhs_adjust)
        elif (lhs_qrec.q + lhs_adjust) > (rhs_qrec.q + rhs_adjust):
            rhs_adjust += (lhs_qrec.q + lhs_adjust) - (rhs_qrec.q + rhs_adjust)

        res_q = (lhs_qrec.q + lhs_adjust)
        lhs_adjust += res_q

        if lhs_adjust < 0:
            lhs = Norm(lhs, QuantizedConstant(-lhs_adjust), dtype=np.int32)
        elif lhs_adjust > 0:
            lhs = LShift(lhs, QuantizedConstant(lhs_adjust), dtype=np.int32)
        if rhs_adjust < 0:
            rhs = Norm(rhs, QuantizedConstant(-rhs_adjust), dtype=np.int32)
        elif rhs_adjust > 0:
            rhs = LShift(rhs, QuantizedConstant(rhs_adjust), dtype=np.int32)

        prod_scale = in_qrecs[0].scale / in_qrecs[1].scale
        min_val, max_val = find_range(sym_ctrl, sym, in_qrecs)

        calc_qrec = Q15ScaleQRec(
            np.int32, prod_scale, res_q, max_val=max_val, min_val=min_val)
        # No scaling necessary because the scale will be correct and the q must be 15 or less
        return (Div(lhs, rhs, is_floor=True), calc_qrec)


@nargs(3)
@c_headers('"DspLib.h"')
@environment({
    'sqrt_17_15': sqrt_17_15,
})
class Sqrt1715(Function):

    def _impl(self, *args, **kwargs):
        return sqrt_17_15(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return f"sqrt_17_15(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        return f"sqrt_17_15_lut({args[0]}, {args[1]}, {args[2]})"


@qhandler("Q15Scale", Sqrt)
class BasicQ17Q15SqrtQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        in_qrec = in_qrecs[0]
        in_sym = in_syms[0]
        in_sym, in_qrec = normalise_to_17q15(in_sym, in_qrec)
        new_scale = np.sqrt(in_qrec.scale)

        out_qrec = Q15ScaleQRec(np.int32, new_scale, 15)
        return (Cast(Sqrt1715(in_sym, SqrtCoeffTable(), Sqrt2PowersTable(), dtype=np.uint32), dtype=np.int32, tag=True), out_qrec)


@nargs(2)
@c_headers('"DspLib.h"')
@environment({
    'rsqrt_16_16': rsqrt_16_16,
})
class RSqrt1616(Function):

    def _impl(self, *args, **kwargs):
        return rsqrt_16_16(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return f"rsqrt_16_16(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        return f"rsqrt_16_16_lut({args[0]}, {args[1]})"


@qhandler("Q15Scale", RSqrt)
class BasicQ16Q16RSqrtQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        in_qrec = in_qrecs[0]
        # normalize scale to Q16
        old_scale = in_qrec.scale
        old_scale *= pow(2, 16 - in_qrec.q)
        # calculate new scale
        new_scale = 1/np.sqrt(old_scale)
        # new scale may be very small versus max value - normalise back
        norm = np.log2(sym_ctrl.stats[sym.name]['max']/new_scale)
        if norm > 0:
            norm = int(np.ceil(norm))
            new_scale *= np.power(2, norm)
            # add 1 since output is in Q16 and we want to get back to Q15
            norm = norm + 1
        else:
            norm = 1
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        in_sym = in_syms[0]

        out_qrec = Q15ScaleQRec(np.int32, new_scale, 15)
        return (Cast(Norm(RSqrt1616(in_sym, RsqrtLUT(), dtype=np.uint32), QuantizedConstant(norm), dtype=np.uint32), dtype=np.int32, tag=True), out_qrec)


@nargs(2)
@environment({
    'logn_17_15': logn_17_15,
})
@c_headers('"DspLib.h"')
class Log1715(Function):

    def _impl(self, *args, **kwargs):
        return logn_17_15(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return f"logn_17_15(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        return f"logn_17_15_lut({args[0]}, {args[1]})"


@qhandler("Q15Scale", Log)
class BasicQ17Q15LogQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)

        max_val = sym_ctrl.get_max(sym)

        in_sym, in_qrec = normalise_to_17q15(in_syms[0], in_qrecs[0])
        log_off = np.log(in_qrec.scale)

        # log(Qx * scale) = log(Qx) + log(scale)
        out_qrec = Q15ScaleQRec(np.int32, max_val, 15)
        calc_qrec = Q15ScaleQRec(np.int32, 1, 15)
        qlog_off = calc_qrec.quantize_and_clip(log_off)
        # logn_17_15(1) is -340695 which uses 19 bits. The offset is added before scaling so calculate
        # the number of bits at minimum left after the addition and fit the scaling in that
        max_bits = math.ceil(math.log2(math.fabs(-340695 + qlog_off))) + 2

        out_sym = Log1715(in_sym, LognCoeffTable(), dtype=np.int32, qrec=calc_qrec)
        out_sym = Add(out_sym, QuantizedConstant(qlog_off, dtype=np.int32), qrec=calc_qrec)
        out_sym = ScaleQuantized(out_sym, from_qrec=calc_qrec, to_qrec=out_qrec, num_bits=31-max_bits, tag=True)

        return out_sym, out_qrec

@nargs(6)
@environment({
    'pow_17_15': pow_17_15,
})
@c_headers('"DspLib.h"')
class Pow1715(Function):

    def _impl(self, *args, **kwargs):
        return pow_17_15(np.array(args[0]), np.array(args[1]))

    def _py_expr(self, *args, **kwargs):
        return f"pow_17_15(np.array({args[0]}), np.array({args[1]}))"

    def _c_expr(self, *args, **kwargs):
        return f"pow_17_15_lut({args[0]}, {args[1]}, {args[2]}, {args[3]}, {args[4]}, {args[5]})"


@nargs(1)
@environment({
    'square_17_15': square_17_15,
})
@c_headers('"DspLib.h"')
class Square1715(Function):

    def _impl(self, *args, **kwargs):
        return square_17_15(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "square_17_15(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return "square_17_15(%s)" % (args[0],)


@qhandler("Q15Scale", Square)
class BasicMulQ15Square(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        in_syms, in_qrecs = cls.cast_symbols(in_syms[:1:], in_qrecs[:1:])
        in_sym, in_qrec = in_syms[0], in_qrecs[0]

        in_sym, in_qrec = normalise_to_17q15(in_sym, in_qrec)
        out_qrec = Q15ScaleQRec.override(in_qrec, scale=pow(in_qrec.scale, 2))

        return Square1715(in_sym, qrec=out_qrec, tag=True), out_qrec


@qhandler("Q15Scale", Pow)
class BasicQ17Q15PowQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        rhs = in_syms[1].resolve()
        if not isinstance(rhs, Constant):
            raise NotImplementedError(
                "power is currently only supported with fractional constants, 2, 1, & 0")

        val = np.round(in_qrecs[1].dequantize(rhs.value), decimals=4)
        lhs, lhs_qrec = cls.cast_symbols(in_syms[:1:], in_qrecs[:1:])
        lhs, lhs_qrec = lhs[0], lhs_qrec[0]


        lhs, lhs_qrec = normalise_to_17q15(lhs, lhs_qrec)

        if val == 2:
            out_scale = np.power(lhs_qrec.scale, 2)
            out_qrec = Q15ScaleQRec(np.int32, out_scale, 15)
            return Square1715(lhs, qrec=out_qrec, tag=True), out_qrec
        if val == -2:
            out_scale = 1/np.power(lhs_qrec.scale, 2)
            out_qrec = Q15ScaleQRec(np.int32, out_scale, 15)
            return Div(QuantizedConstant(1 << 30), Square1715(lhs, qrec=out_qrec)), out_qrec
        if val == 1:
            out_qrec = Q15ScaleQRec(np.int32, lhs_qrec.scale, 15)
            return (lhs, out_qrec)
        if val == 0:
            out_qrec = Q15ScaleQRec(np.int32, 1, 0)
            return (QuantizedConstant(1), out_qrec)
        if val > 0 and val < 1:
            out_scale = np.power(lhs_qrec.scale, val).item()
            out_qrec = Q15ScaleQRec(np.uint32, out_scale, 15)
            qval = int(math.floor(val * math.pow(2, 15) + 0.5))
            lhs = Pow1715(lhs, QuantizedConstant(qval), LognCoeffTable(), IntegerExpLUT(), FractionExpLUT(), ExpCoeffLUT(), qrec=out_qrec)
            out_qrec = Q15ScaleQRec.override(out_qrec, dtype=np.int32)
            return (
                Cast(lhs,
                    dtype=np.int32,
                    qrec=out_qrec,
                    comment=f'{sym.name} POW on scale {lhs_qrec.scale:.3f} -> {out_scale:.3f}',
                    tag=True),
                out_qrec)
        raise NotImplementedError(
            "power is currently only supported with fractional constants, 2, 1, & 0")


@nargs(4)
@environment({
    'exp_fp_17_15': exp_fp_17_15,
})
@c_headers('"DspLib.h"')
class Exp1715(Function):

    def _impl(self, *args, **kwargs):
        return exp_fp_17_15(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return f"exp_fp_17_15(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        return f"exp_17_15_lut({args[0]}, {args[1]}, {args[2]}, {args[3]})"


@qhandler("Q15Scale", Exp)
class BasicQ17Q15ExpQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])

        # e^xy = e^x^y so have to be in scale 1
        calc_qrec = Q15ScaleQRec(np.int32, 1, 15)
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        arg = ScaleQuantized(
            in_syms[0], from_qrec=in_qrecs[0], to_qrec=calc_qrec)
        max_val = sym_ctrl.get_max(sym)
        out_qrec = Q15ScaleQRec(np.int32, max_val, 15)

        return (ScaleQuantized(Cast(Exp1715(arg, IntegerExpLUT(), FractionExpLUT(), ExpCoeffLUT(), dtype=np.uint32), dtype=np.int32),
                               from_qrec=calc_qrec,
                               to_qrec=out_qrec, tag=True),
                out_qrec)


@nargs(1)
@environment({
    'arctan_17_15alt': arctan_17_15alt,
})
@c_headers('"DspLib.h"')
class Arctan1715(Function):

    def _impl(self, *args, **kwargs):
        return arctan_17_15alt(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "arctan_17_15alt(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return "arctan_17_15(%s)" % (args[0],)


@qhandler("Q15Scale", ATan)
class BasicQ17Q15ArctanQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])

        calc_qrec = Q15ScaleQRec(np.int32, 1, 15)
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        lhs = ScaleQuantized(
            in_syms[0], from_qrec=in_qrecs[0], to_qrec=calc_qrec)
        return (Arctan1715(lhs, tag=True), calc_qrec)


@nargs(1)
@environment({
    'fpcos': fpcos,
})
@c_headers('"DspLib.h"')
class Cos_Q15(Function):

    def _impl(self, *args, **kwargs):
        return fpcos(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "fpcos(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return "fpcos(%s)" % (args[0],)


@nargs(1)
@environment({
    'fpsin': fpsin,
})
@c_headers('"DspLib.h"')
class Sin_Q15(Function):

    def _impl(self, *args, **kwargs):
        return fpsin(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "fpsin(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return "fpsin(%s)" % (args[0],)


@qhandler("Q15Scale", Cos, Sin)
class BasicQ15_Q4_12SinCosQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        # scale to Q15 * 2 * pi and clip to -/+ short int
        calc_qrec = Q15ScaleQRec(np.int32, 2 * math.pi, 15)
        # output is Q12 * 1
        out_qrec = Q15ScaleQRec(np.int16, 1, 12, min_val=-8, max_val=8)
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        lhs = Cast(
            Clip(
                ScaleQuantized(
                    in_syms[0],
                    from_qrec=in_qrecs[0],
                    to_qrec=calc_qrec),
                dtype=calc_qrec.dtype,
                clip_dtype=np.int16),
            dtype=np.int16,
            tag=True,
            comment=f'{sym.name} scale and clip input - {in_qrecs[0]} -> {calc_qrec}')
        if isinstance(sym, Cos):
            qsym = Cos_Q15
        else:
            qsym = Sin_Q15
        return (qsym(lhs), out_qrec)


@nargs(2)
@environment({
    'tanh_lut': tanh_lut,
})
@c_headers('"CNN_BasicKernels_SQ8.h"')
class TanHLUT(Function):

    def _impl(self, *args, **kwargs):
        return tanh_lut(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "tanh_lut(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return f"TanhTableInline({args[0]}, {args[1]})"


@nargs(2)
@environment({
    'sigmoid_lut': sigmoid_lut,
})
@c_headers('"CNN_BasicKernels_SQ8.h"')
class SigmoidLUT(Function):

    def _impl(self, *args, **kwargs):
        return sigmoid_lut(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "sigmoid_lut(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return f"SigmoidTableInline({args[0]}, {args[1]})"


@qhandler("Q15Scale", TanH, Sigmoid)
class BasicQ12Q15TanHSigmoidQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        # scale to Q12
        func = 'tanh' if isinstance(sym, TanH) else 'sigmoid'
        calc_qrec = Q15ScaleQRec(np.int32, 1, 12)
        # output is Q15 * 1
        out_qrec = Q15ScaleQRec(
            np.int32, 1, 15, min_val=-1.0 if func == 'tanh' else 0.0, max_val=1.0)
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        lhs = ScaleQuantized(
            in_syms[0], from_qrec=in_qrecs[0], to_qrec=calc_qrec)
        if in_qrecs[0].max_abs > pow(2, 4):
            lhs = ClipBits(lhs, QuantizedConstant(
                16, dtype=np.int8), clip_signed=True, dtype=lhs.dtype)
        if isinstance(sym, TanH):
            qsym = TanHLUT
            lut = SigmoidLUTTable()
        else:
            qsym = SigmoidLUT
            lut = SigmoidLUTTable()
        return (qsym(lhs, lut, qrec=out_qrec), out_qrec)


@qhandler("Q15Scale", Abs)
class BasicQ17Q15NoChangeQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        sym_cls = sym.__class__
        if isinstance(sym, Abs):
            sym_cls = GapAbs

        return (sym_cls(*in_syms), in_qrecs[0])


@nargs(1)
@environment({
    'erf_lut': erf_lut,
})
@c_headers('"CNN_BasicKernels_SQ8.h"')
class ErfLUT(Function):

    def _impl(self, *args, **kwargs):
        return erf_lut(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "erf_lut(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return "Erf(%s)" % (args[0],)


@qhandler("Q15Scale", Erf)
class BasicQ12Q15ErfQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        # scale to Q13
        calc_qrec = Q15ScaleQRec(np.int32, 1, 13)

        # output is Q15 * 1
        out_qrec = Q15ScaleQRec(
            np.int32, 1, 15, min_val=-1.0, max_val=1.0)
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        lhs = ScaleQuantized(
            in_syms[0], from_qrec=in_qrecs[0], to_qrec=calc_qrec)
        if in_qrecs[0].max_abs > pow(2, 3):
            lhs = ClipBits(lhs, QuantizedConstant(
                8, dtype=np.int8), clip_signed=True, dtype=lhs.dtype)
        return (ErfLUT(lhs), out_qrec)


@nargs(1)
@copy_props('leak_factor')
@c_headers('"at_api.h"')
class LeakyQ15(Function):

    def __init__(self, *args, leak_factor=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._leak_factor = leak_factor

    @property
    def leak_factor(self):
        return self._leak_factor

    def _impl(self, *args, **kwargs):
        return np.where(args[0] < 0, ((args[0] * self._leak_factor)+(1 << 7)) >> 8, args[0])

    def _py_expr(self, *args, **kwargs):
        return f"np.where({args[0]} < 0, (({args[0]} * {self._leak_factor})+(1<<7))>>8, {args[0]})"

    def _c_expr(self, *args, **kwargs):
        return f"({{int temp = (int)({args[0]}); (temp<0?gap_roundnorm(temp*{self._leak_factor}, 8):temp);}})"


@qhandler("Q15Scale", Leaky)
class BasicQ15LeakyQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        leak_factor_q8 = int(sym.leak_factor * math.pow(2, 8) + 0.5)
        return (LeakyQ15(in_syms[0], leak_factor=leak_factor_q8), in_qrecs[0])

@nargs(2)
@copy_props('leak_factor_shift')
# @copy_props('threshold')
@c_headers('"at_api.h"')
class PReLUQ15(Function):

    def __init__(self, *args, leak_factor_shift=None, threshold=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._leak_factor_shift = leak_factor_shift
        # self._threshold = int(threshold)

    @property
    def leak_factor_shift(self):
        return self._leak_factor_shift

    # @property
    # def threshold(self):
    #     return self._threshold

    def _impl(self, *args, **kwargs):
        return np.where(args[0] < 0, ((args[0] * args[1])+(1 << (self._leak_factor_shift-1))) >> self._leak_factor_shift, args[0]).astype(np.int32)

    def _py_expr(self, *args, **kwargs):
        return f"np.where({args[0]} < 0, (({args[0]} * {args[1]})+(1<<{self._leak_factor_shift-1}))>>{self._leak_factor_shift}, {args[0]}).astype(np.int32)"

    def _c_expr(self, *args, **kwargs):
        return f"({{int temp = (int)({args[0]}); int Neg0 = gap_bitextractu(temp, 1, 31), Pos0 = !Neg0; int temp1 = gap_roundnorm(temp*{args[1]}, {self._leak_factor_shift}); Neg0*temp1+Pos0*temp;}})"
        # return f"({{int temp = (int)({args[0]}); (temp<{self._threshold}?gap_roundnorm(temp*{args[1]}, {self._leak_factor_shift}):temp);}})"


@qhandler("Q15Scale", PReLU)
class BasicQ15PReLUQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: Q15ScaleQRec = None,
                  **kwargs) -> Tuple[Symbol, Q15ScaleQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        # force qtype of the constant:
        leak_factor_qrec = Q15ScaleQRec.from_qtype(QType.Pow2(8, q=7, signed=True))
        in_qrecs = (in_qrecs[0], leak_factor_qrec)

        # out_qrec = Q15ScaleQRec.override(in_qrecs[0], dtype=np.int32, zero_point=0)
        # return (PReLUQ15(in_syms[0], in_syms[1], leak_factor_shift=in_qrecs[1].q, threshold=in_qrecs[0].zero_point), out_qrec)
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs)
        return (PReLUQ15(in_syms[0], in_syms[1], leak_factor_shift=in_qrecs[1].q), in_qrecs[0])
