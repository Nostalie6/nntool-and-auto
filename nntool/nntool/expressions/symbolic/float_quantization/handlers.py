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

from typing import Tuple

import numpy as np
#pylint: disable=no-name-in-module
from bfloat16 import bfloat16

from nntool.expressions.symbolic.float_quantization.float_qrec import FloatQRec
from nntool.expressions.symbolic.q15_quantization.q15_scale_q_rec import \
    Q15ScaleQRec
from nntool.utils.fast_float import (np_fastexp, np_fastlog, np_fastpow,
                                     np_fastpow2, np_fastrsqrt, np_fastsigmoid,
                                     np_fasttanh)
from nntool.utils.np_erf import np_erf

from ..basic import (Abs, Add, ATan, Cast, ConvertQuantization, Cos, Cosh, Div,
                     Erf, Exp, HSigmoid, HTanh, Leaky, Log, Max, Min, Mul,
                     NoOP, Pow, PReLU, RSqrt, Sigmoid, Sin, Sinh, Sqrt, Square,
                     Sub, TanH, Neg)
from ..function import Function
from ..quantization_base import qhandler
from ..symbol import (Constant, Rational, Symbol, SymbolStats, Variable,
                      c_headers, copy_props, environment, nargs)
from .float_qrec import FloatQRec
from .float_quantization import FloatQuantization

# from nntool.utils.sigmoid_tanh_lut import sigmoid_lut_float, tanh_lut_float

@qhandler("Float", NoOP)
class NoOPQuant(FloatQuantization):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: FloatQRec = None,
                  **kwargs) -> Tuple[Symbol, FloatQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        return NoOP(in_syms[0]), in_qrecs[0]


@qhandler("Float", Constant, Rational)
class BasicConstantQuant(FloatQuantization):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: FloatQRec = None,
                  **kwargs) -> Tuple[Symbol, FloatQRec]:

        return sym, FloatQRec(dtype=kwargs.get("forced_internal_dtype"), min_val=sym.value[0], max_val=sym.value[0])


@qhandler("Float", Variable)
class BasicVariableQuant(FloatQuantization):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: FloatQRec = None,
                  **kwargs) -> Tuple[Symbol, FloatQRec]:
        # TODO: Needs merging with Q15 version
        prequantized_variables = kwargs.get('prequantized_variables', {})
        qtypes = kwargs.get('qtypes', {})

        # if the symbol is in prequantized_variables it is probably
        # an output from a previous function so already has a quant record
        if sym.name in prequantized_variables:
            sym.qrec = prequantized_variables[sym.name]
            return (sym, prequantized_variables[sym.name])

        max_val = sym_ctrl.get_max(sym)

        # see if an nntool quantizer qtype is available
        if not qrec and qtypes and sym.name in qtypes:
            qrec = cls.qrec_from_qtype(qtypes[sym.name], max_val)
            if qrec:
                sym.qrec = qrec
                if isinstance(qrec, FloatQRec):
                    return (sym, qrec)
                out_dtype = kwargs.get('out_dtype', np.float32)
                out_qrec = FloatQRec(dtype=out_dtype, max_val=max_val, min_val=-max_val)
                return (
                    ConvertQuantization(sym, from_qrec=qrec, to_qrec=out_qrec, tag=sym.name),
                    out_qrec)

        out_dtype = kwargs.get('out_dtype', np.float32)
        return sym, FloatQRec(dtype=out_dtype, max_val=max_val, min_val=-max_val)

    @classmethod
    def qrec_from_qtype(cls, qtype, max_val):
        if qtype.dtype in [np.int8, np.uint8, np.int16, np.uint16]:
            if len(qtype.scale) > 1:
                return None
            return Q15ScaleQRec.from_qtype(qtype)
        elif qtype.dtype in [np.float32, np.float16, bfloat16]:
            min_val = -max_val if max_val is not None else max_val
            return FloatQRec(dtype=qtype.dtype, max_val=max_val, min_val=min_val)
        else:
            return None


class BasicFunctionQuant(FloatQuantization):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: FloatQRec = None,
                  **kwargs) -> Tuple[Symbol, FloatQRec]:
        raise NotImplementedError()

    @staticmethod
    def promote_float_dtypes(dtypes, allowed_dtypes):
        if np.float32 in dtypes:
            return np.float32
        if bfloat16 in dtypes and bfloat16 in allowed_dtypes:
            return bfloat16
        if np.float16 in dtypes and np.float16 in allowed_dtypes:
            return np.float16
        return np.float32

    @staticmethod
    def cast_symbols(in_syms, qrecs, dtype=None, allowed_dtypes=None):
        if allowed_dtypes is None:
            allowed_dtypes = (np.float32, np.float16, bfloat16)
        if dtype is None:
            dtype = BasicFunctionQuant.promote_float_dtypes([qrec.dtype for qrec in qrecs], allowed_dtypes)
        return zip(*[(Cast(sym, dtype=dtype), FloatQRec.override(qrec, dtype=dtype))
                     if qrec.dtype != dtype else (sym, qrec)
                     for sym, qrec in zip(in_syms, qrecs)])

@qhandler("Float",
          Add, Sub, Min, Max, Mul, Div, Sqrt, HSigmoid, ATan, HTanh, Square, Neg)
class BasicFloatFuncQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: FloatQRec = None,
                  **kwargs) -> Tuple[Symbol, FloatQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])
        sym_cls = sym.__class__
        in_syms, in_qrecs = cls.cast_symbols(in_syms, in_qrecs, dtype=kwargs.get("forced_internal_dtype"))

        max_val = sym_ctrl.get_max(sym)
        min_val = None if max_val is None else -max_val
        out_qrec = FloatQRec(dtype=in_qrecs[0].dtype,
                             min_val=min_val, max_val=max_val)

        return sym_cls(*in_syms, dtype=in_qrecs[0].dtype), out_qrec

@nargs(1)
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class AbsF(Function):

    def _impl(self, *args, **kwargs):
        return np.abs(args[0], dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        return "np.abs(%s)" % args[0]

    def _c_expr(self, *args, **kwargs):
        if self.qrec.dtype == np.float16:
            return "Absf16(%s)" % (args[0])
        if self.qrec.dtype == bfloat16:
            return "Absf16a(%s)" % (args[0])
        return "Absf32(%s)" % (args[0])

# TODO - Need numpy equivalents of sin and cos
# TODO - All of these should return correct function based on output type (i.e. bfloat16/ieee16 version)


@nargs(1)
@environment({
    'npcos': np.cos,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatCos(Function):

    def _impl(self, *args, **kwargs):
        return np.cos(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "npcos(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return f"fastcos({args[0]})"

@nargs(1)
@environment({
    'npcosh': np.cosh,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatCosh(Function):

    def _impl(self, *args, **kwargs):
        return np.cosh(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "npcosh(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return f"fastcosh({args[0]})"

@nargs(1)
@environment({
    'npsin': np.sin,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatSin(Function):

    def _impl(self, *args, **kwargs):
        return np.sin(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "npsin(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return f"fastsin({args[0]})"

@nargs(1)
@environment({
    'npsinh': np.sinh,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatSinh(Function):

    def _impl(self, *args, **kwargs):
        return np.sinh(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return "npsinh(np.array(%s))" % (args[0],)

    def _c_expr(self, *args, **kwargs):
        return f"fastsinh({args[0]})"

@nargs(1)
@environment({
    'np_fastsigmoid': np_fastsigmoid,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatSigmoid(Function):

    def _impl(self, *args, **kwargs):
        return np_fastsigmoid(np.array(args[0]), dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        return f"np_fastsigmoid(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        if self.qrec.dtype == np.float16:
            return "fastsigmoid_f16(%s)" % (args[0])
        if self.qrec.dtype == bfloat16:
            return "fastsigmoid_f16a(%s)" % (args[0])
        return f"fastsigmoid({args[0]})"


@nargs(1)
@environment({
    'np_fasttanh': np_fasttanh,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatTanH(Function):

    def _impl(self, *args, **kwargs):
        return np_fasttanh(np.array(args[0]), dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        return f"np_fasttanh(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        if self.qrec.dtype == np.float16:
            return "fasttanh_f16(%s)" % (args[0])
        if self.qrec.dtype == bfloat16:
            return "fasttanh_f16a(%s)" % (args[0])
        return f"fasttanh({args[0]})"


@nargs(2)
@environment({
    'np_fastpow': np_fastpow,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatPow(Function):

    def _impl(self, *args, **kwargs):
        return np_fastpow(np.array(args[0]), np.array(args[1]), dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        return f"np_fastpow(np.array({args[0]}), np.array({args[1]}))"

    def _c_expr(self, *args, **kwargs):
        if self.qrec.dtype == np.float16:
            return f"fastpow_f16({args[0]}, {args[1]})"
        if self.qrec.dtype == bfloat16:
            return f"fastpow_f16a({args[0]}, {args[1]})"
        return f"fastpow({args[0]}, {args[1]})"

@nargs(1)
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatPowExp2(Function):

    def _impl(self, *args, **kwargs):
        return np.array(args[0]) * np.array(args[0])

    def _py_expr(self, *args, **kwargs):
        return f"np.array({args[0]}) * np.array({args[0]})"

    def _c_expr(self, *args, **kwargs):
        return f"{args[0]}*{args[0]}"



@nargs(1)
@environment({
    'np_fastpow2': np_fastpow2,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatPow2(Function):

    def _impl(self, *args, **kwargs):
        return np_fastpow2(np.array(args[0]), dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        return f"np_fastpow2(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        if self.qrec.dtype == np.float16:
            return "fastpow2_f16(%s)" % (args[0])
        return f"fastpow2({args[0]})"


@nargs(1)
@environment({
    'np_fastlog': np_fastlog,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatLog(Function):

    def _impl(self, *args, **kwargs):
        return np_fastlog(np.array(args[0]), dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        return f"np_fastlog(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        if self.qrec.dtype == np.float16:
            return "fastlog_f16(%s)" % (args[0])
        if self.qrec.dtype == bfloat16:
            return "fastlog_f16a(%s)" % (args[0])
        return f"fastlog({args[0]})"


# @nargs(1)
# @environment({
#     'np_fastlog2': np_fastlog2,
# })
# @c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
# class FastFloatLog2(Function):

#     def _impl(self, *args, **kwargs):
#         return np_fastlog2(np.array(args[0]), dtype=self.dtype)

#     def _py_expr(self, *args, **kwargs):
#         return f"np_fastlog2(np.array({args[0]}))"

#     def _c_expr(self, *args, **kwargs):
#         if self.qrec.dtype == np.float16:
#             return "fastlog2_f16(%s)" % (args[0])
#         if self.qrec.dtype == bfloat16:
#             return "fastlog2_f16a(%s)" % (args[0])
#         return f"fastlog2({args[0]})"


@nargs(1)
@environment({
    'np_fastexp': np_fastexp,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatExp(Function):

    def _impl(self, *args, **kwargs):
        return np_fastexp(np.array(args[0]), dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        return f"np_fastexp(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        if self.qrec.dtype == np.float16:
            return "fastexp_f16(%s)" % (args[0])
        if self.qrec.dtype == bfloat16:
            return "fastexp_f16a(%s)" % (args[0])
        return f"fastexp({args[0]})"


@nargs(1)
@environment({
    'np_fastrsqrt': np_fastrsqrt,
})
@c_headers('"FastFloatApprox.h"', '"FastFloatApprox16.h"')
class FastFloatRSqrt(Function):

    def _impl(self, *args, **kwargs):
        return np_fastrsqrt(np.array(args[0]), dtype=self.dtype)

    def _py_expr(self, *args, **kwargs):
        return f"np_fastrsqrt(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        if self.qrec.dtype == np.float16:
            return f"rsqrt_f16({args[0]})"
        if self.qrec.dtype == bfloat16:
            return f"rsqrt_f16a({args[0]})"
        return f"fastrsqrt({args[0]})"

# TODO - Add fastfloat implementation
@nargs(1)
@environment({
    'np_erf': np_erf,
})
@c_headers('"FastFloatApprox.h"')
class FastFloatErf(Function):

    def _impl(self, *args, **kwargs):
        return np_erf(np.array(args[0]))

    def _py_expr(self, *args, **kwargs):
        return f"np_erf(np.array({args[0]}))"

    def _c_expr(self, *args, **kwargs):
        return f"fasterf({args[0]})"

@nargs(1)
@copy_props('leak_factor')
class LeakyFloat(Function):

    def __init__(self, *args, leak_factor=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self._leak_factor = leak_factor

    @property
    def leak_factor(self):
        return self._leak_factor

    def _impl(self, *args, **kwargs):
        return np.where(args[0] < self.dtype(0), args[0] * self.dtype(self.leak_factor), args[0])

    def _py_expr(self, *args, **kwargs):
        return f"np.where({args[0]} < 0, {args[0]} * {self.leak_factor}, {args[0]})"

    def _c_expr(self, *args, **kwargs):
        return f"({{{self.ctype} temp = ({self.ctype})({args[0]}); (temp<(({self.ctype})0.0f)?(temp*(({self.ctype}){self._leak_factor}f)):temp);}})"

@nargs(2)
@c_headers('"at_api.h"')
class PReLUFloat(Function):

    def _impl(self, *args, **kwargs):
        return np.where(args[0] < 0, args[0] * args[1], args[0])

    def _py_expr(self, *args, **kwargs):
        return f"np.where({args[0]} < 0, {args[0]} * {args[1]}, {args[0]})"

    def _c_expr(self, *args, **kwargs):
        return f"({{{self.ctype} temp = ({self.ctype})({args[0]}); (temp<(({self.ctype})0.0f)?(temp*(({self.ctype}) {args[1]})):temp);}})"


@qhandler("Float", Cos, Sin, Cosh, Sinh, Sigmoid, TanH, Abs, Pow, Exp, Log, RSqrt, Erf, Leaky, PReLU)
class FastFloatExprFunQuant(BasicFunctionQuant):

    @classmethod
    def _quantize(cls,
                  sym: Symbol,
                  sym_ctrl: SymbolStats,
                  qrec: FloatQRec = None,
                  **kwargs) -> Tuple[Symbol, FloatQRec]:

        in_syms, in_qrecs = zip(*[cls.quantize(inner_sym, sym_ctrl, **kwargs)
                                  for inner_sym in sym.contents])

        if isinstance(sym, (Cos, Sin, Erf)):
            dtype=np.float32
            allowed_dtypes = [np.float32]
        elif isinstance(sym, RSqrt):
            allowed_dtypes = [np.float32, np.float16]
            dtype = kwargs.get("forced_internal_dtype")
        else:
            allowed_dtypes = None
            dtype = kwargs.get("forced_internal_dtype")
        in_syms, in_qrecs = cls.cast_symbols(
            in_syms, in_qrecs, dtype=dtype, allowed_dtypes=allowed_dtypes)

        max_val = sym_ctrl.get_max(sym)
        min_val = None if max_val is None else -max_val
        out_qrec = FloatQRec(dtype=in_qrecs[0].dtype,
                             min_val=min_val, max_val=max_val)
        if isinstance(sym, Cos):
            qsym = FastFloatCos
        if isinstance(sym, Cosh):
            qsym = FastFloatCosh
        elif isinstance(sym, RSqrt):
            qsym = FastFloatRSqrt
        elif isinstance(sym, Sin):
            qsym = FastFloatSin
        elif isinstance(sym, Sinh):
            qsym = FastFloatSinh
        elif isinstance(sym, Sigmoid):
            qsym = FastFloatSigmoid
        elif isinstance(sym, TanH):
            qsym = FastFloatTanH
        elif isinstance(sym, Leaky):
            qsym = LeakyFloat
        elif isinstance(sym, PReLU):
            qsym = PReLUFloat
        elif isinstance(sym, Pow):
            base_val = in_syms[0].resolve()
            exp_value = in_syms[1].resolve()
            if isinstance(base_val, Constant) and base_val.value == 2:
                in_syms, in_qrecs = cls.cast_symbols(
                    [in_syms[1]], [in_qrecs[1]],
                    dtype=dtype,
                    allowed_dtypes=[np.float32, np.float16])
                qsym = FastFloatPow2
            elif int(exp_value.value) == 2:
                in_syms, in_qrecs = cls.cast_symbols(
                    [in_syms[0]], [in_qrecs[0]],
                    dtype=dtype,
                    allowed_dtypes=None)
                qsym = FastFloatPowExp2
            else:
                qsym = FastFloatPow
        elif isinstance(sym, Log):
            qsym = FastFloatLog
        elif isinstance(sym, Exp):
            qsym = FastFloatExp
        elif isinstance(sym, Abs):
            if sym.dtype == np.float32:
                qsym = Abs
            else:
                qsym = AbsF
        elif isinstance(sym, Erf):
            qsym = FastFloatErf
        return (qsym(*in_syms), out_qrec)
