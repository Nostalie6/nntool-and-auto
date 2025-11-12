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

import numpy as np
from nntool.expressions.symbolic.symbol import Symbol, SymbolStats
from nntool.graph.types import (ExpOpNode, ExpressionFusionNode,
                         MatrixAddNode, MatrixDivNode,
                         MatrixMulNode, MatrixSubNode,
                         MatScaleFusionNode, MaxOpNode, MinOpNode, PowOpNode,
                         SqrtOpNode, LogOpNode, SquaredDifferenceNode)
from nntool.graph.types.misc import AttentionNormNode
from nntool.graph.types.piecewise import CoshOpNode, ErfOpNode, RSqrtOpNode, SinOpNode, CosOpNode, AbsOpNode, SinhOpNode
from nntool.graph.types.tensor_arithmetic import BroadcastableNodeBase, MatMulOpNode, MatMulTransposedNode, PReLUOpNode
from nntool.execution.kernels.kernel_base import KernelBase, params_type, qrec_type
from nntool.quantization.new_qrec import AllFloatQRec, QRec
from nntool.quantization.multiplicative.mulbias import apply_multiplicative_bias
from nntool.utils.np_erf import np_erf
from nntool.utils.numpy_fast_conv import clamp


class PieceWiseFloat32Mixin():
    @classmethod
    def execute_piecewise(cls, params,
                          in_tensors,
                          qrec: QRec,
                          op,
                          **kwargs):
        del kwargs
        if qrec is None:
            qrec = AllFloatQRec(params)
        in_tensors = qrec.prepare_inputs(params, in_tensors, ktype="float")
        if isinstance(params, BroadcastableNodeBase) and params.is_broadcasted:
            in_tensors = params.broadcast_inputs(in_tensors)

        out_tensor = op(in_tensors[0], in_tensors[1])
        return qrec.get_outputs(params, [out_tensor], ktype="float")


@params_type(MatrixAddNode)
@qrec_type('float')
class MatrixAddFloat32(PieceWiseFloat32Mixin, KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):
        return super(MatrixAddFloat32, cls).execute_piecewise(
            params,
            in_tensors,
            qrec,
            lambda x, y: x + y,
            **kwargs
        )


@params_type(MatrixMulNode)
@qrec_type('float')
class MatrixMulFloat32(PieceWiseFloat32Mixin, KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):
        out_dtype = qrec.out_qs[0].dtype if qrec else np.float32
        return super(MatrixMulFloat32, cls).execute_piecewise(
            params,
            in_tensors,
            qrec,
            lambda x, y: np.multiply(x, y, dtype=out_dtype),
            **kwargs
        )


@params_type(MatrixSubNode)
@qrec_type('float')
class MatrixSubFloat32(PieceWiseFloat32Mixin, KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):
        return super(MatrixSubFloat32, cls).execute_piecewise(
            params,
            in_tensors,
            qrec,
            lambda x, y: x - y,
            **kwargs
        )


@params_type(MatrixDivNode)
@qrec_type('float')
class MatrixDivFloat32(PieceWiseFloat32Mixin, KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):
        return super(MatrixDivFloat32, cls).execute_piecewise(
            params,
            in_tensors,
            qrec,
            lambda x, y: x / y,
            **kwargs
        )


@params_type(MatMulOpNode, MatMulTransposedNode)
@qrec_type('float')
class MatMulFloat32(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        details = kwargs.get('details')
        zero_ops_threshold = kwargs.get('zero_ops_threshold')

        if qrec is None:
            qrec = AllFloatQRec(params)
        in_tensors = qrec.prepare_inputs(params, in_tensors, ktype="float")

        if isinstance(params, MatMulTransposedNode):
            mat1, mat2 = in_tensors[0], np.swapaxes(in_tensors[1], -2, -1)
        else:
            mat1, mat2 = in_tensors[0], in_tensors[1]

        if len(in_tensors) > 2:
            biases = in_tensors[2]
            if len(biases.shape) != len(mat1.shape):
                if biases.shape[0] == mat1.shape[0]:
                    biases = np.expand_dims(biases, -1)
        else:
            biases = 0

        out_dtype = qrec.out_qs[0].dtype if qrec.ktype.startswith(
            'float') else np.float32
        output_tensor = np.matmul(mat1, mat2).astype(out_dtype)
        if not qrec.cache.get("dyn_quant"):
            output_tensor += np.atleast_1d(biases).astype(out_dtype)

        output_tensor = apply_multiplicative_bias(
            qrec, params, output_tensor, axis=0, ktype="float")
        if qrec.cache.get("dyn_quant"):
            output_tensor += np.atleast_1d(biases).astype(out_dtype)

        if zero_ops_threshold is not None:
            details['zero_ops_count'] = np.matmul(clamp(mat1, zero_ops_threshold), clamp(mat2, zero_ops_threshold))

        return qrec.get_outputs(params, [output_tensor], ktype="float")


@params_type(MatScaleFusionNode)
@qrec_type('float')
class MatScaleFloat32(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        if qrec is None:
            qrec = AllFloatQRec(params)
        in_tensors = qrec.prepare_inputs(params, in_tensors, ktype="float")
        if len(params.in_dims) == 3:
            return qrec.get_outputs(params, [in_tensors[0] * in_tensors[1] * in_tensors[2]], ktype="float")
        return qrec.get_outputs(params, [in_tensors[0] * in_tensors[1]], ktype="float")


@params_type(ExpressionFusionNode)
@qrec_type('float')
class ExpressionFloat32(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):
        if qrec is None:
            qrec = AllFloatQRec(params)
        details = kwargs.get('details')
        fake_input = kwargs.get('fake_input')
        if details is not None:
            current_control = SymbolStats()
            Symbol.set_default_control(current_control)
            results = {}
            dequantize_results = kwargs.get('dequantize_outputs')
        else:
            results = None
            current_control = None
            dequantize_results = None
        in_tensors = qrec.prepare_inputs(params, in_tensors, ktype="float")
        in_vars = {params.input_symbols[i]: in_tensor
                   for i, in_tensor in enumerate(in_tensors)}
        func_col = qrec.cache.get('qfunc_col')
        if func_col is None:
            func_col = params.func_col
        out_vars = func_col(**in_vars,
                            calculate_ranges=current_control is not None,
                            track_results=results,
                            dequantize_results=dequantize_results,
                            fake_input=fake_input)
        out_tensors = [out_vars[out_sym_name]
                       for out_sym_name in params.output_symbols]
        if current_control:
            details.update(current_control.stats)
            details['results'] = results
        return qrec.get_outputs(params, out_tensors, ktype="float")


class BinaryOpFloat32(KernelBase):
    @staticmethod
    def FUNC(x, y): return x

    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        if qrec is None:
            qrec = AllFloatQRec(params)
        in_tensors = qrec.prepare_inputs(params, in_tensors, ktype="float")
        output = cls.FUNC(*in_tensors)
        return qrec.get_outputs(params, [output], ktype="float")


@params_type(MinOpNode)
@qrec_type('float')
class MinFloat32(BinaryOpFloat32):
    FUNC = np.minimum


@params_type(MaxOpNode)
@qrec_type('float')
class MaxFloat32(BinaryOpFloat32):
    FUNC = np.maximum


@params_type(PowOpNode)
@qrec_type('float')
class PowFloat32(BinaryOpFloat32):
    FUNC = np.power


class UnaryOpFloat32(KernelBase):
    @staticmethod
    def FUNC(x: np.ndarray) -> np.ndarray:
        return x

    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        if qrec is None:
            qrec = AllFloatQRec(params)
        in_tensor = qrec.prepare_inputs(params, in_tensors, ktype="float")[0]
        out_dtype = qrec.out_qs[0].dtype if qrec.ktype.startswith(
            'float') else np.float32
        output = cls.FUNC(in_tensor).astype(out_dtype)
        return qrec.get_outputs(params, [output], ktype="float")


@params_type(ExpOpNode)
@qrec_type('float')
class ExpFloat32(UnaryOpFloat32):
    FUNC = np.exp


@params_type(CosOpNode)
@qrec_type('float')
class CosFloat32(UnaryOpFloat32):
    FUNC = np.cos


@params_type(SinOpNode)
@qrec_type('float')
class SinFloat32(UnaryOpFloat32):
    FUNC = np.sin

@params_type(CoshOpNode)
@qrec_type('float')
class CoshFloat32(UnaryOpFloat32):
    FUNC = np.cosh

@params_type(SinhOpNode)
@qrec_type('float')
class SinhFloat32(UnaryOpFloat32):
    FUNC = np.sinh

@params_type(AbsOpNode)
@qrec_type('float')
class AbsFloat32(UnaryOpFloat32):
    FUNC = np.abs


@params_type(LogOpNode)
@qrec_type('float')
class LogFloat32(UnaryOpFloat32):
    FUNC = np.log


@params_type(SqrtOpNode)
@qrec_type('float')
class SqrtFloat32(UnaryOpFloat32):
    FUNC = np.sqrt


@params_type(RSqrtOpNode)
@qrec_type('float')
class RSqrtFloat32(UnaryOpFloat32):
    @staticmethod
    def FUNC(x): return 1.0/np.sqrt(x)

@params_type(ErfOpNode)
@qrec_type('float')
class ErfFloat32(UnaryOpFloat32):
    FUNC = np_erf

@params_type(PReLUOpNode)
@qrec_type('float')
class PReLUFloat32(PieceWiseFloat32Mixin, KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):
        return super(PReLUFloat32, cls).execute_piecewise(
            params,
            in_tensors,
            qrec,
            lambda x, y: np.where(x > 0, x, x * y),
            **kwargs
        )

@params_type(SquaredDifferenceNode)
@qrec_type('float')
class SquaredDifferenceFloat32(PieceWiseFloat32Mixin, KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):
        return super(SquaredDifferenceFloat32, cls).execute_piecewise(
            params,
            in_tensors,
            qrec,
            lambda x, y: (x - y)**2,
            **kwargs
        )

@params_type(AttentionNormNode)
@qrec_type('float')
class AttentionNormFloat32(KernelBase):
    @classmethod
    def execute(cls, params: AttentionNormNode,
                in_tensors,
                qrec: QRec,
                **kwargs):
        if qrec is None:
            qrec = AllFloatQRec(params)
        in_tensor = qrec.prepare_inputs(params, in_tensors, ktype="float")[0]
        details = kwargs.get('details')
        if details is not None:
            results = details['results'] = {}
        else:
            results = None
        for idx, axis in enumerate(params.axes):
            mean = np.mean(in_tensor, axis=axis, keepdims=True)
            mean = np.clip(mean, -1.0, 1.0)
            if results is not None:
                results[f'mean{idx}'] = mean.copy()
            in_tensor += in_tensor * mean
            if results is not None:
                results[f'internal{idx}'] = in_tensor.copy()

        return qrec.get_outputs(params, [in_tensor], ktype="float")
