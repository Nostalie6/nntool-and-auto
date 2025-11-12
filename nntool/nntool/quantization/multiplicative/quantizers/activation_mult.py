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
from copy import deepcopy
from typing import Sequence

import numpy as np

from nntool.expressions.symbolic.common.constants import SigmoidLUTTable
from nntool.expressions.symbolic.symbol import LUTTable
from nntool.graph.types import (ActivationNodeBase, HSigmoidNode,BroadcastableActivationFusionNode,
                                            HSwishNode, HTanHNode, LeakyNode,
                                            MatrixAddNode, MatrixSubNode,
                                            ReluNode, SigmoidNode, TanHNode)
from nntool.graph.types.fusions import ActivationFusionNode
from nntool.graph.types.global_pooling import GlobalMaxPoolNode
from nntool.quantization.multiplicative.scaling_qtypes import \
    MultMulBiasScaleQType
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import DTYPE_STR, QType
#pylint: disable=wildcard-import,unused-wildcard-import
from nntool.quantization.quantizer_options import *
from nntool.quantization.unified_quantization_handler import (
    in_qs_constraint, option_constraint, options, out_qs_constraint,
    params_type, priority)

from ..mult_quantization_handler import MultQuantizionHandler

LOG = logging.getLogger('nntool.' + __name__)


@options(
    FORCE_OUTPUT_SIZE_OPTION,
    FORCE_INPUT_SIZE_OPTION,
    ALLOW_ASYMMETRIC_OUT_OPTION,
    FAST_LUT_SIGTANH,
)
class ActivationMultSWBase(MultQuantizionHandler):
    @classmethod
    def _quantize_sw(cls, params, in_qs, stats, in_dtype, out_dtype, out_asym, **kwargs):
        force_out_qs, _ = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]
        fusion = kwargs.get('fusion', None)
        in_q = in_qs[0]
        orig_in_dtype = in_dtype
        opts = kwargs.get('opts', {})
        force_in_size = opts.get("force_input_size")
        if fusion:
            if not(isinstance(fusion, BroadcastableActivationFusionNode) and isinstance(fusion.subgraph.in_edges(params)[0].from_node, (MatrixAddNode, MatrixSubNode))):
                in_dtype = np.int32
        elif force_in_size and force_in_size == 8:
            in_dtype = np.int8 if in_dtype in [np.int8, np.int16, np.int32] else np.uint8
        elif force_in_size and force_in_size == 16:
            in_dtype = np.int16 if in_dtype in [np.int8, np.int16, np.int32] else np.uint16
        bits = 8 if out_dtype == np.int8 or out_dtype == np.uint8 else 16

        if isinstance(params, (HSwishNode, HSigmoidNode)):
            # we need to be able to represent offset and upper_bound in output dtype
            # input range should match stats since swish requires the full input range
            if fusion:
                # in a fusion the output container is smaller than the input container
                # The input scale may be too small to represent offset and upper_bound
                # in the output dtype
                params_qtype = QType.from_min_max_sq(
                    0,
                    np.maximum(
                        params.upper_bound,
                        params.offset),
                    bits=bits,
                    dtype=out_dtype)
                in_q = QType.from_min_max_sq(
                    *stats.get_range_in(0, dtype=in_dtype),
                    dtype=in_dtype)
                # if params scale is larger then we must reduce precision
                if np.all(params_qtype.scale > in_q.scale):
                    in_q.scale = params_qtype.scale
            else:
                # outside a fusion our in and out dtype is the same
                # so we just need to check that offset and upper_bound can be represented
                if in_dtype == np.uint8:
                    in_dtype = np.int8
                elif in_dtype == np.uint16:
                    in_dtype = np.int16
                if isinstance(params, HSwishNode):
                    lower, upper = stats.get_range_in(0, dtype=in_dtype)
                    upper = np.maximum(
                        np.maximum(
                            params.upper_bound,
                            params.offset),
                        upper)
                else:
                    lower = -params.offset
                    upper = params.upper_bound

                in_q = QType.from_min_max_sq(
                    lower,
                    upper,
                    dtype=in_dtype)
        elif isinstance(params, (TanHNode, SigmoidNode)):
            use_in_dtype = in_dtype
            if isinstance(fusion, ActivationFusionNode):
                contained = fusion.contained_nodes()
                if len(contained) == 2 and isinstance(contained[0], GlobalMaxPoolNode):
                    use_in_dtype = orig_in_dtype
            if kwargs.get('opts', {}).get("fast_lut_sigtanh"):
                max_intval = (1 << (bits - 1)) - 1
                if out_dtype in [np.int8, np.uint8]:
                    in_max, lut_nvals = 6.24, 128
                else:
                    in_max, lut_nvals = 10.6255, 256
                if isinstance(params, TanHNode):
                    in_max /= 2
                    lut_vals = np.round(max_intval * np.tanh(np.linspace(0, in_max, lut_nvals))).astype(out_dtype)
                    lut = LUTTable(f"TanHLUT_{DTYPE_STR[out_dtype]}", lut_vals)
                else:
                    lut_vals = np.round(max_intval * (1 / (1 + np.exp(-(np.linspace(0, in_max, lut_nvals)))))).astype(out_dtype)
                    lut = LUTTable(f"SigmoidLUT_{DTYPE_STR[out_dtype]}", lut_vals)
                # lut_out_scale = QType.from_min_max_sq(min_val=-1 if isinstance(params, TanHNode) else 0, max_val=1, dtype=out_dtype, asymmetric=out_asym).scale
                lut_out_scale = 1 / max_intval
                scale = in_max / lut_nvals
            else:
                lut = SigmoidLUTTable()
                lut_out_scale = pow(2, -15)
                in_max = 8
                scale = pow(2, -12)
            if use_in_dtype in [np.int8, np.uint8]:
                in_q = QType.from_min_max_sq(
                    -in_max, in_max,
                    dtype=use_in_dtype,
                    forced=True,
                    zero_point=0 if use_in_dtype == np.int8 else (1<<7))
            elif use_in_dtype in [np.int16, np.uint16]:
                in_q = QType(
                    dtype=use_in_dtype,
                    scale=scale,
                    zero_point=0 if use_in_dtype == np.int16 else (1<<15))
            elif use_in_dtype in [np.int32]:
                in_q = QType(
                    dtype=np.int32,
                    scale=scale)
        elif isinstance(params, HTanHNode):
            scale = 2 / pow(2, bits)
            in_q = QType(scale=scale, dtype=in_dtype, forced=True)
        elif isinstance(params, (LeakyNode, )):
            max_out = np.max(np.abs(stats.get_range_out(0, bits=bits)))
            scale = (2 * max_out) / pow(2, bits)
            in_q = QType(scale=scale, dtype=in_dtype, forced=True)

        if force_out_q:
            o_q = deepcopy(force_out_q)
            if isinstance(params, LeakyNode):
                in_q.scale = o_q.scale
            elif isinstance(params, ReluNode):
                in_q = deepcopy(o_q)
            elif isinstance(params, SigmoidNode):
                if o_q != QType.from_min_max_sq(
                    min_val=0, max_val=1, dtype=out_dtype, asymmetric=True) and o_q != QType.from_min_max_sq(
                    min_val=0, max_val=1, dtype=out_dtype, asymmetric=False):
                    return None
            elif isinstance(params, TanHNode):
                if o_q != QType.from_min_max_sq(
                    min_val=-1, max_val=1, dtype=out_dtype, asymmetric=True) and o_q != QType.from_min_max_sq(
                    min_val=-1, max_val=1, dtype=out_dtype, asymmetric=False):
                    return None
            # activation cannot move zeropoint unless it is a reduction step
            if o_q.zero_point != in_q.zero_point and not fusion:
                return None
        else:
            # cls.check_valid_ranges(params, stats, idx=0, dirs='out')
            if isinstance(params, ReluNode):
                min_val = params.lower_bound if params.lower_bound else 0
                max_val = params.upper_bound if params.upper_bound else stats.get_range_out(0, bits=bits)[1]
                asymmetric=in_q.asymmetric or (out_dtype in [np.uint8, np.uint16] and opts.get('allow_asymmetric_out'))
                o_q = QType.from_min_max_sq(min_val,
                                            max_val,
                                            dtype=out_dtype,
                                            asymmetric=asymmetric)
                in_q = deepcopy(o_q)
            elif isinstance(params, TanHNode):
                o_q = QType.from_min_max_sq(
                    min_val=-1, max_val=1, dtype=out_dtype, asymmetric=False)
            elif isinstance(params, SigmoidNode):
                o_q = QType.from_min_max_sq(
                    min_val=0, max_val=1, dtype=out_dtype, asymmetric=out_asym)
            elif isinstance(params, LeakyNode):
                o_q = QType.from_min_max_sq(*stats.get_range_out(0, bits=bits),
                                            dtype=out_dtype,
                                            asymmetric=out_asym)
                in_q.scale = o_q.scale
            elif isinstance(params, HSigmoidNode):
                # hsigmoid prefer to output zeropoint 0 to represent 0 - 1 range
                o_q = QType.from_min_max_sq(
                    min_val=0, max_val=1, dtype=out_dtype, asymmetric=out_asym)
            elif isinstance(params, HSwishNode):
                # hswish multiplies 0-upper bound range by input so take the upper bound from nntool.stats
                o_q = QType.from_min_max_sq(*stats.get_range_out(0, bits=bits),
                                            dtype=out_dtype,
                                            asymmetric=out_asym)
            else:
                o_q = QType.from_min_max_sq(*stats.get_range_out(0, bits=bits),
                                            dtype=out_dtype,
                                            asymmetric=out_asym)

        qrec = QRec.scaled(in_qs=[in_q], out_qs=[o_q])
        if isinstance(params, (TanHNode, SigmoidNode)):
            qrec.extra_bindings.append(lut)
            qrec.cache["fast_lut_sigtanh"] = kwargs.get('opts', {}).get("fast_lut_sigtanh")
        else:
            lut_out_scale = None
        qrec = cls.compute_cache(params, qrec, lut_out_scale)
        return qrec

#pylint: disable=arguments-differ
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs: Sequence[QType], **kwargs):
        _, dtype = cls.get_mult_opts(**kwargs)
        return super()._get_in_qs_from_stats(params, stats, in_qs, default_dtype=dtype, **kwargs)

    @classmethod
    def get_prefered_input_dtypes(cls, params, **kwargs):
        return [np.int8]

    @classmethod
    def compute_cache(cls, params, qrec, lut_scale=None):
        scale_mul_biases_q = MultMulBiasScaleQType(dtype=np.uint8)
        qrec.cache['scale_mul_biases_q'] = scale_mul_biases_q
        if isinstance(params, (ReluNode)):
            if params.upper_bound is not None:
                qrec.cache['upper_bound'] = qrec.in_qs[0].quantize(
                    params.upper_bound).astype(qrec.out_qs[0].dtype)
            qrec.cache['lower_bound'] = qrec.in_qs[0].quantize(
                params.lower_bound).astype(qrec.out_qs[0].dtype)
            scale_mul_biases_q.scale = (
                qrec.in_qs[0].scale/qrec.out_qs[0].scale)
        elif isinstance(params, (SigmoidNode, TanHNode)):
            scale_mul_biases_q.scale = lut_scale / qrec.out_qs[0].scale
            qrec.cache["zero_point"] = qrec.out_qs[0].zero_point.astype(
                qrec.out_qs[0].dtype)
        elif isinstance(params, (LeakyNode)):
            scale_mul_biases_q.scale = (
                qrec.in_qs[0].scale/qrec.out_qs[0].scale)
            qrec.cache['leak_factor'] = np.int8(
                params.leak_factor*math.pow(2, 7) + 0.5)
            qrec.cache['zero_point'] = qrec.out_qs[0].zero_point.astype(qrec.out_qs[0].dtype)
        elif isinstance(params, (HSwishNode, HSigmoidNode)):
            scale = (qrec.in_qs[0].scale * params.mult)/qrec.out_qs[0].scale
            if isinstance(params, HSwishNode):
                # HSwish multiplies HSigmoid by input
                scale *= qrec.in_qs[0].scale
            scale_mul_biases_q.scale = scale
            qrec.cache['offset'] = qrec.in_qs[0].quantize(
                params.offset).astype(qrec.out_qs[0].dtype)
            qrec.cache['zero_point'] = qrec.out_qs[0].zero_point
            qrec.cache['upper_bound'] = qrec.in_qs[0].quantize(
                params.upper_bound).astype(qrec.out_qs[0].dtype)
        else:
            scale_mul_biases_q.scale = (
                qrec.in_qs[0].scale/qrec.out_qs[0].scale)
        return qrec


@params_type(ActivationNodeBase)
@in_qs_constraint({'dtype': {np.int8, np.int16, np.int32}})
@out_qs_constraint({'dtype': np.int8})
@option_constraint(force_output_size={8, None})
class ActivationMultSW_I_I8(ActivationMultSWBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        opts = kwargs.get('opts', {})
        return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, np.int8, out_asym=opts.get('allow_asymmetric_out'), **kwargs)


@params_type(ReluNode)
@in_qs_constraint({'dtype': {np.int8, np.int16, np.int32}})
@out_qs_constraint({'dtype': {np.int8, np.int16}})
@option_constraint(force_output_size={8, 16, None})
class ReluMultSW_I_I(ActivationMultSWBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        opts = kwargs.get('opts', {})
        force_out_size = opts.get("force_output_size")
        if force_out_size:
            out_dtype = np.int8 if force_out_size == 8 else np.int16
        else:
            out_dtype = np.int8 if in_qs[0].dtype == np.int32 else in_qs[0].dtype

        return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, out_dtype, out_asym=opts.get('allow_asymmetric_out'), **kwargs)

# @params_type(ReluNode)
# @in_qs_constraint({'dtype': {np.int8, np.int16, np.int32}})
# @out_qs_constraint({'dtype': {np.uint8, np.uint16}})
# @option_constraint(force_output_size={8, 16, None})
# @priority(2)
# class ReluMultSW_I_U(ActivationMultSWBase):
#     @classmethod
#     def _quantize(cls, params, in_qs, stats, **kwargs):
#         force_out_size = kwargs.get('opts', {}).get("force_output_size")
#         if force_out_size and not kwargs.get('fusion'):
#             out_dtype = np.uint8 if force_out_size == 8 else np.uint16
#         else:
#             out_dtype = np.uint8 if in_qs[0].dtype == np.int32 else in_qs[0].dtype
#         return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, out_dtype, out_asym=True, **kwargs)

# @params_type(ReluNode)
# @in_qs_constraint({'dtype': {np.uint8, np.uint16, np.int32}})
# @out_qs_constraint({'dtype': {np.int8, np.int16}})
# @option_constraint(force_output_size={8, 16, None})
# @priority(2)
# class ReluMultSW_U_I(ActivationMultSWBase):
#     # Here you come from a NE16 layer and you want to output int8
#     @classmethod
#     def _quantize(cls, params, in_qs, stats, **kwargs):
#         force_out_size = kwargs.get('opts', {}).get("force_output_size")
#         if force_out_size:
#             out_dtype = np.int8 if force_out_size == 8 else np.int16
#         else:
#             out_dtype = np.int8 if in_qs[0].dtype == np.int32 else in_qs[0].dtype
#         opts = kwargs.get('opts', {})
#         return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, out_dtype, out_asym=opts.get('allow_asymmetric_out'), **kwargs)

# @params_type(ReluNode)
# @in_qs_constraint({'dtype': {np.int8, np.int16, np.int32}})
# @out_qs_constraint({'dtype': {np.uint8, np.uint16}})
# @option_constraint(force_output_size={8, 16, None})
# @priority(2)
# class ReluMultSW_I_U(ActivationMultSWBase):
#     @classmethod
#     def _quantize(cls, params, in_qs, stats, **kwargs):
#         force_out_size = kwargs.get('opts', {}).get("force_output_size")
#         if force_out_size and not kwargs.get('fusion'):
#             out_dtype = np.uint8 if force_out_size == 8 else np.uint16
#         else:
#             out_dtype = np.uint8 if in_qs[0].dtype == np.int32 else in_qs[0].dtype
#         return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, out_dtype, out_asym=True, **kwargs)

# @params_type(ReluNode)
# @in_qs_constraint({'dtype': {np.uint8, np.uint16, np.int32}})
# @out_qs_constraint({'dtype': {np.int8, np.int16}})
# @option_constraint(force_output_size={8, 16, None})
# @priority(2)
# class ReluMultSW_U_I(ActivationMultSWBase):
#     # Here you come from a NE16 layer and you want to output int8
#     @classmethod
#     def _quantize(cls, params, in_qs, stats, **kwargs):
#         force_out_size = kwargs.get('opts', {}).get("force_output_size")
#         if force_out_size and not kwargs.get('fusion'):
#             out_dtype = np.int8 if force_out_size == 8 else np.int16
#         else:
#             out_dtype = np.int8 if in_qs[0].dtype == np.int32 else in_qs[0].dtype
#         return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, out_dtype, out_asym=True, **kwargs)

# @params_type(ReluNode)
# @in_qs_constraint({'dtype': {np.uint8, np.uint16, np.int32}})
# @out_qs_constraint({'dtype': {np.uint8, np.uint16}})
# @option_constraint(force_output_size={8, 16, None})
# @priority(3)

@params_type(ReluNode)
@in_qs_constraint({'dtype': {np.uint8, np.uint16, np.int32}})
@out_qs_constraint({'dtype': {np.uint8, np.uint16}})
@option_constraint(force_output_size={8, 16, None})
@priority(2)
class ReluMultSW_U_U(ActivationMultSWBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        force_out_size = kwargs.get('opts', {}).get("force_output_size")
        if force_out_size:
            out_dtype = np.uint8 if force_out_size == 8 else np.uint16
        else:
            out_dtype = np.uint8 if in_qs[0].dtype == np.int32 else in_qs[0].dtype
        opts = kwargs.get('opts', {})
        return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, out_dtype, out_asym=opts.get('allow_asymmetric_out'), **kwargs)

@params_type(HSwishNode, HSigmoidNode)
@in_qs_constraint({'dtype': {np.int8, np.int16, np.int32}})
@out_qs_constraint({'dtype': np.uint8})
@option_constraint(force_output_size={8, None})
@priority(2)
class ActivationMultSW_HSwish_I_U8(ActivationMultSWBase):
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs, **kwargs):
        dtype = in_qs and in_qs[0] and in_qs[0].dtype
        if dtype == np.uint16:
            dtype = np.int16
        else:
            dtype = np.int8
        return [QType.from_min_max_sq(
            *stats.get_range_in(0, dtype=dtype),
            dtype=dtype)]

    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        opts = kwargs.get('opts', {})
        return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, np.uint8, out_asym=opts.get('allow_asymmetric_out'), **kwargs)


@params_type(HSwishNode, HSigmoidNode)
@in_qs_constraint({'dtype': {np.int8, np.int16, np.int32}})
@out_qs_constraint({'dtype': np.uint16})
@option_constraint(force_output_size={16, None})
@priority(2)
class ActivationMultSW_HSwish_I_U16(ActivationMultSWBase):
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs, **kwargs):
        dtype = in_qs and in_qs[0] and in_qs[0].dtype
        if dtype == np.uint16:
            dtype = np.int16
        else:
            dtype = np.int8
        return [QType.from_min_max_sq(
            *stats.get_range_in(0, dtype=dtype),
            dtype=dtype)]

    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        opts = kwargs.get('opts', {})
        return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, np.uint16, out_asym=opts.get('allow_asymmetric_out'), **kwargs)


@params_type(ActivationNodeBase)
@in_qs_constraint({'dtype': {np.int8, np.int16, np.int32}})
@out_qs_constraint({'dtype': np.int16})
@option_constraint(force_output_size={16, None})
class ActivationMultSW_I_I16(ActivationMultSWBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        opts = kwargs.get('opts', {})
        return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, np.int16, out_asym=opts.get('allow_asymmetric_out'), **kwargs)

def check_not_global(params, **kwargs):
    fusion = kwargs.get('fusion')
    return not isinstance(fusion, ActivationFusionNode) or fusion.fusion_type != 'pool_active'

@params_type(LeakyNode, TanHNode, SigmoidNode, ReluNode)
@in_qs_constraint({'dtype': {np.uint8, np.int32}})
@out_qs_constraint({'dtype': np.uint8})
@option_constraint(force_output_size={8, None}) #, __function_constraint=check_not_global)
@priority(2)
class ActivationMultSW_U_U8(ActivationMultSWBase):
    # This handler should be called only for NE16 for the moment --> out is asym
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, np.uint8, out_asym=True, **kwargs)


@params_type(LeakyNode, TanHNode, SigmoidNode, ReluNode)
@in_qs_constraint({'dtype': {np.uint16, np.int32}})
@out_qs_constraint({'dtype': np.uint16})
@option_constraint(force_output_size={16, None}) #, __function_constraint=check_not_global)
@priority(2)
class ActivationMultSW_U_U16(ActivationMultSWBase):
    # This handler should be called only for NE16 for the moment --> out is asym
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, in_qs[0].dtype, np.uint16, out_asym=True, **kwargs)
