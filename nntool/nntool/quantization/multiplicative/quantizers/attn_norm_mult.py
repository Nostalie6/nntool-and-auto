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

import math
from typing import Sequence

import numpy as np
from bfloat16 import bfloat16

from nntool.graph.types import AttentionNormNode
from nntool.quantization.multiplicative.scaling_qtypes import \
    MultMulBiasScaleQType
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.quantizer_options import ALLOW_ASYMMETRIC_OUT_OPTION, FORCE_INTERNAL_DTYPE
from nntool.quantization.unified_quantization_handler import (
    in_qs_constraint, options, out_qs_constraint, params_type, priority)

from ..mult_quantization_handler import MultQuantizionHandler

FORCED_DTYPES = {
    'float16': np.float16,
    'float32': np.float32,
    'bfloat16': bfloat16
}

#pylint: disable=abstract-method


@options(
    ALLOW_ASYMMETRIC_OUT_OPTION,
    FORCE_INTERNAL_DTYPE
)
class AttnNormMultBase(MultQuantizionHandler):
    @classmethod
    def _quantize_impl(cls, params, in_qs: Sequence[QType], stats, in_out_type: np.dtype, **kwargs) -> QRec:
        force_out_qs, _ = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]
        opts = kwargs['opts']
        in_q = in_qs[0]
        if force_out_q:
            if force_out_q.dtype not in [np.int16, np.uint16]:
                out_q = QType.from_min_max_sq(*stats.get_range_out(0, dtype=in_out_type), dtype=in_out_type,
                                              asymmetric=opts.get('allow_asymmetric_out'))
            else:
                out_q = force_out_q

            if in_q.dtype != out_q.dtype:
                in_q = QType.from_min_max_sq(*stats.get_range_in(0, dtype=in_out_type), dtype=out_q.dtype,
                                             asymmetric=opts.get('allow_asymmetric_out'))
        else:
            out_q = QType.from_min_max_sq(*stats.get_range_out(0, dtype=in_out_type), dtype=in_q.dtype,
                                          asymmetric=opts.get('allow_asymmetric_out'))

        int_dtype = opts.get('force_internal_dtype')
        if int_dtype:
            if in_q.dtype == np.uint16:
                in_zero_point = ((in_q.zero_point + np.uint16(1<<15)).view(np.int16)).astype(np.float16)
                out_zero_point = ((out_q.zero_point + np.uint16(1<<15)).view(np.int16)).astype(np.float16)
            elif in_q.dtype == np.int16:
                in_zero_point = (in_q.zero_point).astype(np.float16)
                out_zero_point = (out_q.zero_point).astype(np.float16)
            else:
                return None
            shape = params.in_dims[0].shape
            facs = [np.float16(1.0/shape[axis]) for axis in params.axes]
            return QRec.scaled(
                in_qs=[in_q],
                out_qs=[out_q],
                float_int_qtype=QType(dtype=FORCED_DTYPES.get(int_dtype, np.float16)),
                in_zero_point=in_zero_point,
                out_zero_point=out_zero_point,
                in_scale=in_q.scale.astype(np.float16),
                out_scale=(np.float16(1.0)/out_q.scale.astype(np.float16)),
                facs=facs
                )

        in_shape = params.in_dims[0].shape
        shift_bits = np.array([math.log2(in_shape[axis])
                              for axis in params.axes])
        if np.any(np.floor(shift_bits) != shift_bits):
            raise NotImplementedError(
                "AttnNorm fixed point kernel only works with power of 2 tensor dimensions")
        shift_bits = np.floor(shift_bits).astype(np.uint8)
        in_scale = MultMulBiasScaleQType(
            dtype=np.uint8,
            scale=(in_q.scale * in_q.scale)/in_q.scale,
            calc_dtype=np.int32
        )
        out_scale = MultMulBiasScaleQType(
            dtype=np.uint8,
            scale=in_q.scale / out_q.scale,
            calc_dtype=np.int32
        )
        calc_q = QType(dtype=np.int16, scale=in_q.scale)
        one = calc_q.quantize(1)
        onen = calc_q.quantize(-1)

        return QRec.scaled(in_qs=[in_q], out_qs=[out_q],
                           in_scale=in_scale, out_scale=out_scale,
                           shift_bits=shift_bits, one=one, onen=onen)

    #pylint: disable=arguments-differ
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs, **kwargs):
        if in_qs[0].dtype == np.uint16:
            dtype = np.uint16
        else:
            dtype = np.int16
        opts = kwargs['opts']
        return [QType.from_min_max_sq(*stats.get_range_in(idx, dtype=dtype),
                                      dtype=dtype,
                                      asymmetric=opts.get('allow_asymmetric_out'))
                if dim is not None else None
                for idx, dim in enumerate(params.in_dims)]


@params_type(AttentionNormNode)
@in_qs_constraint({'dtype': {np.uint16}})
@out_qs_constraint({'dtype': {np.uint16}})
@priority(1)
class AttnNormMultUInt16(AttnNormMultBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_impl(params, in_qs, stats, np.uint16, **kwargs)


@params_type(AttentionNormNode)
@in_qs_constraint({'dtype': {np.int16}})
@out_qs_constraint({'dtype': {np.int16}})
@priority(0)
class AttnNormMultInt16(AttnNormMultBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_impl(params, in_qs, stats, np.int16, **kwargs)
