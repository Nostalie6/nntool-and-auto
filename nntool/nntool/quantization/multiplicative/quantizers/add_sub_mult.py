# Copyright (C) 2020, 2021, 2022  GreenWaves Technologies, SAS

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

from copy import deepcopy
from typing import Sequence

import numpy as np
from nntool.graph.types import MatrixAddNode, MatrixSubNode
from nntool.quantization.multiplicative.scaling_qtypes import MultMulBiasScaleQType
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.unified_quantization_handler import (in_qs_constraint,
                                                       out_qs_constraint,
                                                       params_type, options)
from nntool.quantization.quantizer_options import *

from ..mult_quantization_handler import MultQuantizionHandler


@options(
    FORCE_SAME_IN_Q,
    FORCE_MATADD_QUANTIZED_INDEX,
)
class AddSubMultBase(MultQuantizionHandler):
    @classmethod
    def _quantize_sw(cls, params, in_qs, stats, inout_dtype, asym=False, **kwargs):
        force_out_qs, out_dtype = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]
        opts = kwargs.get('opts', {})
        # NOTE: The autotiler kernel scales and clips after the operation and before the
        # activation so there is no change if this is in a fusion or not
        scaled_idx = params.force_quantized_index if isinstance(
            params, MatrixAddNode) and params.force_quantized_index is not None else \
                opts.get('force_matadd_quantized_index')
        if not asym:
            in_qs = cls.force_qtype(in_qs, dtype=inout_dtype, force_symmetric=not asym)

        if in_qs is None:
            return None

        same_in_q = False
        # If dtype is the same for all the inputs and option is set try to force same in_q for all and not float
        if len(set([in_q.dtype for in_q in in_qs])) == 1 and opts.get('force_same_in_q'):
            if scaled_idx is not None:
                max_scale_idx = scaled_idx
            else:
                max_scale_idx = max(
                    [(idx, in_q.scale) for idx, in_q in enumerate(in_qs)], key=lambda x: x[1])[0]
            in_qs = [deepcopy(in_qs[max_scale_idx]) for _ in in_qs]
            same_in_q = True

        if force_out_q:
            o_q = deepcopy(force_out_q)
            if (o_q.asymmetric and not asym) or o_q.dtype != inout_dtype:
                return None
            # important to set ne16 here so the o_q matches the force_out_q since
            # this attribute is not copied by deepcopy
            if force_out_q.attr.ne16:
                o_q.attr.ne16 = True
        else:
            # cls.check_valid_ranges(params, stats, idx=0, dirs='out')
            o_q = QType.from_min_max_sq(
                *stats.get_range_out(0, dtype=inout_dtype),
                dtype=inout_dtype,
                asymmetric=asym,
                dont_copy_attr=['ne16'],
                ne16=asym)
        if asym:
            o_q.set_forced(flags=['dtype'])
            in_qs = [in_q.set_forced(flags=['dtype']) for in_q in in_qs]
        else:
            o_q.set_forced(flags=['dtype', 'zero_point'])
            in_qs = [in_q.set_forced(flags=['dtype', 'zero_point'])
                     for in_q in in_qs]
        qrec = QRec.scaled(in_qs=in_qs, out_qs=[o_q], ne16=asym)

        if scaled_idx is None:
            scaled_idx = (1 if qrec.in_qs[1].scale >
                          qrec.in_qs[0].scale else 0)
        qrec.cache['scaled_idx'] = scaled_idx

        not_scaled_idx = 0 if scaled_idx else 1
        scale_mul_biases_q = qrec.cache['scale_mul_biases_q'] = MultMulBiasScaleQType(
            dtype=np.uint8)
        scale_mul_biases_q.scale = qrec.in_qs[not_scaled_idx].scale / \
            qrec.out_qs[0].scale

        scale_in_mul_biases_q = qrec.cache['scale_in_mul_biases_q'] = MultMulBiasScaleQType(
            dtype=np.uint8)
        scale_in_mul_biases_q.scale = qrec.in_qs[scaled_idx].scale / \
            qrec.in_qs[not_scaled_idx].scale

        if qrec.in_qs[0].zero_point or qrec.in_qs[1].zero_point or qrec.out_qs[0].zero_point:
            # (C - Zc)*Sc = (A - Za)*Sa + (B - Zb)*Sb =
            # C = Sa/Sc*(A + B*Sb/Sa - Za - Zb*Sb/Sa) + Zc =
            #   = Sa/Sc*(A + B*Sb/Sa) + (Zc - Sa/Sc*(Za + Zb*Sb/Sa))
            #                           |---------- bias ----------|
            # add_bias = (
            #     qrec.out_qs[0].zero_point - qrec.cache['scale_mul_biases_q'].scale *
            #     (qrec.in_qs[not_scaled_idx].zero_point +
            #      scale_in_mul_biases_q.scale * qrec.in_qs[scaled_idx].zero_point)
            # )
            sa_over_sc_scale = scale_mul_biases_q.qbiases * 2.0**(-scale_mul_biases_q.qnorms)
            sb_over_sa_scale = scale_in_mul_biases_q.qbiases * 2.0**(-scale_in_mul_biases_q.qnorms)
            add_bias = (
                qrec.out_qs[0].zero_point - sa_over_sc_scale * (
                    qrec.in_qs[not_scaled_idx].zero_point + sb_over_sa_scale * qrec.in_qs[scaled_idx].zero_point)
            )
        else:
            add_bias = 0

        qrec.cache['add_bias_offset'] = np.round(add_bias).astype(np.int16)
        qrec.cache['same_in_q'] = same_in_q
        return qrec

#pylint: disable=arguments-differ
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs: Sequence[QType], **kwargs):
        _, dtype = cls.get_mult_opts(**kwargs)
        return super()._get_in_qs_from_stats(params, stats, in_qs, default_dtype=dtype, **kwargs)


@params_type(MatrixAddNode, MatrixSubNode)
@in_qs_constraint({'dtype': np.int8},
                  {'dtype': np.int8})
@out_qs_constraint({'dtype': np.int8})
class AddSubMult8x8(AddSubMultBase):
    DEFAULT_DTYPE = np.int8
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, np.int8, **kwargs)


@params_type(MatrixAddNode, MatrixSubNode)
@in_qs_constraint({'dtype': np.int16},
                  {'dtype': np.int16})
@out_qs_constraint({'dtype': np.int16})
class AddSubMult16x16(AddSubMultBase):
    DEFAULT_DTYPE = np.int16
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, np.int16, **kwargs)


@params_type(MatrixAddNode, MatrixSubNode)
@in_qs_constraint({'dtype': np.uint8},
                  {'dtype': np.uint8})
@out_qs_constraint({'dtype': np.uint8})
class AddSubMultu8xu8(AddSubMultBase):
    DEFAULT_DTYPE = np.uint8
    ASYMMETRIC = True
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, np.uint8, asym=True, **kwargs)

@params_type(MatrixAddNode, MatrixSubNode)
@in_qs_constraint({'dtype': np.uint16},
                  {'dtype': np.uint16})
@out_qs_constraint({'dtype': np.uint16})
class AddSubMultu16xu16(AddSubMultBase):
    DEFAULT_DTYPE = np.uint16
    ASYMMETRIC = True
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, np.uint16, asym=True, **kwargs)
