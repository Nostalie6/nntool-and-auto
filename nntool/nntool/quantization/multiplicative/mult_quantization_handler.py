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

from typing import Sequence
import numpy as np
from nntool.quantization.qtype import QType
from nntool.quantization.quantizer_options import SQBITS_OPTION_DEFAULT_8

from ..unified_quantization_handler import QuantizionHandler, options, scheme


#pylint: disable=abstract-method
@options(
    SQBITS_OPTION_DEFAULT_8
)
@scheme('SQ8')
class MultQuantizionHandler(QuantizionHandler):
    BITS_TO_DTYPE = {
        8: np.int8,
        16: np.int16
    }
    DEFAULT_DTYPE = np.int8
    ASYMMETRIC = False

    @classmethod
    def get_mult_opts(cls, **kwargs):
        force_out_qs = kwargs.get('force_out_qs', None)
        opts = kwargs.get('opts', {})
        bits = opts.get('sq_bits', 8)
        return force_out_qs, cls.BITS_TO_DTYPE[bits]

    @classmethod
    def force_qtype(cls, in_qs, force_symmetric=False, idx=None, dtype=None, min_max=None):
        res_qs = []
        for in_q_idx, in_q in enumerate(in_qs):
            if in_qs is None or idx is not None and idx != in_q_idx:
                res_qs.append(in_q)
                continue
            update = False
            if force_symmetric and in_q.asymmetric:
                # you need to change scale to change zero point
                if in_q.forced_zero_point or in_q.forced_scale:
                    return None
                update = True
            if dtype is not None and dtype != in_q.dtype:
                if in_q.forced_dtype:
                    return None
                update = True
            if min_max is not None:
                min_val, max_val = min_max[in_q_idx]
                if (np.any(in_q.min_val != min_val) or np.any(in_q.max_val != max_val)):
                    update = True
            if update:
                this_dtype = in_q.dtype if dtype is None else dtype
                if min_max is None:
                    min_val, max_val = in_q.min_val, in_q.max_val
                in_q = QType.from_min_max_sq(min_val, max_val,
                                             asymmetric=not force_symmetric and in_q.asymmetric,
                                             dtype=this_dtype)
                if force_symmetric:
                    in_q.set_forced('zero_point')
            res_qs.append(in_q)
        return res_qs

    @classmethod
    def force_symmetric(cls, in_qs, idx=None, dtype=None, min_max=None):
        return cls.force_qtype(in_qs, force_symmetric=True, idx=idx, dtype=dtype, min_max=min_max)

    @classmethod
    def force_symmetric_and_dtype(cls, in_qs, dtype=None, idx=None, min_max=None):
        return cls.force_symmetric(in_qs, idx=idx, dtype=dtype, min_max=min_max)

    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs: Sequence[QType], default_dtype=None, **kwargs):
        if default_dtype is None:
            default_dtype = cls.DEFAULT_DTYPE
        ranges = [
            (in_qs[idx].min_val, in_qs[idx].max_val) if in_qs and in_qs[idx] and not in_qs[idx].is_floating else stats.get_range_in(idx, dtype=default_dtype)
            if dim is not None else None
            for idx, dim in enumerate(params.in_dims)
        ]
        return [QType.from_min_max_sq(*ranges[idx],
                                      dtype=default_dtype,
                                      asymmetric=cls.can_handle_asymmetric_input(params, **kwargs))
                if dim is not None else None
                for idx, dim in enumerate(params.in_dims)]

    @classmethod
    def can_handle_asymmetric_input(cls, params, **kwargs):
        return False

    @staticmethod
    def calculate_bias_offset(params, biases_dim, in_q, weights_node, weights_q, o_q, mul_biases_q=None, axis=None):
        # calculate bias offset in filter like kernels
        # (O - Zo) = SxSw/So * (sum( (X-Zx) * (W-Zw) ) + B) = 
        #          = SxSw/So * (sum( X * (W - Zw) ) - sum( Zx * (W-Zw) ) - sum( Zx * Zw ) + B)
        #                                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        #                                                           offset
        if axis is None:
            axis = tuple([idx for idx in range(len(params.filter_dim.actual_shape)) if idx !=
                          params.filter_dim.get_order_idx('out_c')])
        bias_offset = np.zeros((biases_dim, ), dtype=np.int32)

        if in_q.zero_point != 0:
            # input zero correction is sum(W * Zin) by out_c if weights are channel scaled
            bias_offset -= np.sum(np.multiply(in_q.zero_point,
                                              weights_node.value_as(weights_q).astype(
                                                  np.int32) - weights_q.zero_point,
                                              dtype=np.int32),
                                  dtype=np.int32,
                                  axis=axis)
        if o_q and o_q.zero_point != 0:
            # output zero correction is So/(Si * Sw) * Zo by out_c if weights are channel scaled
            if mul_biases_q is None:
                scale = o_q.scale / (in_q.scale * weights_q.scale)
            else:
                err_set = np.geterr()
                np.seterr(divide='ignore')
                norms = mul_biases_q.qnorms + mul_biases_q.pre_normalization
                scale = np.where(mul_biases_q.qbiases == 0, 0.0, 2.0**(norms) / mul_biases_q.qbiases)
                np.seterr(**err_set)
            bias_offset += np.floor((o_q.zero_point *
                                     scale) + 0.5).astype(np.int32)
        if np.all(bias_offset == 0):
            return None
        return bias_offset
