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
from copy import deepcopy

import numpy as np

from nntool.graph.types import (GlobalAveragePoolNode, GlobalMaxPoolNode,
                                GlobalPoolingNodeBase, GlobalSumPoolNode)
from nntool.quantization.multiplicative.scaling_qtypes import \
    MultMulBiasScaleQType
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.quantizer_options import (ALLOW_ASYMMETRIC_OUT_OPTION,
                                                   FORCE_AVERAGEPOOL_POW2)
from nntool.quantization.unified_quantization_handler import (
    in_qs_constraint, option_constraint, options, out_qs_constraint,
    params_type)

from ..mult_quantization_handler import MultQuantizionHandler

LOG = logging.getLogger('nntool.' + __name__)

USED_BITS = {
    np.int8: 7,
    np.int16: 15,
    np.uint8: 8,
    np.uint16: 16
}


@options(
    ALLOW_ASYMMETRIC_OUT_OPTION
)
@params_type(GlobalMaxPoolNode)
@in_qs_constraint({'dtype': set([np.int8])})
@out_qs_constraint({'dtype': set([np.int8, np.int32])})
class GlobalPoolingMultMax(MultQuantizionHandler):

    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        # copy in_qs because we may modify it
        # in_qs = cls.force_symmetric(in_qs)

        force_out_qs, _ = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]
        in_q = in_qs[0]

        if force_out_q:
            if force_out_q.zero_point != in_q.zero_point:
                if force_out_q.zero_point == 0:
                    in_qs = cls.force_symmetric(in_qs)
                    if in_qs is None:
                        return None
                else:
                    return None
            o_q = force_out_q
            LOG.debug('node %s output forced to range %s/%s  %s',
                      params.name, o_q.min, o_q.max, "asymmetric" if o_q.asymmetric else "symmetric")
        else:
            o_q = deepcopy(in_q)

        # TODO - This could be eliminated since not actually used by kernel
        scale_mul_biases_q = MultMulBiasScaleQType(dtype=np.uint8)
        scale_mul_biases_q.scale = in_q.scale/(o_q.scale * 2**7)
        cls.check_order(params, [['c', 'h', 'w']], [['c', 'h', 'w']])
        return QRec.scaled(in_qs=[in_q],
                           out_qs=[o_q],
                           scale_mul_biases_q=scale_mul_biases_q
                           )

# pylint: disable=arguments-differ
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs, **kwargs):
        _, dtype = cls.get_mult_opts(**kwargs)
        opts = kwargs.get('opts', {})
        return [QType.from_min_max_sq(*stats.get_range_in(idx, dtype=dtype),
                                      dtype=dtype,
                                      asymmetric=opts['allow_asymmetric_out'])
                if dim is not None else None
                for idx, dim in enumerate(params.in_dims)]


class GlobalPoolingMultAverageBase(MultQuantizionHandler):

    @classmethod
    def _quantize_impl(cls, params, in_qs, stats, out_dtype, **kwargs):
        # copy in_qs because we may modify it
        # in_qs = cls.force_symmetric(in_qs)
        in_qs = in_qs.copy()
        opts = kwargs.get('opts', {})
        fusion = kwargs.get('fusion', None)

        force_out_qs, _ = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]
        do_scale = not opts.get('force_averagepool_pow2')

        in_qs = cls.force_symmetric(in_qs, dtype=out_dtype)
        if in_qs is None:
            return None

        in_q = in_qs[0]

        if force_out_q:
            if force_out_q.zero_point != in_q.zero_point:
                if force_out_q.zero_point == 0:
                    in_qs = cls.force_symmetric(in_qs)
                    if in_qs is None:
                        return None
                else:
                    return None
            o_q = force_out_q
            LOG.debug('node %s output forced to range %s/%s  %s',
                      params.name, o_q.min, o_q.max, "asymmetric" if o_q.asymmetric else "symmetric")
            if not do_scale:
                in_q = deepcopy(o_q)
        else:
            if do_scale:
                # scaling needs to be based on stats and zero point of input
                # TODO - Allow asymmetric
                o_q = QType.from_min_max_sq(*stats.get_range_out(0, dtype=out_dtype),
                                            dtype=out_dtype,
                                            asymmetric=False)  # opts.get('allow_asymmetric_out'))
            else:
                o_q = deepcopy(in_q)

        cache_params = {'do_scale': do_scale}
        # count_bits = math.ceil(math.log2(params.pool_size))
        # min(max(0, int(31 - (USED_BITS[in_q.dtype] + count_bits))), count_bits)
        cache_params['shift'] = 7
        cls.check_order(params, [['c', 'h', 'w']], [['c', 'h', 'w']])

        if do_scale:
            if in_q.dtype == np.uint8:
                in_zp = in_q.zero_point - (1 << 7)
            elif in_q.dtype == np.uint16:
                in_zp = in_q.zero_point - (1 << 15)
            else:
                in_zp = in_q.zero_point
            in_zp = int(in_zp)

            cache_params['scale_mul_biases_q'] = MultMulBiasScaleQType(
                dtype=np.uint8)
            scale_adjust = in_q.scale/o_q.scale
            cache_params['scale_mul_biases_q'].scale = scale_adjust / \
                (2**cache_params['shift'])
            cache_params['zp_adjust'] = int(-scale_adjust *
                                            in_zp + o_q.zero_point + 0.5)

        return QRec.scaled(
            in_qs=[in_q],
            out_qs=[o_q],
            **cache_params
        )

# pylint: disable=arguments-differ
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs, **kwargs):
        _, dtype = cls.get_mult_opts(**kwargs)
        return [QType.from_min_max_sq(*stats.get_range_in(idx, dtype=dtype),
                                      dtype=dtype,
                                      asymmetric=False)  # opts.get('allow_asymmetric_out'))
                if dim is not None else None
                for idx, dim in enumerate(params.in_dims)]


# @options(
#     # ALLOW_ASYMMETRIC_OUT_OPTION,
#     FORCE_AVERAGEPOOL_POW2
# )
@params_type(GlobalAveragePoolNode)
@in_qs_constraint({'dtype': {np.int8}})
@out_qs_constraint({'dtype': {np.int8, np.int32}})
@option_constraint(sq_bits={8, None})
class GlobalPoolingMultAverageInt8(GlobalPoolingMultAverageBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return super()._quantize_impl(params, in_qs, stats, np.int8, **kwargs)


# @options(
#     # ALLOW_ASYMMETRIC_OUT_OPTION,
#     FORCE_AVERAGEPOOL_POW2
# )
@params_type(GlobalAveragePoolNode)
@in_qs_constraint({'dtype': {np.int16}})
@out_qs_constraint({'dtype': {np.int16, np.int32}})
@option_constraint(sq_bits={16})
class GlobalPoolingMultAverageInt16(GlobalPoolingMultAverageBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return super()._quantize_impl(params, in_qs, stats, np.int16, **kwargs)

# @options(
#     ALLOW_ASYMMETRIC_OUT_OPTION,
#     FORCE_AVERAGEPOOL_POW2
# )
# @params_type(GlobalAveragePoolNode)
# @in_qs_constraint({'dtype': set([np.uint16])})
# @out_qs_constraint({'dtype': set([np.uint16, np.int32])})
# class GlobalPoolingMultAverageUInt16(GlobalPoolingMultAverageBase):
#     @classmethod
#     def _quantize(cls, params, in_qs, stats, **kwargs):
#         super()._quantize(params, in_qs, stats, np.uint16, **kwargs)


@params_type(GlobalSumPoolNode)
@in_qs_constraint({'dtype': set([np.int8])})
@out_qs_constraint({'dtype': set([np.int8, np.int32])})
class GlobalPoolingMultSum(MultQuantizionHandler):

    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        # copy in_qs because we may modify it
        # in_qs = cls.force_symmetric(in_qs)
        in_qs = in_qs.copy()
        opts = kwargs.get('opts', {})
        fusion = kwargs.get('fusion', None)

        force_out_qs, out_dtype = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]
        in_q = in_qs[0]

        if force_out_q:
            if force_out_q.zero_point != in_q.zero_point:
                if force_out_q.zero_point == 0:
                    in_qs = cls.force_symmetric(in_qs)
                    if in_qs is None:
                        return None
                else:
                    return None
            o_q = force_out_q
            LOG.debug('node %s output forced to range %s/%s  %s',
                      params.name, o_q.min, o_q.max, "asymmetric" if o_q.asymmetric else "symmetric")
            if isinstance(params, GlobalMaxPoolNode):
                in_q = QType(scale=o_q.scale,
                             zero_point=o_q.zero_point, dtype=in_q.dtype)
        else:
            # cls.check_valid_ranges(params, stats, idx=0, dirs='in')
            # in_qs = cls.force_symmetric(in_qs)
            # if in_qs is None:
            #     return None
            in_q = in_qs[0]

            # scaling needs to be based on stats and zero point
            o_q = QType.from_min_max_sq(*stats.get_range_out(0, dtype=out_dtype),
                                        dtype=out_dtype,
                                        asymmetric=False)

        cls.check_order(params, [['c', 'h', 'w']], [['c', 'h', 'w']])
        scale_mul_biases_q = MultMulBiasScaleQType(dtype=np.uint8)
        scale_mul_biases_q.scale = in_q.scale/o_q.scale
        return QRec.scaled(in_qs=[in_q],
                           out_qs=[o_q],
                           scale_mul_biases_q=scale_mul_biases_q
                           )

# pylint: disable=arguments-differ
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs, **kwargs):
        _, dtype = cls.get_mult_opts(**kwargs)
        return [QType.from_min_max_sq(*stats.get_range_in(idx, dtype=dtype),
                                      dtype=dtype,
                                      asymmetric=False)
                if dim is not None else None
                for idx, dim in enumerate(params.in_dims)]
