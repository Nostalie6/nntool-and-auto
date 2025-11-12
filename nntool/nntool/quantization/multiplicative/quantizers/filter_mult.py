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
from nntool.graph.types import Conv2DNode, FusionInputNode, LinearNode, DepthSeparableConvFusionNode
from nntool.graph.types.conv2d import Conv2DBase
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.graph.types.tensor_arithmetic import MatMulTransposedNode
from nntool.quantization.multiplicative.quantizers.rnn_mult_ne16 import \
    limit_input_precision
from nntool.quantization.multiplicative.scaling_qtypes import \
    MultMulBiasScaleQType
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.quantizer_options import *
from nntool.quantization.unified_quantization_handler import (
    in_qs_constraint, option_constraint, options, out_qs_constraint,
    params_type, priority)
from nntool.utils.stats_funcs import count_bits

from ..mult_quantization_handler import MultQuantizionHandler

LOG = logging.getLogger('nntool.' + __name__)

AT_SW_KER_IN_ORDER = [['c', 'h', 'w'], ['out_c', 'in_c', 'h', 'w'], ['out_c']]
AT_SW_KER_OUT_ORDER = [['c', 'h', 'w']]
AT_SW_KER_HWC_IN_ORDER = [['h', 'w', 'c'], [
    'out_c', 'h', 'w', 'in_c'], ['out_c']]
AT_SW_KER_HWC_OUT_ORDER = [['h', 'w', 'c']]
AT_NE16_KER_IN_ORDER = [['h', 'w', 'c'], [
    'out_c', 'in_c', 'h', 'w'], ['out_c']]
AT_NE16_KER_OUT_ORDER = [['h', 'w', 'c']]


def can_ne16(params, G=None, cur_G=None, fusion=None, **kwargs):
    if not isinstance(params, (Conv2DBase, LinearNode, MatMulTransposedNode)):
        return False
    if isinstance(params, Conv2DBase):
        if (params.is_depthwise_conv() and (
            params.filter_dim.w != 3 or
            params.filter_dim.h != 3 or
            params.dilation.w != 1 or
            params.dilation.h != 1 or
            params.stride.w != params.stride.h or
            params.stride.w not in [1, 2])):
            return False
        if params.groups > 1 and not params.is_depthwise_conv():
            return False
    elif isinstance(params, MatMulTransposedNode):
        in_nodes = [edge.from_node for edge in cur_G.indexed_in_edges(params)]
        if fusion:
            fusion_in_nodes = [
                edge.from_node for edge in G.indexed_in_edges(fusion)]
            in_nodes = [fusion_in_nodes[node.idx] if isinstance(node, FusionInputNode) else node
                        for node in in_nodes]
        if not isinstance(in_nodes[1], ConstantInputNode):
            return False
    return True


def check_option(option, val):
    if isinstance(option, set):
        return val in option
    return val == option


def check_filter_options(is_ne16, input_size, output_size, only_dw=False):
    def check_options(params, opts=None, **kwargs):
        if only_dw and (isinstance(params, Conv2DBase) and not params.is_depthwise_conv()):
            return False
        if not check_option(input_size, opts.get('force_input_size')):
            return False
        if not check_option(output_size, opts.get('force_output_size')):
            return False
        if opts.get('force_ne16'):
            return is_ne16
        if not (opts.get('use_ne16') or opts.get('use_ne16_im2col')):
            return not is_ne16
        return is_ne16 == can_ne16(params, **kwargs)
    return check_options


@options(
    CONST_CLIP_TYPE_OPTION,
    QUANTIZED_DIMENSION_OPTION,
    NARROW_WEIGHTS_OPTION,
    W_QTYPE_FROM_IMPORT_OPTION,
    NE16_WEIGHT_BITS_OPTION,
    USE_NE16_OPTION,
    USE_NE16_IM2COL_OPTION,
    USE_NE16_IM2COL_SEQ_OPTION,
    NE16_MODE16_PREBIAS_OPTION,
    NE16_FORCE_1D_COMPOSITION,
    FORCE_NE16_OPTION,
    ALLOW_ASYMMETRIC_OUT_OPTION,
    FORCE_INPUT_SIZE_OPTION,
    FORCE_OUTPUT_SIZE_OPTION,
    HWC_OPTION,
    MAX_PRECISION_LIMIT_OPTION,
    NE16_CORES_SEQUENTIAL,
    FORCE_WQTYPE,
)
# pylint: disable=abstract-method
class FilterMultBase(MultQuantizionHandler):
    @classmethod
    def get_quantized_dimension(cls, params, opts):
        if opts['quantized_dimension'] == 'tensor':
            return None
        elif opts['quantized_dimension'] == 'channel':
            return params.filter_dim.get_order_idx('out_c')
        return None

    @classmethod
    def get_weights_node(cls, G, params, fusion):
        node = fusion if fusion else params
        edges = G.indexed_in_edges(node.name)
        if fusion and isinstance(fusion, DepthSeparableConvFusionNode):
            if len(edges) != 5:
                raise ValueError(f"didn't find 5 input edges on {node.name}")
            if params == fusion.first_conv:
                return edges[1].from_node
            else:
                return edges[3].from_node
        if len(edges) != 3:
            raise ValueError(f"didn't find 3 input edges on {node.name}")
        return edges[1].from_node

    @classmethod
    def get_biases_node(cls, G, params, fusion):
        node = fusion if fusion else params
        edges = G.indexed_in_edges(node.name)
        if fusion and isinstance(fusion, DepthSeparableConvFusionNode):
            if len(edges) != 5:
                raise ValueError(f"didn't find 5 input edges on {node.name}")
            if params == fusion.first_conv:
                return edges[2].from_node
            else:
                return edges[4].from_node
        if len(edges) != 3:
            raise ValueError(f"didn't find 3 input edges on {node.name}")
        return edges[2].from_node

    # @classmethod
    # def get_min_max(cls, fusion, stats, all_stats, params):
    #     min_val, max_val = None, None
    #     if fusion:
    #         # activation directly after filter
    #         if fusion.fusion_type in ['conv_active_pool', 'conv_active']:
    #             act_node = fusion.contained_nodes()[1]
    #         # activation after pool layer - if max will be swapped to conv_active_pool
    #         elif fusion.fusion_type == 'conv_pool_active' and fusion.contained_nodes()[1].pool_type == 'max':
    #             act_node = fusion.contained_nodes()[2]
    #         else:
    #             act_node = None
    #         if act_node:
    #             if isinstance(act_node, HSigmoidNode):
    #                 # Hard sigmoid implements a RELU, be sure 6 can be represented
    #                 min_val, max_val = 0, 6
    #             elif isinstance(act_node, SigmoidNode):
    #                 # Guarantee Q12 input to sigmoid
    #                 min_val, max_val = -8, 8
    #             elif isinstance(act_node, ReluNode):
    #                 # Take stats from activation after the convolution
    #                 stats = all_stats.get((fusion.name, act_node.name))

    #     if min_val is None or max_val is None:
    #         min_val, max_val = stats.get_range_out(0)
    #     return min_val, max_val

class FilterSWMultBase(FilterMultBase):
    @classmethod
    def _quantize_sw(cls, params, in_qs, stats, in_dtype, out_dtype, **kwargs):
        # copy in_qs because we may modify it
        in_qs = in_qs.copy()
        opts = kwargs.get('opts', {})
        fusion = kwargs.get('fusion', None)
        LOG.debug('selecting SQ8 software kernel filter quantizer')
        force_out_qs, _ = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]
        G = kwargs['G']
        in_q = in_qs[0]
        input_bits = 16 if in_dtype in (np.uint16, np.int16) else 8

        if not in_q.symmetric and (not opts['allow_asymmetric_out'] or ((isinstance(params, Conv2DBase) and params.padding.has_padding))):
            in_q = QType.from_min_max_sq(
                *stats.get_range_in(0, dtype=in_dtype),
                dtype=in_dtype)
        # if not forced we can try asymmetric
        # elif (opts['allow_asymmetric_out'] and isinstance(params, Conv2DBase) and not in_q.forced and
        #       not in_q.symmetric and not params.padding.has_padding):
        #     in_q = QType.from_min_max_sq(
        #         *stats.get_range_in(0),
        #         dtype=in_dtype,
        #         asymmetric=True)

        if opts['weight_bits'] != 8:
            LOG.warning(
                f'{params.name} sub byte weights quantization requested but NE16 kernel not selected')
        weights_node = cls.get_weights_node(G, params, fusion)
        # may be a quantizer in which case fail in this direction at elimination
        if not isinstance(weights_node, ConstantInputNode):
            return None
        if weights_node.imported_quantized_qtype:
            weights_q = weights_node.imported_quantized_qtype
            if weights_q.dtype != np.int8:
                weights_q = QType(
                    scale=weights_q.scale,
                    min_val=weights_q.min_val,
                    max_val=weights_q.max_val,
                    dtype=np.int8,
                    quantized_dimension=cls.get_quantized_dimension(params, opts)
                )
        elif opts["force_wqtype"]:
            weights_q = deepcopy(opts["force_wqtype"])
        else:
            weights_q = QType.from_array_sq(arr=weights_node.dqvalue,
                                            quantized_dimension=cls.get_quantized_dimension(
                                                params, opts),
                                            dtype=np.int8, narrow_range=opts['narrow_weights'],
					    clip_type=opts['const_clip_type'])

        if input_bits > 8:
            in_q = limit_input_precision(
                params, input_bits, in_q, params.filter_dim.sz,
                opts['narrow_weights'], 8,
                opts.get('max_precision_limit',
                         MAX_PRECISION_LIMIT_OPTION['default']),
                out_ranges=[stats.get_range_out(0, bits=opts.get('force_output_size', 8))],
                w_qs=[weights_q])

        # assert in_q.dtype == in_dtype

        # min_val, max_val = cls.get_min_max(
        #     fusion, stats, kwargs['all_stats'], params)

        if force_out_q:
            o_q = force_out_q
            # can't be forced to something not in_out_dtype or int32
            if o_q.dtype != out_dtype and o_q.dtype != np.int32:
                return None
            LOG.debug(f'node {params.name} output forced to range {o_q.min}/{o_q.max} '
                      f'{"asymmetric" if o_q.asymmetric else "symmetric"}')
        else:
            out_bits = 8 if out_dtype in [np.uint8, np.int8] else 16
            min_val, max_val = stats.get_range_out(0, bits=out_bits)
            o_q = QType.from_min_max_sq(min_val=min_val,
                                        max_val=max_val,
                                        dtype=out_dtype,
                                        asymmetric=opts['allow_asymmetric_out'])
        biases_node = cls.get_biases_node(G, params, fusion)
        biases_scale = weights_q.scale * in_q.scale

        # adjust to real bias size if output channels are repeated
        adjusted = False
        grouped_outs = (isinstance(params, Conv2DBase) and
                        not params.is_depthwise_conv() and
                        params.filt_out_c_per_group is None and
                        params.groups > 1)
        if grouped_outs:
            biases_scale = np.repeat(biases_scale, params.groups)
        max_int32 = np.iinfo(np.int32).max
        bias_overflow = np.abs(biases_node.dqvalue / biases_scale) > max_int32
        if np.any(bias_overflow):
            if grouped_outs:
                bias_overflow = np.logical_or.reduce(np.split(bias_overflow, params.groups))
                biases_scale = biases_scale[0:params.groups]
            weights_scales = weights_q.scale
            weights_scales[bias_overflow] = 1
            weights_q.scale = weights_scales
            adjusted = True

        if adjusted:
            biases_scale = weights_q.scale * in_q.scale
            if grouped_outs:
                biases_scale = np.repeat(biases_scale, params.groups)

        biases_q = QType(
            dtype=np.int32, scale=biases_scale, quantized_dimension=0)

        # calculate bias offset - this will be added to the bias in the kernel
        # it is already in quantized form
        #biases_q.offset = FilterMultNE16Base.calculate_bias_offset(
        #    params, params.filter_dim.out_c, in_q, weights_node, weights_q, o_q, None)
        #biases_q_values = biases_q.quantize(biases_node.dqvalue)
        #biases_q_values[biases_q_values == 0] = 1
        #biases_bits = count_bits(biases_q_values)
        #max_accum_bits = np.maximum((np.ceil(np.log2(params.filter_dim.sz)) + 7 + 7), biases_bits)

        range_out = stats.get_stats_key("range_out")[0]
        if range_out.get("per_axis"):
            range_out = range_out["per_axis"][params.out_dims[0].get_order_idx("c")]
            if len(range_out['min']) != len(biases_q.scale):
               # range_out = stats.get_stats_key("range_out")[0]
                LOG.warning("range collected before adjust and probably the per-axis are in a wrong order")
                range_out = stats.get_stats_key("range_out")[0]

        max_accum_bits = np.maximum(
            count_bits(np.round(range_out['min'] / biases_q.scale) + 1e-6),
            count_bits(np.round(range_out['max'] / biases_q.scale) + 1e-6)
        )

        # if grouped_outs:
        #     max_accum_bits = np.minimum.reduce(np.split(max_accum_bits, params.groups))

        available_bits = 31 - max_accum_bits
        mul_biases_q = MultMulBiasScaleQType(
            dtype=np.uint8,
            available_bits=available_bits,
            scale=biases_scale / o_q.scale
        )

        if input_bits > 8:
            prenorm = min(np.min(np.min(mul_biases_q.qnorms)), 8)
        else:
            prenorm = 0
        mul_biases_q.pre_normalization = prenorm

        # recalculate bias offset now that qbiases and qnorms are defined in the mulbias
        offset = cls.calculate_bias_offset(
            params, params.out_dims[0].c, in_q, weights_node, weights_q, o_q, mul_biases_q)
        # if grouped_outs:
        #     offset = np.repeat(offset, params.groups)
        biases_q.offset = offset

        if not (opts['allow_asymmetric_out'] or force_out_q or biases_q.offset is None):
            raise ValueError(
                f'bias offset is set but asymmetric is disallowed in {params.name}')

        # o_q.set_forced(flags=['dtype'])
        # in_q.set_forced(flags=['dtype'])
        if isinstance(params, Conv2DBase) and params.padding.has_padding:
            in_q.set_forced(flags=['zero_point'])

        if opts['hwc']:
            cls.check_order(params, AT_SW_KER_HWC_IN_ORDER,
                            AT_SW_KER_HWC_OUT_ORDER)
        else:
            cls.check_order(params, AT_SW_KER_IN_ORDER, AT_SW_KER_OUT_ORDER)

        # returning the new weights and biases qs will force backprop
        return QRec.scaled(in_qs=[in_q, weights_q, biases_q],
                           out_qs=[o_q],
                           acc_q=biases_q,
                           calc_q=biases_q,
                           mul_biases_q=mul_biases_q)

    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs, **kwargs):
        opts = kwargs['opts']
        force_input_size = opts.get('force_input_size')
        if force_input_size is None:
            force_input_size = 8
        in_dtype = np.int8 if force_input_size == 8 else np.int16
        # in_dtype = np.int8
        return [QType.from_min_max_sq(
            *stats.get_range_in(idx, dtype=in_dtype),
            dtype=in_dtype,
            asymmetric=in_qs and in_qs[idx].asymmetric and cls.can_handle_asymmetric_input(params, **kwargs))
            if dim is not None else None
            for idx, dim in enumerate(params.in_dims)]

    @classmethod
    def can_handle_asymmetric_input(cls, params, **kwargs):
        if isinstance(params, LinearNode):
            return True
        return not params.padding.has_padding


@params_type(LinearNode, Conv2DBase)
@in_qs_constraint({'dtype': np.int8})
@out_qs_constraint({'dtype': set([np.int8, np.int32])})
@option_constraint(check_filter_options(False, input_size={8, None}, output_size={8, None}))
class FilterSWMult8x8(FilterSWMultBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, np.int8, np.int8, **kwargs)


@params_type(LinearNode, Conv2DBase)
@in_qs_constraint({'dtype': np.int8})
@out_qs_constraint({'dtype': set([np.uint8, np.int32])})
@priority(2)
@option_constraint(check_filter_options(False, input_size={8, None}, output_size={8, None}))
class FilterSWMult8xu8(FilterSWMultBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, np.int8, np.uint8, **kwargs)

@params_type(LinearNode, Conv2DBase)
@in_qs_constraint({'dtype': np.int8})
@out_qs_constraint({'dtype': set([np.uint16, np.int32])})
@option_constraint(check_filter_options(False, input_size={8, None}, output_size={16}))
class FilterSWMultOut16(FilterSWMultBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, np.int8, np.uint16, **kwargs)

@params_type(Conv2DBase)
@in_qs_constraint({'dtype': np.int16})
@out_qs_constraint({'dtype': set([np.int16, np.int32])})
@option_constraint(check_filter_options(False, input_size={16, None}, output_size={16}, only_dw=True))
class FilterSWMult16x8_16(FilterSWMultBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, np.int16, np.int16, **kwargs)

@params_type(Conv2DBase)
@in_qs_constraint({'dtype': np.int16})
@out_qs_constraint({'dtype': set([np.uint16, np.int32])})
@priority(2)
@option_constraint(check_filter_options(False, input_size={16, None}, output_size={16}, only_dw=True))
class FilterSWMult16x8_u16(FilterSWMultBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_sw(params, in_qs, stats, np.int16, np.uint16, **kwargs)

class FilterMultNE16Base(FilterMultBase):
    @classmethod
    def _quantize_ne16(cls, params, in_qs, stats, input_dtype, out_dtype, out_signed_default=False, **kwargs):
        # copy in_qs because we may modify it
        in_qs = deepcopy(in_qs)
        input_bits = 16 if input_dtype in (np.uint16, np.int16) else 8
        opts = kwargs['opts']
        fusion = kwargs.get('fusion', None)
        LOG.debug('selecting USQ8 NE16 kernel filter quantizer')
        force_out_qs, _ = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]
        G = kwargs['G']
        preset_bias = input_bits == 16 #and opts["ne16_mode16_prebias"]
        is_1d_not_padded = isinstance(params, Conv2DNode) and \
                           (params.filter_dim.h == 1) and \
                           (params.filter_dim.w > 1) and \
                           (not params.padding.has_padding) and \
                           (params.dilation.w == 1) and \
                           (params.dilation.h == 1) and \
                           (not opts['force_ne16_1d_composition'])
        is_1x1 = isinstance(params, Conv2DNode) and (params.filter_dim.h == 1) and (params.filter_dim.w == 1)
        is_3x3 = isinstance(params, Conv2DNode) and \
            ( (params.filter_dim.h == 3) and (params.filter_dim.w == 3) ) and \
            ( ((params.stride.h == 1) and (params.stride.w == 1)) or ((params.stride.h == 2) and (params.stride.w == 2)) and \
             not opts["use_ne16_im2col"] and not opts["use_ne16_im2col_seq"])
        is_dw = isinstance(params, Conv2DNode) and params.is_depthwise_conv()
        # use_ne16_im2col = (opts["use_ne16_im2col"] or opts["use_ne16_im2col_seq"]) and not is_dw and not is_1x1 and not is_3x3
        use_ne16_im2col = isinstance(params, Conv2DBase) and not is_1d_not_padded and not is_dw and not is_1x1 and not is_3x3
        weights_node = cls.get_weights_node(G, params, fusion)
        # may be a quantizer in which case fail in this direction at elimination
        if not isinstance(weights_node, ConstantInputNode):
            return None
        min_val, max_val = None, None
        wbits = (min(in_qs[1].bits, opts['weight_bits'])
                 if 'weight_bits' not in opts['set_on_node'] else opts['weight_bits'])
        if weights_node.imported_quantized_qtype:
            weights_q = weights_node.imported_quantized_qtype
            if weights_q.dtype != np.uint8:
                weights_q = QType(
                    scale=weights_q.scale,
                    min_val=weights_q.min_val,
                    max_val=weights_q.max_val,
                    zero_point=np.uint8(128),
                    dtype=np.uint8,
                    bit_pack=8,
                    bits=8,
                    quantized_dimension=cls.get_quantized_dimension(params, opts),
                    no_compression=True
                )
        elif weights_node.qtype and opts['w_qtype_from_import']:
            weights_q = QType.from_min_max_sq(
                weights_node.qtype.min_val,
                weights_node.qtype.max_val,
                dtype=np.uint8,
                bits=wbits,
                quantized_dimension=cls.get_quantized_dimension(params, opts),
                narrow_range=weights_node.qtype.narrow_range, # opts["narrow_weights"],
                bit_pack=wbits,
                no_compression=True,
                asymmetric=weights_node.qtype.asymmetric and (cls.get_quantized_dimension(params, opts) is None)
                )
        elif opts["force_wqtype"]:
            weights_q = deepcopy(opts["force_wqtype"])
        else:
            weights_q = QType.from_array_sq(arr=weights_node.dqvalue,
                                            quantized_dimension=cls.get_quantized_dimension(
                                                params, opts),
                                            dtype=np.uint8,
                                            narrow_range=opts['narrow_weights'],
                                            bit_pack=wbits,
                                            no_compression=True,
                                            bits=wbits,
                                            clip_type=opts['const_clip_type'])

        in_q = in_qs[0]
        if input_bits > 8:
            in_q = limit_input_precision(
                params, input_bits, in_q, params.filter_dim.sz,
                opts['narrow_weights'], wbits,
                opts.get('max_precision_limit',
                         MAX_PRECISION_LIMIT_OPTION['default']),
                out_ranges=[stats.get_range_out(0, bits=opts.get('force_output_size', 8))],
                w_qs=[weights_q])

        assert in_q.dtype == input_dtype

        if force_out_q:
            o_q = deepcopy(force_out_q)
            o_q.dont_copy_attr = ['ne16']
            LOG.debug(f'node {params.name} output forced to range {o_q.min}/{o_q.max}')
        else:
            # cls.check_valid_ranges(params, stats, idx=0, dirs='out')
            force_output_size = opts.get('force_output_size')
            if force_output_size is None:
                force_output_size = 8
            out_default_dtype = (np.int8 if force_output_size == 8 else np.int16) if out_signed_default else \
                                (np.uint8 if force_output_size == 8 else np.uint16)
            output_dtype = out_dtype if out_dtype else out_default_dtype
            min_val, max_val = stats.get_range_out(0, bits=force_output_size)
            o_q = QType.from_min_max_sq(min_val=min_val,
                                        max_val=max_val,
                                        dtype=output_dtype,
                                        dont_copy_attr=['ne16'],
                                        asymmetric=opts["allow_asymmetric_out"])
        o_q.attr.ne16 = True
        biases_node = cls.get_biases_node(G, params, fusion)
        biases_scale = weights_q.scale * in_q.scale

        grouped_outs = (isinstance(params, Conv2DBase) and
                        not params.is_depthwise_conv() and
                        params.filt_out_c_per_group is None and
                        params.groups > 1)

        # adjust to real bias size if output channels are repeated
        if grouped_outs:
            biases_scale = np.repeat(biases_scale, params.groups)

        adjusted = False
        max_int32 = np.iinfo(np.int32).max
        bias_overflow = np.abs(biases_node.dqvalue / biases_scale) > max_int32

        if np.any(bias_overflow):
            if grouped_outs:
                bias_overflow = np.logical_or.reduce(np.split(bias_overflow, params.groups))
            weights_scales = weights_q.scale
            weights_scales[bias_overflow] = 1
            weights_q.scale = weights_scales
            adjusted = True

        scale_overflow = np.ceil(np.log2((in_q.scale * weights_q.scale / o_q.scale))) < -(31-8)
        if np.any(scale_overflow):
            weights_scales = weights_q.scale
            weights_scales[scale_overflow] = 1
            weights_q.scale = weights_scales
            adjusted = True

        if adjusted:
            biases_scale = weights_q.scale * in_q.scale
            if grouped_outs:
                biases_scale = np.repeat(biases_scale, params.groups)

        biases_q = QType(
            dtype=np.int32, scale=biases_scale,
            ne16_biases=(not preset_bias), quantized_dimension=0)

        range_out = stats.get_stats_key("range_out")[0]
        if range_out.get("per_axis"):
            range_out = range_out["per_axis"][params.out_dims[0].get_order_idx("c")]
            if len(range_out['min']) != len(biases_q.scale):
                LOG.warning("range collected before adjust and probably the per-axis are in a wrong order")
                range_out = stats.get_stats_key("range_out")[0]

        max_accum_bits = np.maximum(
            count_bits(np.round(range_out['min'] / biases_q.scale) + 1e-6),
            count_bits(np.round(range_out['max'] / biases_q.scale) + 1e-6)
        )

        available_bits = 31 - max_accum_bits
        mul_biases_q = MultMulBiasScaleQType(
            dtype=np.uint8,
            available_bits=available_bits,
            scale=biases_scale / o_q.scale,
            calc_dtype=np.int32
        )

        # recalculate bias offset now that qbiases and qnorms are defined in the mulbias
        offset = FilterMultNE16Base.calculate_bias_offset(
            params, params.out_dims[0].c, in_q, weights_node, weights_q, o_q, mul_biases_q)
        biases_q.offset = offset

        # if not preset_bias:
        #     value = biases_node.value_as(biases_q, generation=True)
        #     ne16_biases_bits = np.maximum(0,
        #             count_bits(
        #                 np.where(mul_biases_q.qnorms > 0,
        #                     value.astype(np.int64) * mul_biases_q.qbiases +
        #                     (1 << (mul_biases_q.qnorms-1).astype(np.int32)),
        #                     value.astype(np.int64) * mul_biases_q.qbiases)
        #             ) - 31
        #         )
        #     mul_biases_q = MultMulBiasScaleQType(
        #         dtype=np.uint8,
        #         available_bits=count_bits(mul_biases_q.qbiases)-ne16_biases_bits,
        #         scale=in_q.scale * weights_q.scale / o_q.scale,
        #         calc_dtype=np.int32
        #     )
        #     # recalculate bias offset now that qbiases and qnorms are defined in the mulbias
        #     biases_q.offset = FilterMultNE16Base.calculate_bias_offset(
        #        params, params.filter_dim.out_c, in_q, weights_node, weights_q, o_q, mul_biases_q)

        if use_ne16_im2col or is_1d_not_padded:
            weights_q.attr.ne16_conv_im2col = 8 if input_bits == 16 else 16
            cls.check_order(params, AT_SW_KER_HWC_IN_ORDER, AT_NE16_KER_OUT_ORDER)
        else:
            cls.check_order(params, AT_NE16_KER_IN_ORDER, AT_NE16_KER_OUT_ORDER)

        if preset_bias:
            prenorm = min(np.min(np.min(mul_biases_q.qnorms)), 8)
        else:
            prenorm = 0
        mul_biases_q.pre_normalization = prenorm

        return QRec.scaled(in_qs=[in_q, weights_q, biases_q],
                           out_qs=[o_q],
                           acc_q=biases_q,
                           calc_q=biases_q,
                           mul_biases_q=mul_biases_q,
                           ne16=True,
                           ne16_im2col=use_ne16_im2col,
                           ne16_cores_seq=opts["ne16_cores_sequential"] or opts["use_ne16_im2col_seq"])

    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs, unsigned, **kwargs):
        opts = kwargs['opts']
        force_input_size = opts.get('force_input_size')
        if force_input_size is None:
            force_input_size = 8
        if unsigned:
            in_dtype = np.uint8 if force_input_size == 8 else np.uint16
        else:
            in_dtype = np.int8 if force_input_size == 8 else np.int16
        return [QType.from_min_max_sq(*stats.get_range_in(idx, bits=force_input_size, dont_throw=idx==2),
                                      dtype=in_dtype,
                                      bits=None if idx != 1 or in_qs[1].is_floating else in_qs[1].bits,
                                      asymmetric=(idx==0 and opts["allow_asymmetric_out"]))
                if dim is not None and stats.get_range_in(idx, bits=force_input_size, dont_throw=idx==2) else None
                for idx, dim in enumerate(params.in_dims)]

class FilterMultNE16BaseUnsigned(FilterMultNE16Base):
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs, **kwargs):
        return super()._get_in_qs_from_stats(params, stats, in_qs, True, **kwargs)

class FilterMultNE16BaseSigned(FilterMultNE16Base):
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs, **kwargs):
        return super()._get_in_qs_from_stats(params, stats, in_qs, False, **kwargs)

@params_type(LinearNode, Conv2DBase)
@in_qs_constraint({'dtype': np.uint8})
@out_qs_constraint({'dtype': set([np.uint8, np.int8, np.uint16, np.int16, np.int32])})
@option_constraint(check_filter_options(True, input_size=set([8, None]), output_size=set([8, 16, None])))
class FilterMultNE16Feat8x8(FilterMultNE16BaseUnsigned):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_ne16(params, in_qs, stats, np.uint8, kwargs.get("out_qs"), **kwargs)


@params_type(LinearNode, Conv2DBase)
@in_qs_constraint({'dtype': np.uint16})
@out_qs_constraint({'dtype': set([np.uint8, np.int8, np.uint16, np.int16, np.int32])})
@option_constraint(check_filter_options(True, input_size=set([16]), output_size=set([8, 16, None])))
class FilterMultNE16Feat16x8(FilterMultNE16BaseUnsigned):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_ne16(params, in_qs, stats, np.uint16, kwargs.get("out_qs"), **kwargs)


# @params_type(LinearNode, Conv2DBase)
# @in_qs_constraint({'dtype': np.int16})
# @out_qs_constraint({'dtype': set([np.uint8, np.int8, np.uint16, np.int16, np.int32])})
# @option_constraint(check_filter_options(True, input_size=set([16]), output_size=set([8, 16, None])))
# class FilterMultNE16Feat16x8(FilterMultNE16BaseSigned):
#     @classmethod
#     def _quantize(cls, params, in_qs, stats, **kwargs):
#         return cls._quantize_ne16(params, in_qs, stats, np.int16, kwargs.get("out_qs"), out_signed_default=True, **kwargs)
