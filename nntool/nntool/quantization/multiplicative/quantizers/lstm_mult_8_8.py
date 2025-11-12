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

import numpy as np
from numpy.core.shape_base import _concatenate_shapes

from nntool.expressions.symbolic.common.constants import SigmoidLUTTable
from nntool.graph.types import LSTMNode
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.graph.types.input_output import InputNode
from nntool.quantization.multiplicative.scaling_qtypes import \
    MultMulBiasScaleQType
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.quantizer_options import *
from nntool.quantization.unified_quantization_handler import (
    in_qs_constraint, option_constraint, options, out_qs_constraint,
    params_type)
from nntool.utils.stats_funcs import calc_bits

from ..mult_quantization_handler import MultQuantizionHandler

LOG = logging.getLogger('nntool.' + __name__)


@options(
    NE16_WEIGHT_BITS_OPTION,
    FORCE_EXTERNAL_SIZE_OPTION,
    NARROW_WEIGHTS_OPTION,
    USE_NE16_OPTION,
    FORCE_RNN_1_MINUS_1_OUT,
    QUANT_LSTM_CSTATE_WITH_STATS,
    RNN_SAMEINSTATE_SCALE,
)
class LSTMMultMult8x8(MultQuantizionHandler):
    @classmethod
    def _quantize_lstm(cls, params: LSTMNode, in_qs, stats, in_out_dtype, w_dtype, ne16, **kwargs):
        force_out_qs, _ = cls.get_mult_opts(**kwargs)
        names = {val: idx for idx, val in enumerate(
            LSTMNode.INPUT_NAMES)}

        if ne16:
            if in_qs[0].dtype != in_out_dtype:
                min_val, max_val = stats.get_range_in(0, dtype=dtype)
                in_qs[0] = QType.from_min_max_sq(
                    min_val=min_val,
                    max_val=max_val,
                    dtype=in_out_dtype,
                    asymmetric=True)
        else:
            in_qs = cls.force_symmetric_and_dtype(in_qs, idx=0)
        if in_qs is None:
            return None
        in_qs = deepcopy(in_qs)
        G = kwargs['G']
        opts = kwargs.get('opts', {})

        edges = G.indexed_in_edges(params.name)

        if opts.get('force_rnn_1_minus_1_out'):
            o_q = QType.from_min_max_sq(
                -1.0,
                1.0,
                narrow_range=True,
                dtype=in_out_dtype)
        else:
            o_q = QType.from_min_max_sq(*stats.get_range_out(0, dtype=in_out_dtype),
                                        dtype=in_out_dtype)
            if force_out_qs and force_out_qs[0]:
                LOG.warning('on node %s output is being forced from scale %s -> %s',
                            params.name,
                            o_q.scale, force_out_qs[0].scale)
                o_q = force_out_qs[0]
        in_qs[names['i_state']] = deepcopy(o_q)

        cell_range = stats.get_stats_key('range_cell')
        if cell_range is None:
            LOG.warning(
                f'cell range not present in stats for {params.name} - using cell clip {params.cell_clip}')
            cell_stat = params.cell_clip
        else:
            cell_stat = max(abs(cell_range[var])
                            for var in ['min', 'max'])
        if params.cell_clip and not opts.get("quant_c_state_with_stats"):
            cell_max = params.cell_clip
            ratio_c = cell_max / cell_stat
            if not (ratio_c > 0.9 and ratio_c < 1.1):
                msg = (f"C state is forced to a range [-{cell_max}:{cell_max}] different to the one calulated "
                       f"from the inference statistic [-{cell_stat}:{cell_stat}], consider using quant options "
                       f"quant_c_state_with_stats=True for node {params.name} to force it to be the one calculated")
                LOG.warning('%s', msg)
        else:
            cell_max = cell_stat

        cell_int_bits = calc_bits(cell_max)

        in_qs[names['c_state']] = QType.from_min_max_sq(
            -cell_max,
            cell_max,
            dtype=np.int8 # always int8 the cstate
        )
        LOG.debug("cell bits %d max %d cell range %d",
                  cell_int_bits,
                  cell_max,
                  in_qs[names['c_state']].range)
        int2_scale = int3_scale = out_tanh_sig_scale = None
        if params.hard_act:
            # worst case is (internal_q * 3) + 2 = 32 (1 for 1 and 1 for sign) i.e. 10
            # but also (internal_q * 2) + cell_bits = 32
            int_q = min((16-cell_int_bits), 10)
            int2_scale = math.pow(2, -(int_q*2))
            int3_scale = math.pow(2, -(int_q*3))
        else:
            int_q = 12
            # output of LUT activations are always Q15
            out_tanh_sig_scale = math.pow(2, -15)
        int_scale = math.pow(2, -int_q)

        scale_pairs = {chan: ('i_2_%s_w' % chan, 'r_2_%s_w' % chan)
                       for chan in ['i', 'o', 'c', 'f']}
        if ne16:
            # concatenate the input and state weights together
            for inp in ['i', 'r']:
                weights_to_concatenate = []
                for gate in ['i', 'o', 'c']:
                    w_g_idx = names[f'{inp}_2_{gate}_w']
                    w_g_q = in_qs[w_g_idx]
                    in_qs[w_g_idx] = QType.from_min_max_sq(
                        w_g_q.min_val,
                        w_g_q.max_val,
                        dtype=w_dtype,
                        narrow_range=opts.get('narrow_weights'),
                        bits = opts['weight_bits'],
                        dont_generate_value=True)
                    weights_to_concatenate.append(edges[w_g_idx].from_node.name)

                w_g_idx = names[f'{inp}_2_f_w']
                w_g_q = in_qs[w_g_idx]
                in_qs[w_g_idx] = QType.from_min_max_sq(
                    w_g_q.min_val,
                    w_g_q.max_val,
                    dtype=w_dtype,
                    narrow_range=opts.get('narrow_weights'),
                    bits = opts['weight_bits'],
                    concatenated_nodes=weights_to_concatenate)
        else:
            # concatenate the gate weights together
            for scale_pair in scale_pairs.values():
                w_i_q = in_qs[names[scale_pair[0]]]
                in_qs[names[scale_pair[0]]] = QType.from_min_max_sq(
                    w_i_q.min_val,
                    w_i_q.max_val,
                    dtype=w_dtype,
                    narrow_range=opts.get('narrow_weights'),
                    bits = opts['weight_bits'],
                    dont_generate_value=True)
                w_r_q = in_qs[names[scale_pair[1]]]
                in_qs[names[scale_pair[1]]] = QType.from_min_max_sq(
                    w_r_q.min_val,
                    w_r_q.max_val,
                    dtype=w_dtype,
                    bits = opts['weight_bits'],
                    narrow_range=opts.get('narrow_weights'),
                    concatenated_nodes=[edges[names[scale_pair[0]]].from_node.name])

        w_scales = [(in_qs[names[namei]].scale, in_qs[names[namer]].scale)
                    for k, (namei, namer) in scale_pairs.items()]
        if (abs(1 - in_qs[0].scale / o_q.scale) < 0.1) and \
                all([(abs(1 - w_scale[0] / w_scale[1]) < 0.2) for w_scale in w_scales]) and opts['rnn_sameinstate_scale']:
            LOG.info("node %s has similar input and i_state scales --> "
                     "will be generated the same_scale kernel with better performances", params.name)
            params.rnn_same_inout_scale = True
            G.node_options[params.name] = params.at_options

        # if params.rnn_same_inout_scale or opts['rnn_sameinstate_scale']:
        #     if not (abs(1 - in_qs[0].scale / o_q.scale) < 0.1) and \
        #        not all([(abs(1 - w_scale[0] / w_scale[1]) < 0.1) for w_scale in w_scales]):
        #         LOG.warning(
        #             "node %s has different input and i_state scales consider using the "
        #             "LSTM kernel with rnn_same_inout_scale=False (better accuracy)", params.name)
        #     params.rnn_same_inout_scale = True
        #     # in and out and state are all in the same scale
        #     in_and_out_scale = np.maximum(in_qs[0].scale, o_q.scale)
        #     # i_state scale may be 1 since the value is 0
        #     # np.maximum(in_and_out_scale, in_qs[names['i_state']].scale)
        #     i_state_scale = in_scale = in_and_out_scale
        #     in_qs[0].scale = in_scale
        #     o_q.scale = in_scale
        #     scales = {k: np.maximum(in_qs[names[namei]].scale, in_qs[names[namer]].scale)
        #               for k, (namei, namer) in scale_pairs.items()}
        #     for k, (namei, namer) in scale_pairs.items():
        #         in_qs[names[namei]].scale = scales[k]
        #         in_qs[names[namer]].scale = scales[k]
        # else:
        in_scale = in_qs[0].scale
        i_state_scale = o_q.scale
        o_q.scale = i_state_scale

        if not params.rnn_states_as_inputs:
            in_qs[names['i_state']].scale = i_state_scale

        # compute scales for perceptrons: r_w * i_state and i_w * input
        # if input and i_state have different scales -> scale the inputs before sum
        # otherwise do nothing and these scales will be ignored
        r_pscales = {}
        i_pscales = {}
        scale_qtypes = {}
        for gate in ['i', 'o', 'c', 'f']:
            r_pscales[gate] = in_qs[names[f"r_2_{gate}_w"]].scale * i_state_scale
            i_pscales[gate] = in_qs[names[f"i_2_{gate}_w"]].scale * in_scale
            scale_qtypes[f"r_2_{gate}_q"] = MultMulBiasScaleQType(scale=r_pscales[gate]/int_scale)
            scale_qtypes[f"i_2_{gate}_q"] = MultMulBiasScaleQType(scale=i_pscales[gate]/r_pscales[gate])

        scale_qtypes['r_pscales'] = r_pscales
        scale_qtypes['i_pscales'] = i_pscales
        r_pscales['int_scale'] = int_scale

        if params.hard_act:
            # int_scale/int_scale because scaled after multiplied by forget
            cell_in_scale = (in_qs[names['c_state']].scale * int_scale) / int2_scale
            cell_out_scale = int2_scale/in_qs[names['c_state']].scale
            state_out_scale = int3_scale/i_state_scale
            r_pscales['act_out_scale'] = int_scale
            r_pscales['c_before_scale'] = int2_scale
        else:
            cell_in_scale = (in_qs[names['c_state']].scale * out_tanh_sig_scale) / int_scale
            cell_out_scale = int_scale / in_qs[names['c_state']].scale
            state_out_scale = out_tanh_sig_scale / i_state_scale
            r_pscales['act_out_scale'] = out_tanh_sig_scale
            r_pscales['c_before_scale'] = int_scale

        scale_qtypes['cell_in_q'] = MultMulBiasScaleQType(scale=cell_in_scale)
        scale_qtypes['cell_out_q'] = MultMulBiasScaleQType(scale=cell_out_scale)
        scale_qtypes['state_out_q'] = MultMulBiasScaleQType(scale=state_out_scale)
        # set internal scale
        scale_qtypes['i_qtype'] = QType(q=int_q, bits=32, signed=True)
        # set biases to output of perceptron
        in_edges = G.indexed_in_edges(params.name)
        for gate in ['i', 'o', 'c', 'f']:
            biases_q = QType(scale=r_pscales[gate], dtype=np.int32)
            i_idx = names[f'i_2_{gate}_w']
            r_idx = names[f'r_2_{gate}_w']
            bias_idx = names[f"{gate}_b"]
            bias_node = in_edges[bias_idx].from_node
            w_i_node, w_i_q = in_edges[i_idx].from_node, in_qs[i_idx]
            w_r_node, w_r_q = in_edges[r_idx].from_node, in_qs[r_idx]
            i_bias_offset = cls.calculate_bias_offset(
                params, bias_node.out_dims[0].size(), in_qs[names['input']], w_i_node, w_i_q, None, scale_qtypes[f"i_2_{gate}_q"], axis=1)
            scale_qtypes[f'i_{gate}_bias_offset_scalei'] = i_bias_offset if i_bias_offset is not None else 0
            if i_bias_offset is not None:
                # scale i_bias_offset to the same scale as the sum between Input*i_W + State*r_W
                mul_bias_q = scale_qtypes[f"i_2_{gate}_q"]
                mul_bias_scale = np.where(mul_bias_q.qbiases == 0, 0.0, 2.0**(mul_bias_q.qnorms) / mul_bias_q.qbiases)
                i_bias_offset = np.round(i_bias_offset / mul_bias_scale).astype(np.int32)
            r_bias_offset = cls.calculate_bias_offset(
                params, bias_node.out_dims[0].size(), in_qs[names['i_state']], w_r_node, w_r_q, None, scale_qtypes[f"r_2_{gate}_q"], axis=1)
            scale_qtypes[f'i_{gate}_bias_offset'] = i_bias_offset if i_bias_offset is not None else 0
            scale_qtypes[f'r_{gate}_bias_offset'] = r_bias_offset if r_bias_offset is not None else 0
            biases_q.offset = scale_qtypes[f'i_{gate}_bias_offset'] + scale_qtypes[f'r_{gate}_bias_offset']
            in_qs[bias_idx] = biases_q

        out_qs = [o_q]
        if params.output_h_state:
            out_qs.append(in_qs[names['i_state']])
        if params.output_c_state:
            out_qs.append(in_qs[names['c_state']])
        qrec = QRec.scaled(
            in_qs=in_qs,
            out_qs=out_qs,
            ne16=ne16,
            sameinstate_scale=opts['rnn_sameinstate_scale'],
            **scale_qtypes,
        )
        if not params.hard_act:
            qrec.extra_bindings.append(SigmoidLUTTable())
        return qrec

@params_type(LSTMNode)
@in_qs_constraint({'dtype': np.int8})
@out_qs_constraint({'dtype': np.int8})
@option_constraint(force_external_size={8, None}, use_ne16={None, False})
class LSTMMultMultSWInt8(LSTMMultMult8x8):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_lstm(params, in_qs, stats, in_out_dtype=np.int8, w_dtype=np.int8, ne16=False, **kwargs)

# @params_type(LSTMNode)
# @in_qs_constraint({'dtype': np.uint8})
# @out_qs_constraint({'dtype': np.uint8})
# @option_constraint(force_external_size={8, None}, use_ne16=True)
# class LSTMMultMultNE16UInt8(LSTMMultMult8x8):
#     @classmethod
#     def _quantize(cls, params, in_qs, stats, **kwargs):
#         return cls._quantize_lstm(params, in_qs, stats, in_out_dtype=np.uint8, w_dtype=np.uint8, ne16=True, **kwargs)

