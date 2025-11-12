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
from nntool.expressions.symbolic.common.constants import SigmoidLUTTable
from nntool.graph.types import LSTMNode
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.graph.types.input_output import InputNode
from nntool.quantization.multiplicative.quantizers.rnn_mult_ne16 import (
    limit_input_precision, roundup)
from nntool.quantization.multiplicative.scaling_qtypes import MultMulBiasScaleQType
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.quantizer_options import *
from nntool.quantization.unified_quantization_handler import (in_qs_constraint,
                                                       option_constraint,
                                                       options,
                                                       out_qs_constraint,
                                                       params_type)
from nntool.utils.stats_funcs import calc_bits, count_bits

from .rnn_mult_ne16 import NE16RNNMultQuantizionHandler, calc_bias_offset, calc_weight_q

LOG = logging.getLogger('nntool.' + __name__)


def get_maxq_val(stats, scale):
    return np.ceil(np.maximum(np.abs(stats['min']), np.abs(stats['max'])) / scale)


def get_max(stat):
    return np.maximum(np.abs(stat['min']), np.abs(stat['max']))


def get_max_or_one(stat):
    gate_max = np.maximum(np.abs(stat['min']), np.abs(stat['max']))
    return np.where(gate_max == 0, 1.0, gate_max)

def pad_to(value, pad):
    return ((value + pad - 1) // pad) * pad

@options(
    CONST_CLIP_TYPE_OPTION,
    RNN_SAMEINSTATE_SCALE,
    NE16_RNN_KERNELS_V2,
    QUANT_NE16_RNN_PER_CHANNEL,
    NE16_WEIGHT_BITS_OPTION,
    FORCE_EXTERNAL_SIZE_OPTION,
    NARROW_WEIGHTS_OPTION,
    USE_NE16_OPTION,
    NARROW_STATE_OPTION,
    FORCE_RNN_1_MINUS_1_OUT,
    MAX_PRECISION_LIMIT_OPTION
)
class LSTMMultMultNE16_V2_Base(NE16RNNMultQuantizionHandler):

    @classmethod
    def _quantize_lstm(cls, params, in_qs, stats, input_bits, **kwargs):
        force_out_qs, out_dtype = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]
        if force_out_qs and any(force_out_q is not None for force_out_q in force_out_qs):
            return None

        opts = kwargs.get('opts', {})

        if input_bits == 16:
            in_out_dtype = np.uint16
        else:
            in_out_dtype = np.uint8

        if in_qs is None:
            return None
        in_qs = deepcopy(in_qs)
        G = kwargs['G']

        in_q = in_qs[0]
        in_edges = G.indexed_in_edges(params.name)

        names = {val: idx for idx, val in enumerate(
            LSTMNode.INPUT_NAMES)}


        cell_range = stats.get_stats_key('range_cell')
        if cell_range is None:
            raise ValueError(
                f'cell range not present in stats for {params.name}')

        # cell range in minimum 1.0
        cell_stat = max(1.0, *[abs(cell_range[var])
                               for var in ['min', 'max']])

        if params.cell_clip and not opts.get("quant_c_state_with_stats"):
            cell_max = params.cell_clip
        else:
            cell_max = cell_stat

        # this limit is driven by the c_in * f + c * i calculation
        # c * i will be in Q24 and we want c_in * f to be scaled to the same
        # abs(f) will be <=1 so the cell int bits cannot exceed 31 - 1 (overflow) - 24 = 6
        cell_limit = pow(2, 6)
        if cell_max > cell_limit:
            LOG.warning(
                'Cell state exceeds %s and will be clipped', cell_limit)
            cell_max = cell_limit

        cell_int_bits = calc_bits(cell_max)
        # cell stays signed since it is used in a haddamard with the int32 streamout
        # in NE16
        # in_qs[names['c_state']] = QType.from_min_max_sq(
        #     -cell_max, cell_max, dtype=np.int16 if input_bits == 16 else np.int8)
        # Cstate always in Q12
        in_qs[names['c_state']] = QType(
            dtype=np.int16,
            scale=math.pow(2, -12)
        )

        LOG.debug("cell bits %d max %d cell range %d",
                  cell_int_bits,
                  cell_max,
                  in_qs[names['c_state']].range)

        o_q = QType.from_min_max_sq(
            -1.0,
            1.0,
            narrow_range=True,
            dtype=in_out_dtype)

        # If the scales are similar (+- 0.1 difference) and the option is not forced to False
        same_in_state_scale = abs(1 - in_qs[0].scale / o_q.scale) < 0.1 and opts['rnn_sameinstate_scale']

        for gate in ['i', 'o', 'c', 'f']:
            i_idx = names[f'i_2_{gate}_w']
            w_i = in_edges[i_idx].from_node.dqvalue
            r_idx = names[f'r_2_{gate}_w']
            w_r = in_edges[r_idx].from_node.dqvalue
            dim_in = w_i.shape[1]
            dim_state = w_r.shape[1]

            in_qs[i_idx] = QType.from_array_sq(
                np.concatenate([w_i, w_r], axis=1) if same_in_state_scale else w_i,
                dtype=np.uint8,
                bits=opts['weight_bits'],
                narrow_range=opts.get('narrow_weights'),
                quantized_dimension=0 if opts['quant_ne16_rnn_per_channel'] else None,
                dont_generate_value=same_in_state_scale,
                clip_type=opts['const_clip_type'],
                resize=(
                    (dim_state, dim_in),
                    (dim_state, pad_to(dim_in, 16))
                )
            )
            in_qs[r_idx] = QType.from_array_sq(
                np.concatenate([w_i, w_r], axis=1) if same_in_state_scale else w_r,
                dtype=np.uint8,
                bits=opts['weight_bits'],
                narrow_range=opts.get('narrow_weights'),
                quantized_dimension=0 if opts['quant_ne16_rnn_per_channel'] else None,
                concatenated_nodes=[in_edges[i_idx].from_node.name] if same_in_state_scale else None,
                clip_type=opts['const_clip_type'],
                resize=(
                    (dim_state, dim_in+dim_state),
                    (dim_state, pad_to(dim_in+dim_state, 16))
                ) if same_in_state_scale else (
                    (dim_state, dim_state),
                    (dim_state, pad_to(dim_state, 16))
                )
            )
            # in_qs[i_idx].scale = in_qs[r_idx].scale

        if same_in_state_scale:
            out_ranges = []
            for gate in ['i', 'o', 'c', 'f']:
                max_stat = max(stats.get_stats_key(f'range_{gate}_gate_i')["max"], stats.get_stats_key(f'range_{gate}_gate_r')["max"])
                min_stat = max(stats.get_stats_key(f'range_{gate}_gate_i')["min"], stats.get_stats_key(f'range_{gate}_gate_r')["min"])
                out_ranges.append([max_stat, min_stat])

            o_q = limit_input_precision(
                params,
                input_bits,
                o_q,
                params.n_inputs+params.n_states,
                opts['narrow_weights'],
                opts['weight_bits'],
                opts.get('max_precision_limit', MAX_PRECISION_LIMIT_OPTION['default']),
                w_qs=[in_qs[names[f'i_2_{gate}_w']] for gate in ['i', 'o', 'c', 'f']],
                out_ranges=out_ranges)

            in_q = deepcopy(o_q)
        else:
            o_q = limit_input_precision(
                params,
                input_bits,
                o_q,
                params.n_states,
                opts['narrow_weights'],
                opts['weight_bits'],
                opts.get('max_precision_limit',
                        MAX_PRECISION_LIMIT_OPTION['default']),
                extra_correction=-1 if opts.get('narrow_state') else 0,
                w_qs=[in_qs[names[f'r_2_{gate}_w']] for gate in ['i', 'o', 'c', 'f']],
                out_ranges=[stats.get_stats_key(f'range_{gate}_gate_r') for gate in ['i', 'o', 'c', 'f']])

            in_q = limit_input_precision(
                params,
                input_bits,
                in_q,
                params.n_inputs,
                opts['narrow_weights'],
                opts['weight_bits'],
                opts.get('max_precision_limit', MAX_PRECISION_LIMIT_OPTION['default']),
                w_qs=[in_qs[names[f'i_2_{gate}_w']] for gate in ['i', 'o', 'c', 'f']],
                out_ranges=[stats.get_stats_key(f'range_{gate}_gate_i') for gate in ['i', 'o', 'c', 'f']])

        in_qs[0] = in_q
        in_qs[names['i_state']] = deepcopy(o_q)

        # LUT activations Q12 -> Q15
        act_in_q = 12
        act_out_q = 15
        internal_scale = math.pow(2, -act_in_q)
        out_tanh_sig_scale = math.pow(2, -act_out_q)

        # setup zero offset bias adjustment
        woffs = {}
        mulbiases = {}
        preset_bias = {}
        for gate in ['i', 'o', 'c', 'f']:
            i_idx = names[f'i_2_{gate}_w']
            r_idx = names[f'r_2_{gate}_w']
            i_scale = in_q.scale * in_qs[i_idx].scale
            r_scale = o_q.scale * in_qs[r_idx].scale

            i_gate_bits = np.maximum(
                count_bits(np.round(stats.get_stats_key(f'range_{gate}_gate_i')["min"] / i_scale) + 1e-6),
                count_bits(np.round(stats.get_stats_key(f'range_{gate}_gate_i')["max"] / i_scale) + 1e-6)
            )
            r_gate_bits = np.maximum(
                count_bits(np.round(stats.get_stats_key(f'range_{gate}_gate_r')["min"] / i_scale) + 1e-6),
                count_bits(np.round(stats.get_stats_key(f'range_{gate}_gate_r')["max"] / i_scale) + 1e-6)
            )
            mulbiases[f"i_{gate}_mulbias"] = MultMulBiasScaleQType(
                scale=i_scale / r_scale, calc_dtype=np.int32, available_bits=31-i_gate_bits)
            mulbiases[f"r_{gate}_mulbias"] = MultMulBiasScaleQType(
                scale=r_scale / internal_scale, calc_dtype=np.int32, available_bits=31-i_gate_bits)

            # sum[(I-Zi) * (W-Zw)] + B = sum[I*(W-Zw)] + B + sum[-Zi*(W-Zw)]
            # No output zero point offset because out here is internal q (symmetric)
            woffs[gate] = [
                calc_bias_offset(in_edges[i_idx].from_node, in_qs[i_idx], in_q.zero_point),
                calc_bias_offset(in_edges[r_idx].from_node, in_qs[r_idx], o_q.zero_point),
            ]
            if input_bits == 16 and not same_in_state_scale:
                in_qs[names[f'{gate}_b']] = QType(
                    dtype=np.int32,
                    scale=o_q.scale * in_qs[r_idx].scale,
                    quantized_dimension=0,
                    offset=woffs[gate][1]
                )
                preset_bias[gate] = woffs[gate][0]
            else:
                in_qs[names[f'{gate}_b']] = QType(
                    dtype=np.int32,
                    scale=o_q.scale * in_qs[r_idx].scale,
                    quantized_dimension=0,
                    offset=(mulbiases[f"i_{gate}_mulbias"].scale * woffs[gate][0]).astype(np.int32)+woffs[gate][1]
                )

        if input_bits == 16:
            for inp in ['i', 'r']:
                for gate in ['i', 'o', 'c', 'f']:
                    gate_prenorm = min(np.min(mulbiases[f"i_{gate}_mulbias"].qnorms), 8)
                    mulbiases[f"{inp}_{gate}_mulbias"].pre_normalization = gate_prenorm
        else:
            gate_prenorm = 0

        # scale result of cstate * Of -> c_state_q
        mulbiases["c_times_f_2_q12"] = MultMulBiasScaleQType(
            scale=in_qs[names['c_state']].scale * out_tanh_sig_scale / internal_scale, calc_dtype=np.int32)

        # c state goes to tanh and output.  scale to q12 for the LUT and use mulbias['out_c_state'] for output
        mulbiases["out_c_state"] = MultMulBiasScaleQType(
            scale=internal_scale / in_qs[names['c_state']].scale, calc_dtype=np.int32)

        mulbiases["state_out_scale"] = MultMulBiasScaleQType(
            scale=out_tanh_sig_scale / o_q.scale, calc_dtype=np.int32)

        out_qs = [o_q]
        if params.output_h_state:
            out_qs.append(in_qs[names['i_state']])
        if params.output_c_state:
            out_qs.append(in_qs[names['c_state']])

        return QRec.scaled(
            in_qs=in_qs,
            out_qs=out_qs,
            ne16=True,
            rnn_ne16_v2=True,
            per_channel_quant=opts['quant_ne16_rnn_per_channel'],
            sameinstate_scale=same_in_state_scale,
            preset_bias=preset_bias,
            i_qtype=QType(q=act_in_q, bits=32, signed=True),
            extra_bindings=[SigmoidLUTTable()],
            **mulbiases
        )


@params_type(LSTMNode)
@in_qs_constraint({'dtype': np.uint8})
@out_qs_constraint({'dtype': np.uint8})
@option_constraint(force_external_size={8, None}, use_ne16=True, ne16_rnn_kernels_v2={True, None})
class LSTMMultMultNE16_V2_UInt8(LSTMMultMultNE16_V2_Base):

    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_lstm(params, in_qs, stats, 8, **kwargs)


@params_type(LSTMNode)
@in_qs_constraint({'dtype': np.uint16})
@out_qs_constraint({'dtype': np.uint16})
@option_constraint(force_external_size=16, use_ne16=True, ne16_rnn_kernels_v2={True, None})
class LSTMMultMultNE16_V2_UInt16(LSTMMultMultNE16_V2_Base):

    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_lstm(params, in_qs, stats, 16, **kwargs)
