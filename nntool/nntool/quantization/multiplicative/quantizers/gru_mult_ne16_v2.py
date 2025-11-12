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
from copy import copy, deepcopy

import numpy as np
from nntool.expressions.symbolic.common.constants import SigmoidLUTTable
from nntool.graph.types import GRUNode
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.graph.types.input_output import InputNode
from nntool.quantization.multiplicative.quantizers.rnn_mult_ne16 import (
    limit_input_precision)
from nntool.quantization.multiplicative.quantizers.lstm_mult_ne16_v2 import pad_to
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

from .rnn_mult_ne16 import NE16RNNMultQuantizionHandler, calc_bias_offset

LOG = logging.getLogger('nntool.' + __name__)

def get_maxq_val(stats, scale):
    return np.ceil(np.maximum(np.abs(stats['min']), np.abs(stats['max'])) / scale)


def get_max(stat):
    return np.maximum(np.abs(stat['min']), np.abs(stat['max']))


def get_max_or_one(stat):
    gate_max = np.maximum(np.abs(stat['min']), np.abs(stat['max']))
    return np.where(gate_max == 0, 1.0, gate_max)


@options(
    CONST_CLIP_TYPE_OPTION,
    RNN_SAMEINSTATE_SCALE,
    FORCE_RNN_SAMEINSTATE_SCALE,
    NE16_RNN_KERNELS_V2,
    QUANT_NE16_RNN_PER_CHANNEL,
    NE16_WEIGHT_BITS_OPTION,
    FORCE_EXTERNAL_SIZE_OPTION,
    NARROW_WEIGHTS_OPTION,
    USE_NE16_OPTION,
    NARROW_STATE_OPTION,
    FORCE_RNN_1_MINUS_1_OUT,
    MAX_PRECISION_LIMIT_OPTION,
    FORCE_WQTYPE,
)
class GRUMultMultNE16_V2_Base(NE16RNNMultQuantizionHandler):

    @classmethod
    def _quantize_gru(cls, params, in_qs, stats, input_bits, **kwargs):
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
            GRUNode.INPUT_NAMES)}

        o_q = QType.from_min_max_sq(
            -1.0,
            1.0,
            narrow_range=True,
            dtype=in_out_dtype)

        # If the scales are similar (+- 0.1 difference) and the option is not forced to False
        same_in_state_scale = (abs(1 - in_qs[0].scale / o_q.scale) < 0.1 and opts['rnn_sameinstate_scale']) or opts['force_rnn_sameinstate_scale']

        for gate in ['z', 'r', 'h']:
            i_idx = names[f'w_2_{gate}_w']
            w_i = in_edges[i_idx].from_node.dqvalue
            r_idx = names[f'r_2_{gate}_w']
            w_r = in_edges[r_idx].from_node.dqvalue
            dim_in = w_i.shape[1]
            dim_state = w_r.shape[1]

            if opts.get("force_wqtype"):
                in_qs[i_idx] = deepcopy(opts.get("force_wqtype"))
                in_qs[i_idx].attr.dont_generate_value = same_in_state_scale and not gate == 'h'
                in_qs[i_idx].attr.resize = (
                    (dim_state, dim_in),
                    (dim_state, pad_to(dim_in, 16))
                )
                in_qs[r_idx] = deepcopy(opts.get("force_wqtype"))
                in_qs[r_idx].attr.concatenated_nodes = [in_edges[i_idx].from_node.name] if same_in_state_scale and not gate == 'h' else None
                in_qs[r_idx].attr.resize = (
                    (dim_state, dim_in+dim_state),
                    (dim_state, pad_to(dim_in+dim_state, 16))
                ) if same_in_state_scale and not gate == 'h' else (
                    (dim_state, dim_state),
                    (dim_state, pad_to(dim_state, 16))
                )
                per_channel_quant = in_qs[i_idx].quantized_dimension is not None

            else:
                per_channel_quant = opts['quant_ne16_rnn_per_channel']
                in_qs[i_idx] = QType.from_array_sq(
                    np.concatenate([w_i, w_r], axis=1) if same_in_state_scale and not gate == 'h' else w_i,
                    dtype=np.uint8,
                    bits=opts['weight_bits'],
                    narrow_range=opts.get('narrow_weights'),
                    quantized_dimension=0 if opts['quant_ne16_rnn_per_channel'] else None,
                    dont_generate_value=same_in_state_scale and not gate == 'h',
                    clip_type=opts['const_clip_type'],
                    resize=(
                        (dim_state, dim_in),
                        (dim_state, pad_to(dim_in, 16))
                    )
                )
                in_qs[r_idx] = QType.from_array_sq(
                    np.concatenate([w_i, w_r], axis=1) if same_in_state_scale and not gate == 'h' else w_r,
                    dtype=np.uint8,
                    bits=opts['weight_bits'],
                    narrow_range=opts.get('narrow_weights'),
                    quantized_dimension=0 if opts['quant_ne16_rnn_per_channel'] else None,
                    concatenated_nodes=[in_edges[i_idx].from_node.name] if same_in_state_scale and not gate == 'h' else None,
                    clip_type=opts['const_clip_type'],
                    resize=(
                        (dim_state, dim_in+dim_state),
                        (dim_state, pad_to(dim_in+dim_state, 16))
                    ) if same_in_state_scale and not gate == 'h' else (
                        (dim_state, dim_state),
                        (dim_state, pad_to(dim_state, 16))
                    )
                )
            # in_qs[i_idx].scale = in_qs[r_idx].scale

        if same_in_state_scale:
            out_ranges = []
            for gate in ['z', 'r', 'h']:
                max_stat = max(stats.get_stats_key(f'range_{gate}_gate_inp')["max"], stats.get_stats_key(f'range_{gate}_gate_state')["max"])
                min_stat = max(stats.get_stats_key(f'range_{gate}_gate_inp')["min"], stats.get_stats_key(f'range_{gate}_gate_state')["min"])
                out_ranges.append([max_stat, min_stat])

            o_q = limit_input_precision(
                params,
                input_bits,
                o_q,
                params.n_inputs+params.n_states,
                opts['narrow_weights'],
                opts['weight_bits'],
                opts.get('max_precision_limit', MAX_PRECISION_LIMIT_OPTION['default']),
                w_qs=[in_qs[names[f'w_2_{gate}_w']] for gate in ['z', 'r', 'h']],
                out_ranges=out_ranges)

            in_q = deepcopy(o_q)
        else:
            # mul_biases_bits = 8
            # for port in ["inp", "state"]:
            #     for gate in ['z', 'r', 'h']:
            #         p_max = np.maximum(
            #             np.abs(stats.get_stats_key(f'range_{gate}_gate_{port}')["min"]),
            #             np.abs(stats.get_stats_key(f'range_{gate}_gate_{port}')["max"])
            #         )
            #         idx = names[f'{"w" if port == "inp" else "r"}_2_{gate}_w']
            #         scale = in_q.scale * in_qs[idx].scale
            #         gate_bits = int(max(count_bits((p_max / scale) + 1e-6)))
            #         if gate_bits + mul_biases_bits > 31:
            #             if port =="inp":
            #                 in_q = in_q.reduce_precision(min(gate_bits + mul_biases_bits - 31, opts.get('max_precision_limit', MAX_PRECISION_LIMIT_OPTION['default'])))
            #             else:
            #                 o_q = o_q.reduce_precision(min(gate_bits + mul_biases_bits - 31, opts.get('max_precision_limit', MAX_PRECISION_LIMIT_OPTION['default'])))

            o_q = limit_input_precision(
                params,
                input_bits,
                o_q,
                params.n_states,
                opts['narrow_weights'],
                opts['weight_bits'],
                opts.get('max_precision_limit', MAX_PRECISION_LIMIT_OPTION['default']),
                extra_correction=-1 if opts.get('narrow_state') else 0,
                w_qs=[in_qs[names[f'r_2_{gate}_w']] for gate in ['z', 'r', 'h']],
                out_ranges=[stats.get_stats_key(f'range_{gate}_gate_state') for gate in ['z', 'r', 'h']])

            in_q = limit_input_precision(
                params,
                input_bits,
                in_q,
                params.n_inputs,
                opts['narrow_weights'],
                opts['weight_bits'],
                opts.get('max_precision_limit', MAX_PRECISION_LIMIT_OPTION['default']),
                w_qs=[in_qs[names[f'w_2_{gate}_w']] for gate in ['z', 'r', 'h']],
                out_ranges=[stats.get_stats_key(f'range_{gate}_gate_inp') for gate in ['z', 'r', 'h']])

        in_qs[0] = in_q
        in_qs[names['h_state']] = deepcopy(o_q)

        # LUT activations Q12 -> Q15
        act_in_q = 12
        act_out_q = 15
        internal_scale = math.pow(2, -act_in_q)
        out_tanh_sig_scale = math.pow(2, -act_out_q)

        # setup zero offset bias adjustment
        woffs = {}
        mulbiases = {}
        preset_bias = {}
        for gate in ['z', 'r', 'h']:
            i_idx = names[f'w_2_{gate}_w']
            r_idx = names[f'r_2_{gate}_w']
            i_scale = in_q.scale * in_qs[i_idx].scale
            r_scale = o_q.scale * in_qs[r_idx].scale

            i_gate_bits = np.maximum(
                count_bits(np.round(stats.get_stats_key(f'range_{gate}_gate_inp')["min"] / i_scale) + 1e-6),
                count_bits(np.round(stats.get_stats_key(f'range_{gate}_gate_inp')["max"] / i_scale) + 1e-6)
            )
            r_gate_bits = np.maximum(
                count_bits(np.round(stats.get_stats_key(f'range_{gate}_gate_state')["min"] / r_scale) + 1e-6),
                count_bits(np.round(stats.get_stats_key(f'range_{gate}_gate_state')["max"] / r_scale) + 1e-6)
            )
            # sum[(I-Zi) * (W-Zw)] + B = sum[I*(W-Zw)] + B + sum[-Zi*(W-Zw)]
            # No output zero point offset because out here is internal q (symmetric)
            woffs[gate] = [
                calc_bias_offset(in_edges[i_idx].from_node, in_qs[i_idx], in_q.zero_point),
                calc_bias_offset(in_edges[r_idx].from_node, in_qs[r_idx], o_q.zero_point),
            ]

            if gate in ['z', 'r']:
                mulbiases[f"w_{gate}_mulbias"] = MultMulBiasScaleQType(
                    scale=i_scale / r_scale, calc_dtype=np.int32, available_bits=31-i_gate_bits)
                mulbiases[f"r_{gate}_mulbias"] = MultMulBiasScaleQType(
                    scale=r_scale / internal_scale, calc_dtype=np.int32, available_bits=31-np.maximum(r_gate_bits, i_gate_bits))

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
                        offset=(mulbiases[f"w_{gate}_mulbias"].scale * woffs[gate][0]).astype(np.int32)+woffs[gate][1]
                    )
            else:
                # h gate has ALWAYS 2 separate MV:
                #   separate mulbias both scaling to internal scale (Q12)
                mulbiases[f"w_{gate}_mulbias"] = MultMulBiasScaleQType(
                    scale=i_scale / internal_scale, calc_dtype=np.int32, available_bits=31-i_gate_bits)
                mulbiases[f"r_{gate}_mulbias"] = MultMulBiasScaleQType(
                    scale=r_scale / internal_scale, calc_dtype=np.int32, available_bits=31-np.maximum(r_gate_bits, i_gate_bits))

                in_qs[names['w_h_b']] = QType(
                    dtype=np.int32,
                    scale=in_q.scale * in_qs[i_idx].scale,
                    quantized_dimension=0,
                    offset=woffs[gate][0]
                )
                in_qs[names['r_h_b']] = QType(
                    dtype=np.int32,
                    scale=o_q.scale * in_qs[r_idx].scale,
                    quantized_dimension=0,
                    offset=woffs[gate][1]
                )


        if input_bits == 16:
            for inp in ['w', 'r']:
                for gate in ['z', 'r', 'h']:
                    gate_prenorm = min(np.min(mulbiases[f"w_{gate}_mulbias"].qnorms), 8)
                    mulbiases[f"{inp}_{gate}_mulbias"].pre_normalization = gate_prenorm
        else:
            gate_prenorm = 0

        mulbiases["state_out_scale"] = MultMulBiasScaleQType(
            scale=out_tanh_sig_scale / o_q.scale, calc_dtype=np.int32)

        out_qs = [o_q]
        if params.output_h_state:
            out_qs.append(in_qs[names['h_state']])

        return QRec.scaled(
            in_qs=in_qs,
            out_qs=out_qs,
            ne16=True,
            rnn_ne16_v2=True,
            per_channel_quant=per_channel_quant,
            sameinstate_scale=same_in_state_scale,
            preset_bias=preset_bias,
            i_qtype=QType(q=act_in_q, bits=32, signed=True),
            extra_bindings=[SigmoidLUTTable()],
            **mulbiases
        )


@params_type(GRUNode)
@in_qs_constraint({'dtype': np.uint8})
@out_qs_constraint({'dtype': np.uint8})
@option_constraint(force_external_size={8, None}, use_ne16=True, ne16_rnn_kernels_v2={True, None})
class GRUMultMultNE16_V2_UInt8(GRUMultMultNE16_V2_Base):

    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_gru(params, in_qs, stats, 8, **kwargs)


@params_type(GRUNode)
@in_qs_constraint({'dtype': np.uint16})
@out_qs_constraint({'dtype': np.uint16})
@option_constraint(force_external_size=16, use_ne16=True, ne16_rnn_kernels_v2={True, None})
class GRUMultMultNE16_V2_UInt16(GRUMultMultNE16_V2_Base):

    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_gru(params, in_qs, stats, 16, **kwargs)
