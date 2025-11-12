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

from copy import deepcopy

import numpy as np
from bfloat16 import bfloat16

from nntool.graph.types.lstm import LSTMNode
from nntool.quantization.float.float_quantization_handler import \
    FloatQuantizionHandler
from nntool.quantization.float.quantizers.expression_fusion_float import \
    FORCED_DTYPES
from nntool.quantization.multiplicative.scaling_qtypes import MultMulBiasScaleFloatQType
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.qtype_constraint import MatchAll
from nntool.quantization.quantizer_options import FORCE_INTERNAL_DTYPE, CONST_CLIP_TYPE_OPTION, DYN_QUANT, QUANTIZED_DIMENSION_OPTION, NARROW_WEIGHTS_OPTION
from nntool.quantization.unified_quantization_handler import (
    in_qs_constraint, options, out_qs_constraint, params_type)


@options(
    FORCE_INTERNAL_DTYPE,
    CONST_CLIP_TYPE_OPTION,
    DYN_QUANT,
    QUANTIZED_DIMENSION_OPTION,
    NARROW_WEIGHTS_OPTION,
)
@params_type(LSTMNode)
@in_qs_constraint(MatchAll({'dtype': set([np.float32, np.float16, bfloat16])}))
@out_qs_constraint(MatchAll({'dtype': set([np.float32, np.float16, bfloat16])}))
class LSTMFloat(FloatQuantizionHandler):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        _, dtype = cls.get_float_opts(**kwargs)
        opts = kwargs.get('opts', {})
        names = {val: idx for idx, val in enumerate(LSTMNode.INPUT_NAMES)}
        edges = kwargs['G'].indexed_in_edges(params.name)
        in_qs = deepcopy(in_qs)

        if opts["dyn_quantization"]:
            mul_biases_q = {}
            for gate in ['i', 'o', 'c', 'f']:
                i_idx = names[f'i_2_{gate}_w']
                r_idx = names[f'r_2_{gate}_w']
                in_qs[i_idx] = QType.from_array_sq(
                    np.concatenate([edges[i_idx].from_node.dqvalue, edges[r_idx].from_node.dqvalue], axis=1),
                    dtype=np.int8, bits=8,
                    narrow_range=opts.get('narrow_weights', True),
                    clip_type=opts['const_clip_type'],
                    quantized_dimension=None,
                    dont_generate_value=True,
                )
                in_qs[r_idx] = QType.from_array_sq(
                    np.concatenate([edges[i_idx].from_node.dqvalue, edges[r_idx].from_node.dqvalue], axis=1),
                    dtype=np.int8, bits=8,
                    narrow_range=opts.get('narrow_weights', True),
                    clip_type=opts['const_clip_type'],
                    quantized_dimension=None,
                    concatenated_nodes=[edges[i_idx].from_node.name],
                )
                mul_biases_q[f'i_2_{gate}_w'] = MultMulBiasScaleFloatQType(
                    dtype=np.float32, scale=in_qs[i_idx].scale)
                mul_biases_q[f'r_2_{gate}_w'] = MultMulBiasScaleFloatQType(
                    dtype=np.float32, scale=in_qs[r_idx].scale)
        else:
            scale_pairs = {chan: ('i_2_%s_w' % chan, 'r_2_%s_w' % chan)
                        for chan in ['i', 'o', 'c', 'f']}
            for scale_pair in scale_pairs.values():
                w_q = in_qs[names[scale_pair[0]]]
                in_qs[names[scale_pair[0]]] = QType(
                    min_val=w_q.min_val,
                    max_val=w_q.max_val,
                    dtype=dtype,
                    dont_generate_value=True)
                w_q = in_qs[names[scale_pair[1]]]
                in_qs[names[scale_pair[1]]] = QType(
                    min_val=w_q.min_val,
                    max_val=w_q.max_val,
                    dtype=dtype,
                    concatenated_nodes=[edges[names[scale_pair[0]]].from_node.name])
        for qbn in ["i_b", "f_b", "c_b", "o_b", "input", "i_state", "c_state"]:
            in_qs[names[qbn]] = QType(dtype=dtype)

        out_qs = [QType(dtype=dtype)]
        if params.output_h_state:
            out_qs.append(QType(dtype=dtype))
        if params.output_c_state:
            out_qs.append(QType(dtype=dtype))

        if opts["dyn_quantization"]:
            return QRec.float(
                in_qs=in_qs,
                out_qs=out_qs,
                float_dtype=dtype,
                mul_biases_q=mul_biases_q,
                dyn_quant=True
            )

        int_dtype = kwargs['opts'].get('force_internal_dtype')
        if int_dtype:
            int_dtype = FORCED_DTYPES.get(int_dtype, np.float32)
        else:
            int_dtype = dtype
        return QRec.float(
            in_qs=in_qs,
            out_qs=out_qs,
            float_dtype=dtype,
            internal_dtype=int_dtype
        )
