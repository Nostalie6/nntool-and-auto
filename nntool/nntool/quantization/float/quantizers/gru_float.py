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

from nntool.graph.types.rnn import GRUNode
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
@params_type(GRUNode)
@in_qs_constraint(MatchAll({'dtype': set([np.float32, np.float16, bfloat16])}))
@out_qs_constraint(MatchAll({'dtype': set([np.float32, np.float16, bfloat16])}))
class GRUFloat(FloatQuantizionHandler):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        _, dtype = cls.get_float_opts(**kwargs)
        opts = kwargs.get('opts', {})

        names = {val: idx for idx, val in enumerate(GRUNode.INPUT_NAMES)}
        edges = kwargs['G'].indexed_in_edges(params.name)
        in_qs = deepcopy(in_qs)
        if opts["dyn_quantization"]:
            # weights in int8 but everything else in float
            mul_biases_q = {}
            for gate in ['r', 'z', 'h']:
                i_idx = names[f'w_2_{gate}_w']
                r_idx = names[f'r_2_{gate}_w']
                in_qs[i_idx] = QType.from_array_sq(
                    edges[i_idx].from_node.dqvalue,
                    dtype=np.int8, bits=8,
                    narrow_range=opts.get('narrow_weights', True),
                    clip_type=opts['const_clip_type'],
                    quantized_dimension=None,
                    dont_generate_value=True,
                )
                in_qs[r_idx] = QType.from_array_sq(
                    edges[r_idx].from_node.dqvalue,
                    dtype=np.int8, bits=8,
                    narrow_range=opts.get('narrow_weights', True),
                    clip_type=opts['const_clip_type'],
                    quantized_dimension=None,
                    concatenated_nodes=[edges[i_idx].from_node.name],
                )
                mul_biases_q[f'w_2_{gate}_w'] = MultMulBiasScaleFloatQType(
                    dtype=np.float32, scale=in_qs[i_idx].scale)
                mul_biases_q[f'r_2_{gate}_w'] = MultMulBiasScaleFloatQType(
                    dtype=np.float32, scale=in_qs[r_idx].scale)
        else:
            # weights in float
            for gate in ['r', 'z', 'h']:
                w_q = in_qs[names[f'w_2_{gate}_w']]
                in_qs[names[f'w_2_{gate}_w']] = QType(
                    min_val=w_q.min_val,
                    max_val=w_q.max_val,
                    dtype=dtype,
                    dont_generate_value = True)
                w_q = in_qs[names[f'r_2_{gate}_w']]
                in_qs[names[f'r_2_{gate}_w']] = QType(
                    min_val=w_q.min_val,
                    max_val=w_q.max_val,
                    dtype=dtype,
                    concatenated_nodes=[edges[names[f'w_2_{gate}_w']].from_node.name])
        for qbn in ["z_b", "r_b", "w_h_b", "r_h_b", "input", "h_state"]:
            in_qs[names[qbn]] = QType(dtype=dtype)

        out_qs = [QType(dtype=dtype)]
        if params.output_h_state:
            out_qs.append(QType(dtype=dtype))

        if opts["dyn_quantization"]:
            # returning the new weights and biases qs will force backprop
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
