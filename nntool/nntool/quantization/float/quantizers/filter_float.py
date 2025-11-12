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
from nntool.graph.types import Conv2DNode, TransposeConv2DNode, LinearNode
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.quantization.float.float_quantization_handler import \
    FloatQuantizionHandler
from nntool.quantization.multiplicative.scaling_qtypes import MultMulBiasScaleFloatQType
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.quantizer_options import HWC_OPTION, DYN_QUANT, CONST_CLIP_TYPE_OPTION, QUANTIZED_DIMENSION_OPTION, NARROW_WEIGHTS_OPTION
from nntool.quantization.unified_quantization_handler import (in_qs_constraint,
                                                       options,
                                                       out_qs_constraint,
                                                       params_type)

AT_CHW_KER_IN_ORDER = [['c', 'h', 'w'], ['out_c', 'in_c', 'h', 'w'], ['out_c']]
AT_CHW_KER_OUT_ORDER = [['c', 'h', 'w']]
AT_HWC_KER_IN_ORDER = [['h', 'w', 'c'], ['out_c', 'h', 'w', 'in_c'], ['out_c']]
AT_HWC_KER_OUT_ORDER = [['h', 'w', 'c']]


@options(
    HWC_OPTION,
    DYN_QUANT,
    CONST_CLIP_TYPE_OPTION,
    QUANTIZED_DIMENSION_OPTION,
    NARROW_WEIGHTS_OPTION,
)
@params_type(Conv2DNode, TransposeConv2DNode, LinearNode)
@in_qs_constraint({'dtype': set([np.float32, np.float16, bfloat16])})
@out_qs_constraint({'dtype': set([np.float32, np.float16, bfloat16])})
class FilterFloat(FloatQuantizionHandler):

    @classmethod
    def get_quantized_dimension(cls, params, opts):
        if opts['quantized_dimension'] == 'tensor':
            return None
        elif opts['quantized_dimension'] == 'channel':
            return params.filter_dim.get_order_idx('out_c')
        return None

    @classmethod
    def get_weights_node(cls, G, params):
        edges = G.indexed_in_edges(params.name)
        if len(edges) != 3:
            raise ValueError(f"didn't find 3 input edges on {params.name}")
        return edges[1].from_node

    @classmethod
    def get_biases_node(cls, G, params):
        edges = G.indexed_in_edges(params.name)
        if len(edges) != 3:
            raise ValueError(f"didn't find 3 input edges on {params.name}")
        return edges[2].from_node

    @classmethod
    def _dyn_quantize(cls, params, in_qs, stats, **kwargs):
        force_out_qs, dtype = cls.get_float_opts(**kwargs)
        opts = kwargs.get('opts', {})
        fusion = kwargs.get('fusion', None)
        G = kwargs['G']
        weights_node = cls.get_weights_node(G, fusion if fusion else params)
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
        # elif opts["force_wqtype"]:
        #     weights_q = deepcopy(opts["force_wqtype"])
        else:
            weights_q = QType.from_array_sq(arr=weights_node.dqvalue,
                                            quantized_dimension=cls.get_quantized_dimension(
                                                params, opts),
                                            dtype=np.int8, narrow_range=opts['narrow_weights'],
					    clip_type=opts['const_clip_type'])

        mul_biases_q = MultMulBiasScaleFloatQType(
            dtype=np.float32,
            scale=weights_q.scale
        )
        # returning the new weights and biases qs will force backprop
        return QRec.float(
            in_qs=[QType(dtype=dtype), weights_q, QType(dtype=dtype)],
            out_qs=[QType(dtype=dtype)],
            mul_biases_q=mul_biases_q,
            dyn_quant=True
        )

    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        force_out_qs, dtype = cls.get_float_opts(**kwargs)
        if force_out_qs and any(qtype.dtype != dtype for qtype in force_out_qs if qtype is not None):
            return None
        # all inputs and outputs are set to the required float type
        opts = kwargs['opts']
        if opts['hwc'] or isinstance(params, TransposeConv2DNode):
            cls.check_order(params, AT_HWC_KER_IN_ORDER, AT_HWC_KER_OUT_ORDER)
        else:
            cls.check_order(params, AT_CHW_KER_IN_ORDER, AT_CHW_KER_OUT_ORDER)
        if opts["dyn_quantization"]:
            return cls._dyn_quantize(params, in_qs, stats, **kwargs)

        return QRec.float(in_qs=[QType(dtype=dtype)
                                 for _ in range(3)],
                          out_qs=[QType(dtype=dtype)],
                          float_dtype=dtype)
