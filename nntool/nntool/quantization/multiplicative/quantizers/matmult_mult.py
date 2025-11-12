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

import numpy as np
from nntool.graph.types import ConstantInputNode, MatMulOpNode, TransposeNode
from nntool.graph.types.base import NNEdge
from nntool.graph.types.tensor_arithmetic import MatMulTransposedNode
from nntool.quantization.multiplicative.quantizers.filter_mult import (
    FilterMultBase, check_filter_options)
from nntool.quantization.multiplicative.quantizers.rnn_mult_ne16 import \
    limit_input_precision
from nntool.quantization.multiplicative.scaling_qtypes import \
    MultMulBiasScaleQType
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.quantizer_options import *
from nntool.quantization.unified_quantization_handler import (
    in_qs_constraint, option_constraint, options, out_qs_constraint,
    params_type)
from nntool.utils.graph import GraphView
from nntool.utils.stats_funcs import count_bits, max_error


LOG = logging.getLogger('nntool.' + __name__)


@options(
    CONST_CLIP_TYPE_OPTION,
    NE16_WEIGHT_BITS_OPTION,
    USE_NE16_OPTION,
    NE16_MODE16_PREBIAS_OPTION,
    FORCE_INPUT_SIZE_OPTION,
    FORCE_OUTPUT_SIZE_OPTION,
    MAX_PRECISION_LIMIT_OPTION,
    ALLOW_ASYMMETRIC_OUT_OPTION,
)
class MatMultMultBase(FilterMultBase):
    @classmethod
    def get_quantized_dimension(cls, params, opts):
        if opts['quantized_dimension'] == 'tensor':
            return None
        elif opts['quantized_dimension'] == 'channel':
            return 0
        return None

    @classmethod
    def move_constant(cls, G: GraphView, params, in_qs):
        # looks for a constant on one of the inputs
        # if there is one we can scale by the second dimension of the second
        # tensor. If the constant is on the first tensor then move to the second
        # and transpose the operation
        in_edges = G.indexed_in_edges(params.name)
        in1_node = in_edges[0].from_node
        in2_node = in_edges[1].from_node

        if isinstance(in2_node, ConstantInputNode):
            return in2_node, in_qs
        elif isinstance(in1_node, ConstantInputNode):
            if len(params.in_dims) > 2:
                # check if the bias has the correct length to move constant
                # it must have a length equal to the second tensors second dimension after transpose
                bias_size = params.in_dims[2].size()
                in1_shape = params.in_dims[0].shape
                const_ax_bias = in1_shape[0] if isinstance(params, MatMulTransposedNode) else in1_shape[1]
                if const_ax_bias != bias_size:
                    bias_node = in_edges[2].from_node
                    if np.all(bias_node.value == 0):
                        bias_node.value = np.zeros((const_ax_bias))
                    else:
                        return None, in_qs
            for edge in in_edges[:2:]:
                G.remove_edge(edge)
            to_idx = 1
            # swap edges to move constant onto input 2
            for edge in in_edges[:2:]:
                new_edge = NNEdge(from_node=edge.from_node, to_node=edge.to_node,
                                  from_idx=edge.from_idx, to_idx=to_idx)
                G.add_edge(new_edge)
                to_idx = 1 - to_idx
            # use A.B = (BT.AT)T identity
            if not isinstance(params, MatMulTransposedNode):
                tin1 = TransposeNode(G.unique_name(
                    f'{params.name}_tin1'), transpose=(1, 0))
                G.insert_node_before(tin1, params)
                tin2 = TransposeNode(G.unique_name(
                    f'{params.name}_tin2'), transpose=(1, 0))
                G.insert_node_before(tin2, params, to_idx=1)
            tout = TransposeNode(G.unique_name(
                f'{params.name}_tout'), transpose=(1, 0))
            G.insert_node_after(params, tout)
            G.add_dimensions()
            LOG.warning(
                'transposes inserted on %s - rerun adjust', params.name)
            return in1_node, [in_qs[1], in_qs[0]] + in_qs[2::]
        else:
            return None, in_qs

@params_type(MatMulOpNode)
@in_qs_constraint({'dtype': set([np.int8])})
@out_qs_constraint({'dtype': set([np.int8, np.int32])})
@option_constraint(check_filter_options(False, input_size={8, None}, output_size={8, None}))
class MatMultMultSW8(MatMultMultBase):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        # copy in_qs because we may modify it
        in_qs = in_qs.copy()
        opts = kwargs['opts']
        fusion = kwargs.get('fusion', None)

        force_out_qs, out_dtype = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]

        G = kwargs['G']
        # only attempt channel scaling if the second input is constant
        # if len(in_qs) > 2:
        in2_node, in_qs = cls.move_constant(
            G, fusion if fusion else params, in_qs)
        if in2_node:
            kwargs['graph_update']['requires_adjust'] = True
            in_q2 = QType.from_array_sq(
                arr=in2_node.dqvalue,
                quantized_dimension=(len(in2_node.dqvalue.shape) -
                                     (2 if isinstance(params, MatMulTransposedNode) else 1)),
                dtype=np.int8,
                narrow_range=True,
                bits=8,
                clip_type=opts['const_clip_type'])
        else:
            in_q2 = in_qs[1].make_symmetric_signed()

        in_q1 = in_qs[0].make_symmetric_signed()

        # min_val, max_val = cls.get_min_max(
        #     fusion, stats, kwargs['all_stats'], params)

        if force_out_q:
            o_q = force_out_q
            # can't be forced to something not np.int8
            if (o_q.dtype != np.int8 and o_q.dtype != np.int32) or o_q.asymmetric:
                return None
            LOG.debug(f'node {params.name} output forced to range {o_q.min}/{o_q.max} '
                      f'{"asymmetric" if o_q.asymmetric else "symmetric"}')
        else:
            # cls.check_valid_ranges(params, stats, idx=0, dirs='out')
            # min_val, max_val = stats['range_out'][0]['min'], stats['range_out'][0]['max']
            o_q = QType.from_min_max_sq(*stats.get_range_out(0, dtype=out_dtype),
                                        dtype=out_dtype)
        if len(in_qs) == 3:
            bias_scale = in_q1.scale * in_q2.scale
            quantized_dimension = None if len(bias_scale) == 1 else 0
            biases_q = QType(
                dtype=np.int32,
                scale=in_q1.scale * in_q2.scale,
                quantized_dimension=quantized_dimension)

            range_out = stats.get_stats_key("range_out")[0]
            if range_out.get("per_axis") and quantized_dimension:
                range_out = range_out["per_axis"][-1]
                if len(range_out['min']) != len(biases_q.scale):
                    LOG.warning("range collected before adjust and probably the per-axis are in a wrong order")
                    range_out = stats.get_stats_key("range_out")[0]

            max_accum_bits = np.maximum(
                count_bits(np.round(range_out['min'] / biases_q.scale)),
                count_bits(np.round(range_out['max'] / biases_q.scale))
            )
            available_bits = 31 - max_accum_bits
            mul_biases_q = MultMulBiasScaleQType(
                dtype=np.uint8,
                available_bits=available_bits,
                scale=in_q1.scale * in_q2.scale / o_q.scale
            )

            # recalculate bias offset now that qbiases and qnorms are defined in the mulbias
            biases_q.offset = cls.calculate_bias_offset(
                params, bias_scale.shape[0], in_q1, in2_node, in_q2, o_q, mul_biases_q, axis=1)
            out_in_qs = [in_q1, in_q2, biases_q]
        else:
            out_in_qs = [in_q1, in_q2]

        mul_biases_q = MultMulBiasScaleQType(
            scale=(in_q1.scale*in_q2.scale)/o_q.scale)

        return QRec.scaled(in_qs=out_in_qs,
                           out_qs=[o_q],
                           mul_biases_q=mul_biases_q)


class MatMultMultNE16Base(MatMultMultBase):
    @classmethod
    def _quantize_ne16(cls, params, in_qs, stats, input_dtype, **kwargs):
        # copy in_qs because we may modify it
        in_qs = in_qs.copy()
        opts = kwargs['opts']
        fusion = kwargs.get('fusion', None)
        input_bits = 16 if input_dtype in (np.uint16, np.int16) else 8
        preset_bias = input_bits == 16 # and opts["ne16_mode16_prebias"]

        force_out_qs, out_dtype = cls.get_mult_opts(**kwargs)
        force_out_q = force_out_qs and force_out_qs[0]

        G = kwargs['G']
        # only attempt channel scaling if we have a bias
        in2_node, in_qs = cls.move_constant(
            G, fusion if fusion else params, in_qs)
        if not in2_node:
            raise ValueError(
                f"Not supported in NE16 this matmul {params.name}")

        w1, h1 = params.in_dims[0].shape[0], params.in_dims[0].shape[1]
        h2, w2 = params.in_dims[1].shape[0], params.in_dims[1].shape[1]
        #h2_padded = roundup(h2, input_bits == 16)
        #kwargs['graph_update']['requires_adjust'] = True
        wbits = (min(in_qs[1].bits, opts['weight_bits'])
                 if 'weight_bits' not in opts['set_on_node'] else opts['weight_bits'])
        if in2_node.imported_quantized_qtype:
            print("Load import_quantized_qtype")
            in_q2 = in2_node.imported_quantized_qtype
            if in_q2.dtype != np.uint8:
                in_q2 = QType(
                    scale=in_q2.scale,
                    min_val=in_q2.min_val,
                    max_val=in_q2.max_val,
                    zero_point=np.uint8(128),
                    dtype=np.uint8,
                    bit_pack=8,
                    bits=8,
                    quantized_dimension=cls.get_quantized_dimension(params, opts),
                    no_compression=True
                )
        elif in2_node.qtype and opts['w_qtype_from_import']:
            print(f"Load qtype from the imported constant weight node Asym:{in2_node.qtype.asymmetric and (cls.get_quantized_dimension(params, opts) is None)}")
            in_q2 = QType.from_min_max_sq(
                in2_node.qtype.min_val,
                in2_node.qtype.max_val,
                dtype=np.uint8,
                bits=wbits,
                quantized_dimension=cls.get_quantized_dimension(params, opts),
                narrow_range=in2_node.qtype.narrow_range, # opts["narrow_weights"],
                bit_pack=wbits,
                no_compression=True,
                asymmetric=in2_node.qtype.asymmetric and (cls.get_quantized_dimension(params, opts) is None)
            )
        elif opts["force_wqtype"]:
            in_q2 = deepcopy(opts["force_wqtype"])
        else:
            in_q2 = QType.from_array_sq(
                arr=in2_node.dqvalue,
                quantized_dimension=cls.get_quantized_dimension(params, opts),
                dtype=np.uint8,
                narrow_range=opts['narrow_weights'],
                bit_pack=wbits,
                no_compression=True,
                bits=wbits,
                clip_type=opts['const_clip_type'])

        # in_q2 = QType.from_array_sq(
        #     arr=in2_node.dqvalue,
        #     quantized_dimension=0,
        #     dtype=np.uint8,
        #     narrow_range=True,
        #     bit_pack=opts['weight_bits'],
        #     no_compression=True,
        #     bits=opts['weight_bits'],
        #     clip_type=opts['const_clip_type']
        #     #resize=((h2, w2), (h2_padded, w2))
        # )

        in_q1 = QType.from_min_max_sq(in_qs[0].min_val, in_qs[0].max_val,
                                      dtype=input_dtype,
                                      asymmetric=True)
        in_q1 = limit_input_precision(
            params, input_bits, in_q1, w1, False, opts['weight_bits'],
            opts.get('max_precision_limit',
                     MAX_PRECISION_LIMIT_OPTION['default']),
            out_ranges=stats.get_range_out(0, dtype=out_dtype),
            w_qs=[in_q2])

        if force_out_q:
            o_q = force_out_q
            LOG.debug(f'node {params.name} output forced to range {o_q.min}/{o_q.max} '
                      f'{"asymmetric" if o_q.asymmetric else "symmetric"}')
        else:
            force_output_size = opts.get('force_output_size')
            if force_output_size is None:
                force_output_size = 8
            out_dtype = np.uint8 if force_output_size == 8 else np.uint16
            o_q = QType.from_min_max_sq(*stats.get_range_out(0, dtype=out_dtype),
                                        dont_copy_attr=['ne16'],
                                        asymmetric=True,
                                        dtype=out_dtype)
        if len(in_qs) == 3:
            biases_q = QType(
                dtype=np.int32, scale=in_q1.scale * in_q2.scale,
                ne16_biases=(not preset_bias),
                quantized_dimension=0)

            range_out = stats.get_stats_key("range_out")[0]
            if range_out.get("per_axis"):
                range_out = range_out["per_axis"][-1]
                if len(range_out['min']) != len(biases_q.scale):
                    LOG.warning("range collected before adjust and probably the per-axis are in a wrong order")
                    range_out = stats.get_stats_key("range_out")[0]

            max_accum_bits = np.maximum(
                count_bits(np.round(range_out['min'] / biases_q.scale)),
                count_bits(np.round(range_out['max'] / biases_q.scale))
            )
            available_bits = 31 - max_accum_bits
            mul_biases_q = MultMulBiasScaleQType(
                dtype=np.uint8,
                available_bits=available_bits,
                scale=in_q1.scale * in_q2.scale / o_q.scale
            )

            # recalculate bias offset now that qbiases and qnorms are defined in the mulbias
            biases_q.offset = cls.calculate_bias_offset(
                params, in2_node.dqvalue.shape[0], in_q1, in2_node, in_q2, o_q, mul_biases_q, axis=1)
            out_in_qs = [in_q1, in_q2, biases_q]
        else:
            mul_biases_q = MultMulBiasScaleQType(
                dtype=np.uint8,
                scale=in_q1.scale * in_q2.scale / o_q.scale
            )
            out_in_qs = [in_q1, in_q2]

        o_q.attr.ne16 = True

        if preset_bias:
            prenorm = min(np.min(np.min(mul_biases_q.qnorms)), 8)
        else:
            prenorm = 0
        mul_biases_q.pre_normalization = prenorm

        return QRec.scaled(in_qs=out_in_qs,
                           out_qs=[o_q],
                           mul_biases_q=mul_biases_q,
                           ne16=True)


@params_type(MatMulOpNode)
@in_qs_constraint({'dtype': set([np.uint8])})
@out_qs_constraint({'dtype': set([np.uint8, np.int8, np.uint16, np.int16, np.int32])})
@option_constraint(check_filter_options(True, input_size={8, None}, output_size={8, 16, None}))
class MatMultMultNE16_8v8(MatMultMultNE16Base):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_ne16(params, in_qs, stats, np.uint8, **kwargs)


@params_type(MatMulOpNode)
@in_qs_constraint({'dtype': set([np.uint16])})
@out_qs_constraint({'dtype': set([np.uint8, np.int8, np.uint16, np.int16, np.int32])})
@option_constraint(check_filter_options(True, input_size={16, None}, output_size={8, 16, None}))
class MatMultMultNE16_16v8(MatMultMultNE16Base):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._quantize_ne16(params, in_qs, stats, np.uint16, **kwargs)
