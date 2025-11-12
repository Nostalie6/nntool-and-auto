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
from typing import Sequence

import numpy as np
# pylint: disable=no-name-in-module
from bfloat16 import bfloat16

from nntool.expressions.symbolic.q15_quantization.q15_scaled_quantization import \
    Q15ScaledQuantization
from nntool.expressions.symbolic.symbol import SymbolStats
from nntool.graph.types import ExpressionFusionNode
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.qtype_constraint import MatchAll
from nntool.quantization.quantizer_options import ALLOW_ASYMMETRIC_OUT_OPTION, FORCE_SAME_IN_Q
from nntool.quantization.unified_quantization_handler import (
    in_qs_constraint, options, out_qs_constraint, params_type)

from ..mult_quantization_handler import MultQuantizionHandler

LOG = logging.getLogger('nntool.' + __name__)

ALL_DTYPES = {np.int8, np.uint8, np.int16, np.uint16,
              np.int32, np.uint32, np.float16, bfloat16, np.float32}


@params_type(ExpressionFusionNode)
@in_qs_constraint(MatchAll({'dtype': ALL_DTYPES}))
@out_qs_constraint(MatchAll({'dtype': ALL_DTYPES}))
@options(
    ALLOW_ASYMMETRIC_OUT_OPTION,
    FORCE_SAME_IN_Q
)
class ExpressionFusionMult(MultQuantizionHandler):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        force_out_qs, _ = cls.get_mult_opts(**kwargs)
        opts = kwargs.get('opts', {})

        expression_stats = stats.get_stats_key('expression')
        if expression_stats is None:
            raise ValueError(
                f'no valid range information is present for {params.name}')

        # # expressions need a symmetric input
        # in_qs = cls.force_symmetric(in_qs)

        # if in_qs is None:
        #     LOG.info('expression quantizer for {params.name} was not able to force input symmetric')
        #     return None

        if kwargs['fusion']:
            if in_qs[0].dtype == np.int32:
                in_qs = [QType.from_min_max_sq(
                    *stats.get_range_in(0, dtype=np.int8), dtype=np.int8)] + in_qs[1:]
        else:
            # If dtype is the same for all the inputs and option is set try to force same in_q for all and not float
            if len(set([in_q.dtype for in_q in in_qs])) == 1 \
                and opts['force_same_in_q'] \
                    and not in_qs[0].dtype in [bfloat16, np.float16, np.float32]:
                max_scale_idx = max(
                    [(idx, in_q.scale) for idx, in_q in enumerate(in_qs)], key=lambda x: x[1])[0]
                in_qs = [deepcopy(in_qs[max_scale_idx]) for _ in in_qs]

        symbol_control = SymbolStats(expression_stats)
        # preload the input and output quantization
        # This will force variables to the right scales in the expression quantizer
        # first the input
        prequant = {params.input_symbols[idx]: in_q for idx, in_q in enumerate(in_qs)}

        # if only one dtype is present in the input qtypes
        max_bits_qtype = max(in_qs, key=lambda x: x.dtype_bits)
        default_o_dtype = max_bits_qtype.dtype if max_bits_qtype else np.int8
        # now the output
        for idx, sym_name in enumerate(params.output_symbols):
            if force_out_qs and force_out_qs[idx]:
                o_q = force_out_qs[idx]
            else:
                # cls.check_valid_ranges(params, stats, idx=idx, dirs='out')
                o_q = default_o_dtype
            prequant[sym_name] = o_q

        output_symbols = params.output_symbols

        edge_mappings = kwargs.get('edge_mappings')
        if edge_mappings:
            out_prequant = {edge_mapping[1] if edge_mapping[1] else edge_mapping[0]: edge_mapping[3]
                            for edge_mapping in edge_mappings
                            if edge_mapping}
            prequant.update(out_prequant)
            func_col = kwargs['func_col']
            # do not update params.output_symbols!
            output_symbols = list(output_symbols) + list(edge_mapping[1] for edge_mapping in edge_mappings if edge_mapping and edge_mapping[1])
        else:
            func_col = params.func_col

        qfunc_col = func_col.quantize(Q15ScaledQuantization,
                                      symbol_control,
                                      quantize_inputs=False,
                                      qtypes=prequant,
                                      opts=kwargs.get('opts', {}),
                                      scheme="scaled")
        in_qs = [qfunc_col.find(name).qrec.to_qtype() for name in qfunc_col.input_names
                 if name not in qfunc_col.constant_buffer_names]  # avoid LUT table inputs

        o_qs = [prequant[sym_name] for sym_name in output_symbols]

        qrec = QRec.scaled(in_qs=in_qs,
                           out_qs=o_qs,
                           qfunc_col=qfunc_col)
        qrec.extra_bindings = qfunc_col.constant_buffers

        return qrec

    @classmethod
    def can_handle_asymmetric_input(cls, params, **kwargs):
        return True

#pylint: disable=arguments-differ
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs: Sequence[QType], **kwargs):
        _, dtype = cls.get_mult_opts(**kwargs)
        return super()._get_in_qs_from_stats(params, stats, in_qs, default_dtype=dtype, **kwargs)
