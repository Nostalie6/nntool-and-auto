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
from collections import Counter
from operator import attrgetter
from typing import Sequence

import numpy as np

from nntool.graph.types import ConcatNode
from nntool.quantization.qtype import QType
from nntool.quantization.qtype_constraint import MatchAll
from nntool.quantization.quantizer_options import ALLOW_ASYMMETRIC_OUT_OPTION
from nntool.quantization.quantizers.concat_mixin import ConcatMixin
from nntool.quantization.unified_quantization_handler import (
    in_qs_constraint, needs_stats, options, out_qs_constraint, params_type)

from ..mult_quantization_handler import MultQuantizionHandler

LOG = logging.getLogger('nntool.' + __name__)


@params_type(ConcatNode)
@in_qs_constraint(MatchAll({'dtype': {np.int8, np.uint8, np.int16, np.uint16}}))
@out_qs_constraint({'dtype': {np.int8, np.uint8, np.int16, np.uint16}})
@needs_stats(False)
@options(
    ALLOW_ASYMMETRIC_OUT_OPTION
)
class ConcatMult(MultQuantizionHandler, ConcatMixin):

    KTYPE = 'scaled'

    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        return cls._handle(params, in_qs, stats, **kwargs)

    @classmethod
    def _get_common_q(cls, in_qs, **kwargs):
        # if all the inputs are not the same then force all of them to the maximum input size with a Q that
        # fits the most int bits

        # take maximum amount of inputs of a type to force that type

        # get min and max representable range from each QType
        # get max size dtype qtypes
        # if one can represent range then return that
        # else return new with same dtype
        # vote for asymmetric
        if kwargs.get('v3_quant'):
            max_rep = max(in_q.max for in_q in in_qs)
            min_rep = min(in_q.min for in_q in in_qs)
            sorted_bits = sorted(in_qs, key=attrgetter('bits'), reverse=True)
            sorted_bits = list(
                filter(lambda x: x.bits >= sorted_bits[0].bits, sorted_bits))
            candidates = list(
                filter(lambda x: x.max >= max_rep and x.min <= min_rep, sorted_bits))
            if candidates: # we have an incomming qtype that can represent
                # choose the most common dtype
                dtype_voted = Counter(in_q.dtype for in_q in candidates).most_common(1)[0][0]
                return list(filter(lambda x: x.dtype == dtype_voted, candidates))[0]
            # nothing can represent. choose the most common dtype
            dtype_voted = Counter(in_q.dtype for in_q in sorted_bits).most_common(1)[0][0]
            opts = kwargs.get('opts', {})
            return QType.from_min_max_sq(
                min_rep,
                max_rep,
                dtype=dtype_voted,
                asymmetric=opts.get('allow_asymmetric_out'))

        max_scale_idx = max(
            [(idx, in_q.scale) for idx, in_q in enumerate(in_qs)], key=lambda x: x[1])[0]
        return in_qs[max_scale_idx]

#pylint: disable=arguments-differ
    @classmethod
    def _get_in_qs_from_stats(cls, params, stats, in_qs: Sequence[QType], **kwargs):
        _, dtype = cls.get_mult_opts(**kwargs)
        return super()._get_in_qs_from_stats(params, stats, in_qs, default_dtype=dtype, **kwargs)
