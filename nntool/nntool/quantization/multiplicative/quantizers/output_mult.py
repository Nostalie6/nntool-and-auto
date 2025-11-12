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
from typing import Sequence

import numpy as np
from nntool.graph.types import OutputNode
from nntool.graph.types.base import NNNodeBase
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
#pylint: disable=wildcard-import,unused-wildcard-import
from nntool.quantization.quantizer_options import *
from nntool.quantization.unified_quantization_handler import (out_qs_constraint, options,
                                                       params_type, needs_stats)

from ..mult_quantization_handler import MultQuantizionHandler


@params_type(OutputNode)
@out_qs_constraint({'dtype': set([np.int8, np.uint8, np.int16])})
@needs_stats(False)
@options(
    QTYPE_IND_OPTION,
    ALLOW_ASYMMETRIC_OUT_OPTION_DEFAULT_FALSE)
class OutputMult(MultQuantizionHandler):
    @classmethod
    def _quantize(cls, params: NNNodeBase, in_qs: Sequence[QType], stats, **kwargs):
        opts = kwargs['opts']

        in_q_ind = opts.get('qtype_ind')
        if in_q_ind:
            in_q = deepcopy(in_q_ind)
            return QRec.scaled(in_qs=[in_q], out_qs=[in_q])

        in_q = deepcopy(in_qs[0])
        dtypes_out = opts.get('dtypes_out')
        if dtypes_out and dtypes_out[0]:
            if isinstance(dtypes_out, str):
                out_dtype = dtypes_out
            else:
                out_dtype = dtypes_out[0]
            if isinstance(out_dtype, str):
                out_dtype = getattr(np, out_dtype)
            if in_q.dtype != out_dtype:
                min_val, max_val = stats.get_range_out(0, dtype=out_dtype)
                asymmetric = opts.get('allow_asymmetric_out') or min_val == 0
                in_q = QType.from_min_max_sq(min_val, max_val,
                                            dtype=out_dtype,
                                            asymmetric=asymmetric)
                return QRec.scaled(in_qs=[in_q], out_qs=[in_q])

        if not params.not_used and in_q.asymmetric and not opts.get('allow_asymmetric_out'):
            in_q = cls.force_symmetric(in_qs)
            if in_q is None:
                return None
            in_q = in_q[0]
        return QRec.scaled(in_qs=[in_q], out_qs=[in_q])
