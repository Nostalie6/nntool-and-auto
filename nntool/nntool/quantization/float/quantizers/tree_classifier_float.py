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


import numpy as np
from bfloat16 import bfloat16
from nntool.quantization.float.float_quantization_handler import \
    FloatQuantizionHandler
from nntool.graph.types import TreeEnsembleClassifierNode
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.unified_quantization_handler import (in_qs_constraint,
                                                       out_qs_constraint,
                                                       params_type)


@params_type(TreeEnsembleClassifierNode)
@in_qs_constraint({'dtype': set([np.float32, np.float16, bfloat16])})
@out_qs_constraint(
    {'dtype': set([np.int32, np.int16, np.int8])},
    {'dtype': set([np.float32, np.float16, bfloat16])})
class TreeEnsembleClassifierFloat(FloatQuantizionHandler):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        force_out_qs, dtype = cls.get_float_opts(**kwargs)
        if force_out_qs and any(qtype.dtype != dtype for qtype in force_out_qs if qtype is not None):
            return None
        out_edges = kwargs['cur_G'].indexed_out_edges(params)
        out_qs = [QType(dtype=np.int16)] if len(out_edges) == 1 else [QType(dtype=np.int16), QType(dtype=dtype)]
        return QRec.float(in_qs=[QType(dtype=dtype)],
                          out_qs=out_qs,
                          float_dtype=dtype)
