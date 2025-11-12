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
from nntool.graph.types import ConvFusionNode, LinearFusionNode, ActivationFusionNode
from nntool.quantization.multiplicative.quantizers.filter_mult import (can_ne16,
                                                                check_option)
from nntool.quantization.new_qrec import QRec
from nntool.quantization.unified_quantization_handler import (fusion_handler,
                                                       in_qs_constraint,
                                                       option_constraint,
                                                       out_qs_constraint,
                                                       params_type)

from ..mult_quantization_handler import MultQuantizionHandler

@params_type(ConvFusionNode, LinearFusionNode, ActivationFusionNode)
@in_qs_constraint({'dtype': {np.int8, np.int16, np.uint8, np.uint16}})
@out_qs_constraint({'dtype': {np.int8, np.int16, np.uint8, np.uint16}})
@fusion_handler
class FusionMult(MultQuantizionHandler):
    @classmethod
    def _quantize(cls, params, in_qs, stats, **kwargs):
        out_qs = kwargs['out_qs']
        assert out_qs
        return QRec.scaled(in_qs=in_qs, out_qs=out_qs)
