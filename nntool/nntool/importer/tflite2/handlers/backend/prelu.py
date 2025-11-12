# Copyright (C) 2023 GreenWaves Technologies, SAS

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

from nntool.graph.types import LeakyNode, PReLUOpNode
from nntool.importer.common.constant_mixin import ConstantMixin

from ..backend_handler import BackendHandler
from ..handler import tflite_op, partial_support, ps_description
from .math_mixin import ArithmeticMixin, BasicMathMixin


@tflite_op("PRELU")
@partial_support(True)
@ps_description("only scalar slopes are supported")
class PRelu(ConstantMixin, BackendHandler):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        inputs = [all_nodes[t] for t in node.input]
        slope = cls._verify_constant(inputs[1])
        # assert slope.size == 1 or \
        #     slope.shape == tuple(([1] * (len(inputs[0][2].known_shape) - 1)) + [inputs[0][2].shape[-1]]), \
        #     "Only slope scalar or along channels dim"
        if slope.size == 1:
            return BasicMathMixin._common(
                node,
                params_class=LeakyNode,
                params_args={'leak_factor': slope},
                constant_operation=lambda x: np.where(x>0, x, x*slope),
                **kwargs)
        else:
            return ArithmeticMixin._common(
                node,
                params_class=PReLUOpNode,
                constant_operation=lambda x: np.where(x>0, x, x*slope),
                **kwargs)


    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)
