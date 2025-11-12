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
from nntool.graph.types.activations import LeakyNode
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.onnx.handlers.backend.math_mixin import BasicMathMixin

from ..backend_handler import BackendHandler
from ..handler import onnx_op, partial_support, ps_description


@onnx_op("PRelu")
@partial_support(True)
@ps_description("only scalar slopes are supported")
class PRelu(BasicMathMixin, BackendHandler, ConstantMixin):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        inputs = [all_nodes[inp] for inp in node.input]
        slope = cls.get_constant(inputs[1])
        return super(PRelu, cls)._common(node,
                                        params_class=LeakyNode,
                                        params_args={'leak_factor': slope},
                                        constant_operation=lambda x: np.where(x>0, x, x*slope),
                                        **kwargs)

    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_6(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_7(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_9(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_16(cls, node, **kwargs):
        return cls._common(node, **kwargs)
