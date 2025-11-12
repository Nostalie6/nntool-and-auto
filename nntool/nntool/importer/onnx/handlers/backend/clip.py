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
from nntool.graph.types.activations import ReluNode
from ..backend_handler import BackendHandler
from ..handler import onnx_op, ps_description, partial_support
from .math_mixin import BasicMathMixin


@onnx_op("Clip")
@partial_support(True)
@ps_description('clip is only implemented with constant min and max values')
class Clip(BasicMathMixin, BackendHandler):

    @classmethod
    def args_version(cls, node, **kwargs):
        inputs = [-3.402823e+38, 3.402823e+38]
        for idx, inp in enumerate(node.input[1:]):
            if inp:
                nntool_node = kwargs['all_nodes'][inp]
                if not cls.is_constant(nntool_node):
                    raise NotImplementedError(
                        f"{node.name} - clip is only implemented with constant min and max values")
                inputs[idx] = cls.get_constant(nntool_node)

        return super(Clip, cls)._common(
            node,
            params_class=ReluNode,
            params_args={
                'lower_bound': inputs[0],
                'upper_bound': inputs[1]
            },
            constant_operation=lambda x: np.minimum(np.maximum(x, inputs[0]), inputs[1]),
            **kwargs
        )

    @classmethod
    def attr_version(cls, node, **kwargs):
        min_val = node.attrs.get('min', -3.402823e+38)
        max_val = node.attrs.get('max', 3.402823e+38)
        return super(Clip, cls)._common(
            node,
            params_class=ReluNode,
            params_args={
                'lower_bound': min_val,
                'upper_bound': max_val
            },
            constant_operation=lambda x: np.minimum(np.maximum(x, min_val), max_val),
            **kwargs
        )

    @classmethod
    def version_1(cls, node, **kwargs):
        return cls.attr_version(node, **kwargs)

    @classmethod
    def version_6(cls, node, **kwargs):
        return cls.attr_version(node, **kwargs)

    @classmethod
    def version_11(cls, node, **kwargs):
        return cls.args_version(node, **kwargs)

    @classmethod
    def version_12(cls, node, **kwargs):
        return cls.args_version(node, **kwargs)

    @classmethod
    def version_13(cls, node, **kwargs):
        return cls.args_version(node, **kwargs)
