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

from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.onnx.common import TensorTypeInferenceMixin
from nntool.quantization.qtype import QType

from ..backend_handler import BackendHandler
from ..handler import onnx_op

@onnx_op("DequantizeLinear")
class DequantizeLinear(ConstantMixin, BackendHandler, TensorTypeInferenceMixin):


    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        inputs = [all_nodes[inp] for inp in node.input]
        axis = node.attrs.get('axis', None)
        x = inputs[0]
        scale = cls.get_constant(inputs[1])
        if len(inputs) > 2:
            zero_point = cls.get_constant(inputs[2]) if len(inputs) > 2 else None
            dtype = zero_point.dtype
        else:
            zero_point = None
            dtype = cls.get_numpy_dtype(kwargs['onnx_graph'], node.input[0])

        qtype = QType(
            dtype=dtype, scale=scale,
            zero_point=zero_point, quantized_dimension=axis)

        if cls.is_constant(x):
            if x[0].qtype is not None:
                x[0].value = qtype.quantize(x[0].dqvalue)
            x[0].qtype = qtype

        all_nodes[node.input[0]] = tuple(list(x)[0:3] + [qtype])
        all_nodes[node.output[0]] = tuple(list(x)[0:3] + [None])
        return x[0]

    @classmethod
    def version_10(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_13(cls, node, **kwargs):
        return cls._common(node, **kwargs)
