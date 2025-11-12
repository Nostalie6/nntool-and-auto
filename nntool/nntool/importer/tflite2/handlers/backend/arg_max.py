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
from nntool.graph.dim import Dim
from nntool.graph.types.base import NNEdge
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.graph.types.tensor_arithmetic import ArgMaxNode
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.tflite2.common import TFLiteImportException
from nntool.importer.tflite2.tflite_schema_head.ArgMaxOptions import ArgMaxOptions

from ..backend_handler import BackendHandler
from ..handler import tflite_op


@tflite_op("ARG_MAX")
class ArgMax(BackendHandler, ConstantMixin):

    @classmethod
    def _common(cls, node, **kwargs):
        opts = kwargs['opts']
        G = kwargs['G']
        all_nodes = kwargs['all_nodes']
        node_opts = node.get_options(ArgMaxOptions)
        inputs = [all_nodes[t] for t in node.input]
        x = inputs[0]
        x_shape = x[2].shape
        if len(inputs) > 1:
            dimension = cls._verify_constant(inputs[1]).flatten()
            node.input[1].used = True
        else:
            TFLiteImportException(
                f"Cannot assess axis dimension for ArgMax Parameter: {node.name}")

        if cls.is_constant(x):
            val = np.argmax(cls.get_constant(x), axis=dimension)
            params = ConstantInputNode(node.name, value=val,
                                       dims=Dim.unnamed(val.shape))
        else:
            params = ArgMaxNode(
                node.name, axis=dimension)

        if opts.get('load_quantization'):
            G.quantization[params.name] = cls.load_tf_quantization(
                node.input, node.output)

        new_shape = [d for i, d in enumerate(x_shape) if i != dimension]
        pnew_shape = ProvisionalDim(new_shape)
        G.add_edge(
            NNEdge(from_node=x[0], to_node=params, from_idx=x[1], to_idx=0))
        all_nodes[node.output[0]] = (params, 0, pnew_shape)
        return params

    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)
