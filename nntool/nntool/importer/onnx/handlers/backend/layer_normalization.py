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

import operator
from functools import reduce

import numpy as np

from nntool.graph.types import ConstantInputNode, NNEdge, ReshapeNode
from nntool.graph.types.misc import LayerNormNode
from nntool.graph.types.tensor_arithmetic import MatrixAddNode, MatrixMulNode
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.provisional_dim import ProvisionalDim

from ..backend_handler import BackendHandler
from ..handler import onnx_op


@onnx_op("LayerNormalization")
class LayerNormalization(ConstantMixin, BackendHandler):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] for inp in node.input]
        x = inputs[0]
        x_shape = x[2].shape
        scale = inputs[1]
        if len(inputs) > 2:
            bias = inputs[2]
            if bias:
                bias_shape = x[2].shape
        else:
            bias = None

        axis = node.attrs.get('axis', -1)

        if axis < 0:
            axis += len(x_shape)

        normed_axis = cls._trim_axis(axis, x_shape)
        axes = cls._trim_axes(tuple(range(axis, len(x_shape))), x_shape)

        params = LayerNormNode(valid_name, axes=axes)
        pshape = ProvisionalDim(x_shape)
        G.add_edge(NNEdge(from_node=x[0], to_node=params, from_idx=x[1], to_idx=0))
        scale_shape = [1] * normed_axis + pshape.known_shape[normed_axis:]
        skip = False
        if cls.is_constant(scale):
            scale_val = cls.get_constant(scale)
            if np.all(scale_val == 1):
                skip = True
            else:
                scale_in_node = ConstantInputNode(G.unique_name(f'{valid_name}_scale'), value=scale_val.reshape(scale_shape))
                scale_in_idx = 0
        elif scale_shape != scale[2].known_shape:
            scale_in_node = ReshapeNode(G.unique_name(f'{valid_name}_scale_reshape'), old_shape=scale[2].known_shape, shape=scale_shape)
            G.add_edge(NNEdge(from_node=scale[0], to_node=scale_in_node, from_idx=scale[1], to_idx=0))
            scale_in_idx = 0
        else:
            scale_in_node = scale[0]
            scale_in_idx = scale[1]
        if not skip:
            scale_node = out_node = MatrixMulNode(G.unique_name(f'{valid_name}_scale_mul'))
            G.add_edge(NNEdge(from_node=params, to_node=scale_node))
            G.add_edge(NNEdge(from_node=scale_in_node, to_node=scale_node, from_idx=scale_in_idx, to_idx=1))
        else:
            out_node = params

        if bias:
            skip = False
            if cls.is_constant(bias):
                bias_val = cls.get_constant(bias)
                if np.all(bias_val == 0):
                    skip = True
                else:
                    bias_in_node = ConstantInputNode(G.unique_name(f'{valid_name}_bias'), value=bias_val.reshape(scale_shape))
                    bias_in_idx = 0
            elif bias_shape != bias[2].known_shape:
                bias_in_node = ReshapeNode(G.unique_name(f'{valid_name}_bias_reshape'), old_shape=bias[2].known_shape, shape=scale_shape)
                G.add_edge(NNEdge(from_node=bias[0], to_node=bias_in_node, from_idx=bias[1], to_idx=0))
                bias_in_idx = 0
            else:
                bias_in_node = bias[0]
                bias_in_idx = bias[1]
            if not skip:
                bias_node = MatrixAddNode(G.unique_name(f'{valid_name}_bias_add'))
                G.add_edge(NNEdge(from_node=out_node, to_node=bias_node))
                G.add_edge(NNEdge(from_node=bias_in_node, to_node=bias_node, from_idx=bias_in_idx, to_idx=1))
                out_node = bias_node

        all_nodes[node.output[0]] = (out_node, 0, pshape, x[3])
        return out_node

    @classmethod
    def version_17(cls, node, **kwargs):
        return cls._common(node, **kwargs)
