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

import numpy as np

from nntool.graph.types.node_ref import NNNodeRef
from nntool.graph.types import (ConstantInputNode, GlobalAveragePoolNode,
                                GlobalSumPoolNode, MatrixAddNode,
                                MatrixDivNode, MatrixMulNode, MatrixSubNode,
                                ReshapeNode, SqrtOpNode)
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.handler_options import HandlerOptions

from ..backend_handler import BackendHandler
from ..handler import onnx_op


@onnx_op("InstanceNormalization")
class InstanceNormalization(ConstantMixin, BackendHandler, HandlerOptions):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] for inp in node.input]

        epsilon = node.attrs.get("epsilon", 1e-05)

        x = inputs[0]
        x_shape = x[2].shape
        x_rank = len(x_shape)

        in_scale = cls.get_constant(inputs[1])
        in_bias = cls.get_constant(inputs[2])

        batches = x_shape[0]
        channels = x_shape[1]
        spatial = tuple(x_shape[2:])
        spatial_axes = tuple(range(1, len(spatial) + 1))
        x_in = NNNodeRef(G, x[0], x[1])
        if batches is not None:
            x_in = ReshapeNode(G.unique_name(f'{valid_name}_reshape_in'), shape=(batches*channels,) + spatial)(x_in)

        x_av = GlobalAveragePoolNode(G.unique_name(f'{valid_name}_av'), keep_dims=True, axis=spatial_axes)(x_in)
        x_norm = MatrixSubNode(G.unique_name(f'{valid_name}_sub'))(x_in, x_av)
        x_var = MatrixMulNode(G.unique_name(f'{valid_name}_sqr'))(x_norm, x_norm)
        x_var = GlobalSumPoolNode(G.unique_name(f'{valid_name}_sum'), keep_dims=True, axis=spatial_axes)(x_var)
        spatial_size = ConstantInputNode(G.unique_name(f'{valid_name}_sizeval'), value=np.atleast_1d(np.prod(spatial)))
        x_var = MatrixDivNode(G.unique_name(f'{valid_name}_div'))(x_var, spatial_size)
        epsilon_val = ConstantInputNode(G.unique_name(f'{valid_name}_epsval'), value=np.atleast_1d(epsilon))
        x_std = SqrtOpNode(G.unique_name(f'{valid_name}_sqrt'))(MatrixAddNode(G.unique_name(f'{valid_name}_addep'))(x_var, epsilon_val))
        scale_val = ConstantInputNode(G.unique_name(f'{valid_name}_scaleval'), value=np.atleast_1d(in_scale))
        x_out = MatrixMulNode(G.unique_name(f'{valid_name}_scale'))(x_norm, scale_val)
        x_out = MatrixDivNode(G.unique_name(f'{valid_name}_norm'))(x_out, x_std)
        bias_val = ConstantInputNode(G.unique_name(f'{valid_name}_biasval'), value=np.atleast_1d(in_bias))
        x_out = MatrixAddNode(G.unique_name(f'{valid_name}_bias'))(x_out, bias_val)

        if batches is not None:
            x_out = ReshapeNode(G.unique_name(f'{valid_name}_reshape_out'), shape=(batches, channels) + spatial)(x_out)

        all_nodes[node.output[0]] = (x_out.node, 0, deepcopy(x[2]), None)
        return x_out.node

    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_6(cls, node, **kwargs):
        return cls._common(node, **kwargs)
