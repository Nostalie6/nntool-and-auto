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
from nntool.graph.types import ConstantInputNode
from nntool.graph.types.base import NNEdge
from nntool.graph.types.tensor_shape import RepeatNode
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.onnx.common import logger

from ..backend_handler import BackendHandler
from ..handler import onnx_op


def prod(iterable):
    return reduce(operator.mul, iterable, 1)

@onnx_op("Tile")
class Tile(ConstantMixin, BackendHandler):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] for inp in node.input]

        x = inputs[0]
        y = inputs[1]
        if not cls.is_constant(y):
            raise NotImplementedError(f"Tile {valid_name} input 2 must be constant")

        if cls.is_constant(x):
            inp_vals = [cls.get_constant(inp) for inp in inputs]
            out_val = np.tile(inp_vals[0], inp_vals[1])
            logger.info("reducing %s to a constant", valid_name)
            params = ConstantInputNode(
                valid_name,
                value=out_val
            )
            pshape = ProvisionalDim(out_val.shape)
        else:
            repeats = cls.get_constant(y).flatten()
            n_repeats = np.max(repeats)
            if np.prod(repeats) != n_repeats:
                raise NotImplementedError(
                    f"Only one axis repeat supported: layer {valid_name} has {repeats} repeat pattern")
            x_shape = x[2].shape
            if len(repeats) != len(x_shape):
                raise ValueError(f'Repeat pattern has incorrect length {x_shape} {repeats} {valid_name}')
            new_shape = tuple([s * r if s is not None else None for s, r in zip(x_shape, repeats)])
            repeats = tuple([rep for rep, dim in zip(repeats, x_shape) if dim is not None])

            repeat_axis = np.argmax(repeats)
            pshape = ProvisionalDim(new_shape)
            params = RepeatNode(
                node.name, n_repeats=n_repeats, repeat_axis=repeat_axis)
            G.add_edge(NNEdge(from_node=x[0], from_idx=x[1], to_node=params))

        all_nodes[node.output[0]] = (params, 0, pshape, inputs[0][3])
        return params

    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_6(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_13(cls, node, **kwargs):
        return cls._common(node, **kwargs)
