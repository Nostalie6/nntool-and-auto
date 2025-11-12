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

from functools import reduce

import numpy as np

from nntool.graph.dim import Dim
from nntool.graph.types import (ConstantInputNode, GlobalPoolingNodeBase,
                                NNEdge, NoOPNode, ReshapeNode)
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.onnx.common import logger


def axis_reduction(shape, axes):
    def reduction(state, idx_dim):
        idx, dim = idx_dim
        if dim is None:
            return state[0], state[1]
        if idx in axes:
            return state[0] + 1, state[1] + [state[0]]
        return state[0] + 1, state[1]
    return tuple(reduce(reduction, enumerate(shape), (0, []))[1])


class ReducerMixin(ConstantMixin):
    @classmethod
    def _common(cls, node, copy_qtype=False, constant_operation=None, node_input_pair=None, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        reduce_type = kwargs['reduce_type']
        inputs = [all_nodes[inp] for inp in node.input]

        x = inputs[0]
        x_shape = x[2].shape
        x_rank = len(x_shape)

        if node_input_pair is None:
            node_input_pair = x[0:2]

        if (reduce_type == "sum" and cls.SINCE_VERSION <= 11) or \
            (reduce_type != "sum" and cls.SINCE_VERSION <= 13):
            axes = node.attrs.get('axes', None)
        elif len(inputs) == 2 and inputs[1]:
            axes = tuple(cls.get_constant(inputs[1]))
        else:
            axes = None

        # squaresum is not fused for now
        if reduce_type == "squaresum":
            reduce_type = "sum"

        if axes is None:
            noop_with_empty_axes = node.attrs.get('noop_with_empty_axes', 0)
            if noop_with_empty_axes:
                all_nodes[node.output[0]] = x
                return x[0]

            axes = tuple(range(len(x_shape)))
        else:
            # convert all negative axis to their true value
            axes = set([elem if elem >= 0 else x_rank + elem
                        for elem in axes])
            assert all(axis >= 0 and axis <
                    x_rank for axis in axes), "axis out of bounds"
        keep_dims = node.attrs.get('keepdims', 1)

        stripped_axes = axis_reduction(x_shape, axes)
        if not stripped_axes:
            params = NoOPNode(valid_name)
            pout_shape = ProvisionalDim(x_shape)
            G.add_edge(
                NNEdge(from_node=x[0], to_node=params, from_idx=x[1], to_idx=0))
        else:
            if keep_dims:
                pout_shape = ProvisionalDim([dim if idx not in axes else (None if dim is None else 1) for idx,
                                             dim in enumerate(x_shape)])
            else:
                pout_shape = ProvisionalDim([dim for idx, dim in enumerate(
                    x_shape) if idx not in axes])

            if cls.is_constant(x) and constant_operation:
                val = constant_operation(cls.get_constant(
                    x), axis=stripped_axes, keepdims=keep_dims)
                if val.size < 10:
                    logger.info("reducing %s to a constant %s",
                                valid_name, val)
                else:
                    logger.info("reducing %s to a constant", valid_name)
                params = ConstantInputNode(
                    valid_name, value=val, dims=Dim.unnamed(val.shape))
            # no point reducing something with size 1
            elif np.all(np.prod(x[2].known_shape) == 1):
                logger.info(
                    f'removing reduction {valid_name} with input size of 1')
                params = ReshapeNode(
                    valid_name, old_shape=x[2].known_shape, shape=pout_shape.known_shape)
                G.add_edge(
                    NNEdge(from_node=node_input_pair[0], to_node=params, from_idx=node_input_pair[1]))
            else:
                if not reduce_type:
                    raise NotImplementedError(
                        f'Unable to import {node.name}. Reduction type only supported for constant folding.')
                params = GlobalPoolingNodeBase(
                    valid_name, pool_type=reduce_type, axis=stripped_axes,
                    keep_dims=keep_dims)
                G.add_edge(
                    NNEdge(from_node=node_input_pair[0], to_node=params, from_idx=node_input_pair[1]))

        all_nodes[node.output[0]] = (
            params, 0, pout_shape, x[3] if copy_qtype else None)
        return params
