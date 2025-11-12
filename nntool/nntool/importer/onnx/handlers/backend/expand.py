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

from itertools import zip_longest

import numpy as np
from nntool.graph.types import ConstantInputNode, ExpandNode, NoOPNode
from nntool.graph.types.base import NNEdge
from nntool.graph.types.tensor_shape import ReshapeNode
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.onnx.common import logger

from ..backend_handler import BackendHandler
from ..handler import constant_only, onnx_op
from .broadcast_mixin import BroadcastMixin

def pick(d1, d2):
    if d1 is None:
        return d2
    if d2 is None:
        return d1
    if d1 > d2 and d2 == 1:
        return d1
    if d2 > d1 and d1 == 1:
        return d2
    if d1 != d2:
        raise ValueError('Broadcast error')
    return d1

@onnx_op("Expand")
@constant_only(True)
class Expand(BroadcastMixin, ConstantMixin, BackendHandler):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        valid_name = kwargs['valid_name']
        G = kwargs['G']
        inputs = [all_nodes[inp] for inp in node.input]
        x = inputs[0]
        y = inputs[1]
        shape = cls.get_constant(y)

        if cls.is_constant(x):
            logger.info("reducing %s to a constant", valid_name)
            val = cls.get_constant(x) * np.ones(shape)
            pout_shape = ProvisionalDim(val.shape)
            params = ConstantInputNode(valid_name, value=val)
        else:
            try:
                out_shape = tuple(reversed([
                        pick(dim1, dim2)
                        for dim1, dim2 in zip_longest(reversed(x[2].shape), reversed(shape))
                    ]
                ))
            except ValueError as ex:
                raise ValueError(f'expand {valid_name} has invalid broadcast') from ex
            pout_shape = ProvisionalDim(out_shape)
            if x[2].known_shape == pout_shape.known_shape:
                params = NoOPNode(valid_name, desc="Expand that does nothing")
            elif np.all(np.prod(x[2].known_shape) == np.prod(pout_shape.known_shape)):
                params = ReshapeNode(valid_name, old_shape=x[2].known_shape, shape=pout_shape.known_shape)
            else:
                params = ExpandNode(valid_name, shape=shape)
            G.add_edge(NNEdge(x[0], params, from_idx=x[1]))

        all_nodes[node.output[0]] = (params, 0, pout_shape, x[3])
        return params

    @classmethod
    def version_8(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_13(cls, node, **kwargs):
        return cls._common(node, **kwargs)
