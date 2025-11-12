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

from nntool.graph.types.base import NNEdge

from ..backend_handler import BackendHandler
from ..handler import onnx_op
from .reducer_mixin import ReducerMixin
from nntool.graph.types import MatrixMulNode

def square_sum(x, axis=None, keepdims=None):
    np.sum(np.power(x, 2), axis=axis, keepdims=keepdims)

@onnx_op("ReduceSumSquare")
class ReduceSumSquare(ReducerMixin, BackendHandler):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] for inp in node.input]
        x = inputs[0]

        if cls.is_constant(x):
            return super()._common(node, reduce_type="squaresum", constant_operation=square_sum, copy_qtype=False, **kwargs)

        params = MatrixMulNode(G.unique_name(f'{valid_name}_square'))
        G.add_edge(NNEdge(from_node=x[0], from_idx=x[1], to_node=params))
        G.add_edge(NNEdge(from_node=x[0], from_idx=x[1], to_node=params, to_idx=1))

        return super()._common(node, reduce_type="squaresum", constant_operation=np.sum, copy_qtype=False, node_input_pair=(params, 0), **kwargs)

    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_11(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_13(cls, node, **kwargs):
        return cls._common(node, **kwargs)
