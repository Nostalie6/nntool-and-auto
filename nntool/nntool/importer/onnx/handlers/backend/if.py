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

from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.onnx.common import logger

from ..backend_handler import BackendHandler
from ..handler import onnx_op, partial_support, ps_description
from nntool.importer.common.scoped_mutable_mapping import ScopedMutableMapping

@onnx_op("If")
@partial_support(True)
@ps_description("If is only supported if its condition is a constant.")
class If(BackendHandler, ConstantMixin):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']

        inputs = [all_nodes[inp] for inp in node.input]
        x = inputs[0]

        if not cls.is_constant(x):
            raise NotImplementedError(
                "nntool does not support import of graphs with evaluated if statements")

        val = cls.get_constant(x)
        branch = 'then_branch' if np.all(val) else 'else_branch'
        body = node.attrs[branch]
        importer = kwargs['importer']

        # Wrap the nodes to add scope to node names
        scoped_nodes = ScopedMutableMapping(all_nodes, valid_name)
        importer.import_subgraph(
            G, body, kwargs.get('opts', {}), all_nodes=scoped_nodes, add_outputs=False)

        logger.info(f"reducing if to {valid_name} to {branch} graph")
        onnx_graph_outputs = kwargs['onnx_graph_outputs']
        for idx, outp in enumerate(body.output):
            all_nodes[node.output[idx]] = scoped_nodes[outp.name]
            # need to wire to output manually
            if node.output[idx] in onnx_graph_outputs:
                producer = scoped_nodes[outp.name]
                output = onnx_graph_outputs[node.output[idx]]
                G.add_edge(NNEdge(from_node=producer[0],
                                  to_node=output[0],
                                  from_idx=producer[1],
                                  to_idx=output[1]))

        return None

    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_11(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_13(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_16(cls, node, **kwargs):
        return cls._common(node, **kwargs)
