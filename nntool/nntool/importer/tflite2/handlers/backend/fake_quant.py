# Copyright (C) 2021  GreenWaves Technologies, SAS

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

from nntool.graph.types import ConstantInputNode, QuantizeMarkerNode, NNEdge
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.tflite2.common.tflite_node import TFLiteNode
from nntool.importer.tflite2.tflite_schema_head.FakeQuantOptions import FakeQuantOptions
from nntool.quantization.float.float_quantization_handler import FLOAT_DTYPES
from nntool.quantization.qtype import QType
from nntool.quantization.new_qrec import QRec
from ..backend_handler import BackendHandler
from ..handler import tflite_op
from bfloat16 import bfloat16

@tflite_op("FAKE_QUANT")
class FakeQuantize(BackendHandler):

    @classmethod
    def _common(cls, node: TFLiteNode, **kwargs):
        node_opts = node.get_options(FakeQuantOptions)
        all_nodes = kwargs['all_nodes']
        opts = kwargs['opts']
        G = kwargs['G']

        inputs = [all_nodes[t] for t in node.input]
        x = inputs[0]

        if cls._is_constant(inputs[0]):
            val = cls._get_constant(inputs[0])

            params = ConstantInputNode(node.name, value=val)
            all_nodes[node.output[0]] = (params, 0, ProvisionalDim(val.shape))
            return params
        if opts.get('load_quantization'):
            if node_opts.NumBits() > 8:
                if node_opts.NumBits() > 16:
                    dtype = np.int32
                else:
                    dtype = np.int16
            else:
                dtype = np.int8
            graph_options = opts.get('graph_quantization_options')
            if graph_options:
                if graph_options['scheme'] == "FLOAT":
                    dtype = FLOAT_DTYPES.get(graph_options.get('float_type', 'float32'))
            node_options = opts.get('node_quantization_options')
            if node_options and node_options.get(node.name):
                node_options = node_options[node.name]
                if node_options['scheme'] == "FLOAT":
                    dtype = FLOAT_DTYPES.get(node_options.get('float_type', 'float32'))
            if dtype in [np.float32, np.float16, bfloat16]:
                qtype = QType(dtype=dtype, min_val=node_opts.Min(), max_val=node_opts.Max())
                ktype = "float"
            else:
                qtype = QType.from_min_max_sq(
                    node_opts.Min(),
                    node_opts.Max(),
                    dtype=dtype,
                    narrow_range=node_opts.NarrowRange())
                ktype = "scaled"
            qrec = QRec(in_qs=[qtype], out_qs=[qtype], ktype=ktype)
            G.quantization[node.name] = qrec
            params = QuantizeMarkerNode(node.name, qtype=qtype)
            G.add_edge(NNEdge(from_node=x[0], from_idx=x[1], to_node=params))
            all_nodes[node.output[0]] = (params, 0, ProvisionalDim(x[2].shape))
            return params
        all_nodes[node.output[0]] = x
        return x[0]

    @classmethod
    def version_1(cls, node: TFLiteNode, **kwargs):
        return cls._common(node, **kwargs)
