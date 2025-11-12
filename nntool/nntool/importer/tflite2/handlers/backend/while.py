# Copyright (C) 2022  GreenWaves Technologies, SAS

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

import importlib

import numpy as np

from nntool.graph.dim import Dim
from nntool.graph.types.base import NNEdge
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.graph.types.input_output import InputNode
from nntool.graph.types.tensor_shape import RepeatNode
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.tflite2.common import LOG, TFLiteImportException
from nntool.importer.tflite2.common.tflite_graph import TFLiteGraph
from nntool.importer.tflite2.common.tflite_node import TFLiteNode
from nntool.importer.tflite2.tflite_schema_head.WhileOptions import \
    WhileOptions

from ..backend_handler import BackendHandler
from ..handler import tflite_op, ps_description, partial_support


def get_subgraph_outputs(nngraph, graph_idx):
    tf_subgraph = nngraph.model.Subgraphs(graph_idx)
    output_names = [tf_subgraph.Tensors(idx).Name()
                    for idx in tf_subgraph.OutputsAsNumpy()]
    return [nngraph[f'{str(name, "utf-8")}_output'] for name in output_names]


def get_subgraph_output_constants(nngraph, graph_idx):
    output_nodes = get_subgraph_outputs(nngraph, graph_idx)
    output_edges = [nngraph.in_edges(node) for node in output_nodes]
    return [edges[0].from_node if edges and isinstance(edges[0].from_node, ConstantInputNode) else None for edges in output_edges]


def substitute_inputs(nngraph, inputs):
    sub_inputs = []
    for idx, inp in enumerate(inputs):
        x = inp[0]
        if isinstance(x, ConstantInputNode):
            sub_inputs.append(inp)
        else:
            sub_inputs.append(
                (nngraph.add_input(inp[2].known_shape, name=f"arg{idx}"), 0, inp[2]))
    return sub_inputs


@tflite_op("WHILE")
@partial_support(True)
@ps_description("Only while loops that can be reduced to a constant or unrolled are supported")
class While(BackendHandler, ConstantMixin):

    @classmethod
    def version_1(cls, node: TFLiteNode, **kwargs):
        node_opts = node.get_options(WhileOptions)
        G = kwargs['G']
        opts = kwargs['opts']
        all_nodes = kwargs['all_nodes']
        inputs = [all_nodes[t] for t in node.input]

        NNGraph = importlib.import_module('nntool.graph.nngraph').NNGraph

        # Load while subgraphs
        body_graph_idx = node_opts.BodySubgraphIndex()
        cond_graph_idx = node_opts.CondSubgraphIndex()
        body_nngraph = NNGraph(model=G.model, name=f"{node.name}_BODY")
        cond_nngraph = NNGraph(model=G.model, name=f"{node.name}_COND")

        variables = {}
        all_sub_nodes = {}
        sub_inputs = substitute_inputs(body_nngraph, inputs)

        kwargs['importer'].import_tflite_subgraph(
            body_nngraph, G.model, body_graph_idx, variables,
            opts, all_nodes=all_sub_nodes, subgraph_inputs=sub_inputs)

        body_output_in_nodes = get_subgraph_output_constants(
            body_nngraph, body_graph_idx)
        sub_cond_inputs = [(node,) + inp[1:] if node else inp
                           for inp, node in zip(sub_inputs, body_output_in_nodes)]
        kwargs['importer'].import_tflite_subgraph(
            cond_nngraph, G.model, cond_graph_idx, variables,
            opts, all_nodes=all_sub_nodes, subgraph_inputs=sub_cond_inputs)

        cond_output_in_nodes = get_subgraph_output_constants(
            cond_nngraph, cond_graph_idx)
        cond_result = np.all(cond_output_in_nodes[0].dqvalue) if cond_output_in_nodes and isinstance(
            cond_output_in_nodes[0], ConstantInputNode) else None

        if cond_result is None:
            raise TFLiteImportException(
                f"Unable to determine condition in WHILE {node.name} - graph not supported")

        if cond_result:
            raise TFLiteImportException(
                f"Unable to determine number of iterations in WHILE {node.name} - graph not supported")

        kwargs['importer'].import_tflite_subgraph(
            G, G.model, body_graph_idx, variables, opts,
            all_nodes=all_nodes, subgraph_inputs=inputs)

        graph_outputs = kwargs['outputs']
        for node_output, sub_output_node, inp in zip(
                node.output,
                get_subgraph_outputs(G, body_graph_idx),
                inputs):
            in_edges = G.in_edges(sub_output_node)
            G.remove(sub_output_node)
            if not in_edges:
                continue
            graph_output = graph_outputs.get(node_output)
            if graph_output:
                G.add_edge(NNEdge(from_node=in_edges[0].from_node, from_idx=in_edges[0].from_idx,
                                  to_node=graph_output[0], to_idx=graph_output[1]))

            all_nodes[node_output] = (
                in_edges[0].from_node, in_edges[0].from_idx, inp[2])

        return None
