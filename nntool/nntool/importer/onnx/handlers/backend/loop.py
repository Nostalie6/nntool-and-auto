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

import importlib
import numpy as np
from nntool.execution.graph_executer import GraphExecuter
from nntool.graph.dim import Dim
from nntool.graph.types import ConstantInputNode, InputNode
from nntool.graph.types.base import NNEdge
from nntool.graph.types.input_output import OutputNode
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.common.scoped_mutable_mapping import ScopedMutableMapping
from nntool.importer.onnx.common import logger

from ..backend_handler import BackendHandler
from ..handler import onnx_op, partial_support, ps_description


@onnx_op("Loop")
@partial_support(True)
@ps_description("Loops are only supported when their output can be reduced to a "
                "constant or they can be unrolled to a single iteration.")
class Loop(BackendHandler, ConstantMixin):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']

        inputs = [all_nodes.get(inp, None)
                  if inp else None for inp in node.input]

        importer = kwargs['importer']
        NNGraph = importlib.import_module('nntool.graph.nngraph').NNGraph
        subgraph = NNGraph()
        onnx_subgraph = node.attrs['body']
        # new scope for things declared inside the loop and don't update the outer
        # scope with them
        scoped_nodes = ScopedMutableMapping(all_nodes, valid_name, hide=True)
        loop_input_names = [inp.name for inp in onnx_subgraph.input]
        loop_output_names = [outp.name for outp in onnx_subgraph.output]
        # Add all inputs that are constants
        constant_inputs = []
        for outer_x, inner_name in zip(inputs, loop_input_names):
            if outer_x and cls.is_constant(outer_x):
                constant_inputs.append(outer_x[0].value)
                scoped_nodes[inner_name] = outer_x
            constant_inputs.append(None)

        # if the loop condition is False or the counter is zero then the loop does not execute

        if ((inputs[0] and constant_inputs[0] is not None and np.all(constant_inputs[0] == 0)) or
                (inputs[1] and constant_inputs[1] is not None and not np.all(constant_inputs[1]))):
            raise ValueError(
                f'{node.name} LOOP never executes. Unsure how to compute output.')

        # find the carried variables with the same in and out name
        # outputs of these will have _out added to name
        in_outs = set(loop_input_names) & set(loop_output_names)
        importer.import_subgraph(
            subgraph,
            onnx_subgraph,
            {},
            all_nodes=scoped_nodes,
            in_outs=in_outs)
        if (all(cls.is_constant(inp) for inp in inputs if inp) and
            all(isinstance(inp, (InputNode, ConstantInputNode))
                for inp in subgraph.inputs())):
            return cls.extract_constant(node, all_nodes, G, valid_name, inputs, subgraph)
        collect_outputs = [
            subgraph.indexed_in_edges(
                subgraph[f'{node.name}_out' if node.name in in_outs else node.name])
            for node in onnx_subgraph.output]
        collect_outputs = [edges[0] if edges and edges[0] else None
                           for edges in collect_outputs]
        constant_outputs = [edge.from_node.value
                            if edge and isinstance(edge.from_node, ConstantInputNode) else None
                            for edge in collect_outputs]
        # If the subgraph only executes once we can unroll it into the main graph
        if ((inputs[0] and constant_inputs[0] is not None and not np.all(constant_inputs[0] == 1)) or
                (constant_outputs[0] is not None and not np.all(constant_outputs[0]))):
            return cls.import_unrolled(
                importer, node, all_nodes, G, valid_name, inputs,
                loop_input_names, in_outs, onnx_subgraph, kwargs['onnx_graph_outputs'])
        raise NotImplementedError(
            "nntool does not support import of graphs with evaluated loops")

    @classmethod
    def import_unrolled(cls, importer, node, all_nodes, G, valid_name, inputs,
                        loop_input_names, in_outs, onnx_subgraph, onnx_graph_outputs):
        scoped_nodes = ScopedMutableMapping(all_nodes, valid_name, hide=True)
        for outer_x, inner_name in zip(inputs, loop_input_names):
            scoped_nodes[inner_name] = outer_x
        importer.import_subgraph(
            G,
            onnx_subgraph,
            {},
            all_nodes=scoped_nodes,
            in_outs=in_outs)
        # get the output edges of the subgraph in the main graph
        collect_outputs = [
            G.indexed_in_edges(
                G[f'{node.name}_out' if node.name in in_outs else node.name])
            for node in onnx_subgraph.output]
        collect_outputs = [edges[0] if edges and edges[0] else None
                           for edges in collect_outputs]
        # remove the output nodes added by the subgraph and register the loop node outputs
        # If a loop node output is a graph output connect it
        # TODO - How are scan outputs handled in this context - may need to be added as extra outputs
        for loop_out_name, edge, sub_out_tensor in zip(node.output, collect_outputs[1:], onnx_subgraph.output[1:]):
            if not isinstance(edge.to_node, OutputNode):
                raise ValueError(
                    f'{node.name} has body graph output that is not an output node')
            G.remove(edge.to_node)
            out_rec = scoped_nodes[sub_out_tensor.name]
            all_nodes[loop_out_name] = (
                edge.from_node, edge.from_idx) + out_rec[2:]
            graph_output = onnx_graph_outputs.get(loop_out_name)
            if graph_output:
                G.add_edge(NNEdge(from_node=edge.from_node,
                                  to_node=graph_output[0],
                                  from_idx=edge.from_idx,
                                  to_idx=graph_output[1]))
        # remove the condition output of the unrolled subgraph since it is not connected to
        # the loop output. It must be connected to a constant (or it doesn't exist).
        if onnx_subgraph.output[0].name in G:
            G.remove(onnx_subgraph.output[0].name)
        return None

    @classmethod
    def extract_constant(cls, node, all_nodes, G, valid_name, inputs, subgraph):
        subgraph.add_dimensions()
        for idx, inp in enumerate(subgraph.inputs()):
            inp.index = idx

        logger.info(f"reducing loop {valid_name} to a constant")

        # MC - From the spec these could be empty strings but I have no example
        # and the spec is very unclear
        count = inputs[0][0].value
        keep_going = inputs[1][0].value

        loop_carried = [inp[0].value for inp in inputs[2:]]
        num_carried = len(loop_carried)

        # outputs are carried outs and then scan outs
        outputs = ([np.array([])] * num_carried) + ([None] * num_carried)
        while keep_going and count > 0:
            executer = GraphExecuter(subgraph)
            output_tensors = executer.execute(
                [count, keep_going] + loop_carried, silent=True)
            outp_vals = [output_tensors[node.step_idx][0]
                         for node in subgraph.outputs() if not isinstance(node, InputNode)]
            keep_going = outp_vals[0]
            for idx, val in enumerate(outp_vals[1:]):
                if idx < len(loop_carried):
                    loop_carried[idx] = outputs[idx] = val
                elif outputs[idx] is None:  # scan outs must be tensors
                    outputs[idx] = np.atleast_1d(val)
                else:
                    outputs[idx] = np.concatenate(
                        (outputs[idx], np.atleast_1d(val)))
            count -= 1
        for idx, outp in enumerate(node.output):
            params = ConstantInputNode(G.unique_name(
                f'{valid_name}_out{idx}'), value=outputs[idx], dims=Dim.unnamed(outputs[idx].shape))
            all_nodes[outp] = (params, 0, ProvisionalDim(
                outputs[idx].shape), None)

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
