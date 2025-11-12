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
from typing import TYPE_CHECKING, Callable, Literal, cast
import numpy as np
import xxhash
from nntool.generation.input_tensor_descriptor import RNNCopyStateDescriptor
from nntool.graph.manipulations.dimensions import add_dimensions
from nntool.graph.nngraph_state import NNGraphState
from nntool.graph.types import RNNNodeBase, ConstantInputNode, OutputNode, ReshapeNode, LSTMNode, NNEdge, NNNodeBase
from nntool.graph.types.misc import CopyNode
from nntool.quantization.new_qrec import QRec
from nntool.quantization.quantization_set import QuantizationSet

if TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph

def search_output_node(G, edge):
    if isinstance(edge.to_node, OutputNode):
        return edge.to_node
    if isinstance(edge.to_node, ReshapeNode):
        for edge in G.out_edge(edge.to_node):
            res = search_output_node(G, edge)
            if res:
                return res
    return None

def get_output_node(G, edges):
    if not edges:
        return None
    for edge in edges:
        res = search_output_node(G, edge)
        if res:
            return res
    return None

def check_rnn_states(G: "NNGraph", qrecs: QuantizationSet, rnn_reset: Literal['first', 'always']):
    extra_inputs = []
    rnn_out_map = {}
    modified = False
    for node in G.nodes(node_classes=RNNNodeBase):
        node = cast(RNNNodeBase, node)
        qrec = qrecs[node.name]
        state_indexes = [node.INPUT_NAMES.index(state_name) for state_name in node.STATE_PARAMETERS]
        state_edges = [edge for idx, edge in enumerate(G.indexed_in_edges(node)) if idx in state_indexes]
        if not all(isinstance(edge.from_node, ConstantInputNode) for edge in state_edges):
            continue
        # Don't modify the original node
        node = G.dup_node(node)
        modified = True
        out_edges = G.indexed_out_edges(node)
        # recalculate the in state edges since dup_node will change them to point to the new dupped node
        state_edges = [edge for idx, edge in enumerate(G.indexed_in_edges(node)) if idx in state_indexes]
        # make sure all states are output
        if len(out_edges) < len(state_edges) + 1:
            if isinstance(node, LSTMNode):
                # this situation adds an output in the middle (i.e. c_state goes from idx 1 to 2)
                if node.output_c_state and not node.output_h_state:
                    node.output_h_state = True
                    rnn_out_map[node.name] = [(0, 0), (1, None), (2, 1)]
                    for edge in out_edges[1]:
                        G.remove_edge(edge)
                        G.add_edge(NNEdge.from_pairs((node, 2), edge.to_pair))
                    qrec.out_qs = qrec.out_qs[:1] + [qrec.in_qs[node.INPUT_NAMES.index('i_state')]] + qrec.out_qs[1:]
                    out_edges = out_edges[:1] + [[]] + out_edges[1:]
                elif node.output_h_state and not node.output_c_state:
                    rnn_out_map[node.name] = [(0, 0), (1, 1), (2, None)]
                    out_edges = out_edges + [[]]
                    node.output_c_state = True
                    qrec.out_qs = qrec.out_qs + [qrec.in_qs[node.INPUT_NAMES.index('c_state')]]
                elif not node.output_h_state and not node.output_c_state:
                    rnn_out_map[node.name] = [(0, 0), (1, None), (2, None)]
                    node.output_h_state = True
                    node.output_c_state = True
                    qrec.out_qs = qrec.out_qs + [
                        qrec.in_qs[node.INPUT_NAMES.index('i_state')],
                        qrec.in_qs[node.INPUT_NAMES.index('c_state')]]
                    out_edges = out_edges + [[],[]]
            elif not node.output_h_state:
                rnn_out_map[node.name] = [(0, 0), (1, None)]
                out_edges = out_edges + [[]]
                node.output_h_state = True
                qrec.out_qs = qrec.out_qs + [qrec.in_qs[node.INPUT_NAMES.index(node.STATE_PARAMETERS[0])]]
        outp_nodes = []
        for idx, (state_idx, bundle) in enumerate(zip(state_indexes, out_edges[1:])):
            outp = get_output_node(G, bundle)
            if not outp:
                outp = G.add_output(hidden=True)
                copy_node = CopyNode(G.unique_name(f'{outp.name}_copy'), hidden=True)
                qtype = qrec.in_qs[state_idx]
                qrecs[outp.name] = QRec(in_qs=[qtype], out_qs=[qtype], ktype=qrec.ktype)
                qrecs[copy_node.name] = QRec(in_qs=[qtype], out_qs=[qtype], ktype=qrec.ktype)
                G.add_edge(NNEdge.from_pairs((node, idx+1), (copy_node, 0)))
                G.add_edge(NNEdge.from_pairs((copy_node, 0), (outp, 0)))
            outp_nodes.append(outp)

        quantized_states = [edge.from_node.value_as(qrec.in_qs[idx]) for idx, edge in zip(state_indexes, state_edges)]
        for edge, outp, state_value in zip(state_edges, outp_nodes, quantized_states):
            G.remove(edge.from_node)
            inp = G.add_input(node.in_dims[edge.to_idx].shape, hidden=True)
            qtype = qrec.in_qs[edge.to_idx]
            qrecs[inp.name] = QRec(in_qs=[qtype], out_qs=[qtype], ktype=qrec.ktype)
            G.add_edge(NNEdge.from_pairs((inp, 0), edge.to_pair))
            extra_inputs.append(
                RNNCopyStateDescriptor(
                    initial_state=state_value,
                    output_state_node_name=outp.name,
                    always_reset=rnn_reset=="always"))
    if modified:
        G.add_dimensions()

    return extra_inputs, rnn_out_map

def remove_nodes(G: "NNGraph", exclude_fn: Callable[[NNNodeBase], bool]):
    for node in G.nodes():
        if node.name not in G:
            continue
        if exclude_fn(node):
            G.remove_and_reconnect(node)
    add_dimensions(G, update_graph=False)


def dup_graph(G: "NNGraph"):
    # duplicate the graph deep copying all nodes
    # Keep the same constant values to avoid duplicating them to save size
    attr = getattr(G, '_attr').copy()
    new_graph = G.__class__(old_dsp_lib=attr.get("old_dsp_lib"))
    # duplicate state since steps will be updated
    attr['graph_state'] = NNGraphState()
    setattr(new_graph, '_attr', attr)
    new_graph.quantization = G.quantization
    for node in G.nodes():
        if isinstance(node, ConstantInputNode):
            value = node.value
            node.value = None
            new_node = deepcopy(node)
            node.value = new_node.value = value
        else:
            new_node = deepcopy(node)
        new_graph.add_node(new_node)
    for edge in G.edges():
        new_graph.add_edge(edge.clone(
            from_node=new_graph[edge.from_node.name],
            to_node=new_graph[edge.to_node.name],
        ))
    new_graph.add_dimensions()
    return new_graph

# def rewire_duplicate_constants(G: "NNGraph", qrecs: QuantizationSet):
#     const_nodes = {}
#     xxh64 = xxhash.xxh64()
#     for const_node in G.nodes(node_classes=ConstantInputNode):
#         xxh64.update(np.ascontiguousarray(const_node.value_as(qrecs[const_node.name].out_qs[0])))
#         const_nodes.setdefault(xxh64.intdigest(), []).append(const_node)
#         xxh64.reset()
#     for nodes in const_nodes.values():
#         if len(nodes) < 2:
#             continue
#         for node in nodes[1:]:
#             for edge in G.out_edges(node):
#                 G.remove_edge(edge)
#                 G.add_edge(edge.clone(from_node=nodes[0]))
#                 G.remove(node)
