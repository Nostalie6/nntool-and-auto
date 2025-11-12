# Copyright (C) 2023  GreenWaves Technologies, SAS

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
import logging

from nntool.graph.dim import Dim
from nntool.graph.nngraph_graph_matcher import NNGraphMatcher
from nntool.graph.types import (AttentionNormNode, GlobalAveragePoolNode,
                                MatrixAddNode, MatrixMulNode, NNEdge,
                                QuantizeNode, ReluNode, ReshapeNode,
                                TransposeNode)
from nntool.quantization.new_qrec import QRec
from nntool.utils.graph import GraphView
from nntool.utils.graph_matcher_base import NodePattern, RepeatNodePattern

from ..matcher import (Matcher, description, groups, match_name, run_before,
                       run_qtune_on_match)

LOG = logging.getLogger(__name__)

def debug(*args):
    print(*args)


@match_name('fuse_attn_norm')
@description('Fuse attention normalization into single kernel')
# @run_before('fuse_op_activation_scale8', 'fuse_op_activation_pow2',
#             'fuse_gap_convs', 'fuse_gap_linear', 'expression_matcher')
# @groups('scaled')
class FuseAttentionNorm(Matcher):

    def _match(self, G: GraphView, **kwargs):

        has_modified_graph = False
        pattern = NodePattern(MatrixAddNode, name="add_node", allow_reorder=True, inputs=[
            NodePattern(MatrixMulNode, name='matmul', allow_reorder=True, inputs=[
                RepeatNodePattern(
                    NodePattern(ReshapeNode, name="reshape_after"),
                        then_element=NodePattern(ReluNode, name="relu",
                                where=lambda G, op, tensor: op.nngraph_op.lower_bound==-1 and op.nngraph_op.upper_bound==1,
                                inputs=[
                        RepeatNodePattern(
                            NodePattern(ReshapeNode, name="reshape"),
                            then_element=NodePattern(GlobalAveragePoolNode, name="avpool", inputs=[
                                RepeatNodePattern(
                                    NodePattern(TransposeNode, name="tin2")|NodePattern(QuantizeNode, name="qin2")|NodePattern(ReshapeNode, name="rin2"),
                                    then_element=NodePattern("*", "input2"),
                                    then_exclusive=False
                                )
                            ])
                        )
                    ])
                ),
                RepeatNodePattern(
                    NodePattern(TransposeNode, name="tin1")|NodePattern(QuantizeNode, name="qin1"),
                    then_element=NodePattern("*", "input1"),
                    then_exclusive=False
                )
            ]),
            RepeatNodePattern(
                NodePattern(TransposeNode, name="tin0")|NodePattern(QuantizeNode, name="qin0"),
                then_element=NodePattern("*", "input0"),
                then_exclusive=False
            )
        ])

        for match in NNGraphMatcher(pattern, cache_outputs=False).match_graph(G):
            inp_edges = set.union(*(match.get_tensor(f"input{idx}") for idx in range(3)))
            inp_node_pair = set(edge.from_pair for edge in inp_edges)
            if len(inp_node_pair) != 1:
                continue
            inp_node_pair = inp_node_pair.pop()
            in_shape = inp_node_pair[0].out_dims[inp_node_pair[1]].shape
            out_node = match.get_op('add_node').nngraph_op
            out_shape = out_node.out_dims[0].shape
            if in_shape != out_shape:
                continue
            out_node_pairs = [edge.to_pair for edge in G.out_edges(out_node)]
            scan_node = av_pool_node = match.get_op('avpool').nngraph_op
            # find the axis at the input that has the mean calculated over it
            axis = av_pool_node.axis
            if len(axis) != 1:
                continue
            axis = axis[0]
            nok = False
            while scan_node != inp_node_pair[0]:
                if isinstance(scan_node, TransposeNode):
                    axis = scan_node.transpose[axis]
                if isinstance(scan_node, ReshapeNode):
                    if scan_node.shape.shape[axis] != scan_node.old_shape.shape[axis]:
                        nok = True
                        break
                in_edges = G.in_edges(scan_node)
                if len(in_edges) != 1:
                    nok = True
                    break
                scan_node = in_edges[0].from_node
            if nok:
                continue
            has_modified_graph = True
            if G.quantization:
                in_qrec = G.quantization.get(inp_node_pair[0].name)
                qrec = None
                if in_qrec:
                    in_q = in_qrec.out_qs[inp_node_pair[1]]
                    out_qrec = G.quantization.get(out_node.name)
                    if out_qrec:
                        out_q = out_qrec.out_qs[0]
                        qrec = QRec(
                            ktype=in_qrec.ktype,
                            in_qs=[in_q],
                            out_qs=[out_q],
                            internal=[])
                in_stats = G.quantization.stats and G.quantization.stats.get(inp_node_pair[0].name)
                stats = None
                if in_stats:
                    in_stat = in_stats['range_out'][inp_node_pair[1]]
                    out_stats = G.quantization.stats and G.quantization.stats.get(out_node.name)
                    if out_stats:
                        out_stat = in_stats['range_out'][0]
                        stats = {
                            'range_in': [in_stat],
                            'range_out': [out_stat],
                            'internal': []
                        }


            attn_node = AttentionNormNode(G.unique_name(f"{av_pool_node.name}_attn"), axes=(axis,))
            LOG.info("created attention norm node %s", attn_node.name)
            # need to set the shape so that it gets picked up as input shape of next attn_norm
            attn_node.in_dims = attn_node.out_dims = [Dim.unnamed(in_shape)]

            # remove all the nodes except the input node
            nodes_in_match = set(node_match.nngraph_op for node_match in match.nodes)
            nodes_in_match.remove(inp_node_pair[0])
            G.remove_all(nodes_in_match)

            # connect the attn node
            G.add_edge(NNEdge(from_node=inp_node_pair[0], from_idx=inp_node_pair[1], to_node=attn_node))
            for to_node, to_idx in out_node_pairs:
                G.add_edge(NNEdge(from_node=attn_node, to_idx=to_idx, to_node=to_node))

            # add quantization back
            if G.quantization:
                G.quantization[attn_node.name] = qrec
                if stats:
                    G.quantization.stats[attn_node.name] = stats

        if has_modified_graph:
            # if we modified can we do on more than one axis?
            pattern = RepeatNodePattern(
                NodePattern(AttentionNormNode),
                min_num=1,
                then_element=NodePattern(AttentionNormNode)
            )
            for match in NNGraphMatcher(pattern, cache_outputs=False).match_graph(G):
                # search is upwards so reverse found nodes
                nodes = [node.nngraph_op for node in reversed(match.nodes)]
                primary_node = nodes[0]
                out_node_pairs = [edge.to_pair for edge in G.out_edges(nodes[-1])]
                # axes become concat of all axes
                primary_node.axes = reduce(lambda s,x: s+x.axes, nodes, tuple())
                if G.quantization:
                    inter_qtypes = [G.quantization[node.name].out_qs[0] for node in nodes[:-1]]
                    pri_qrec = G.quantization[primary_node.name]
                    pri_qrec.cache['internal'] = inter_qtypes
                    pri_qrec.out_qs = [G.quantization[nodes[-1].name].out_qs[0]]
                    if G.quantization.stats:
                        inter_stats = [G.quantization.stats[node.name]['range_out'][0] for node in nodes[:-1]]
                        pri_stats = G.quantization.stats[primary_node.name]
                        pri_stats['range_out'] = G.quantization.stats[nodes[-1].name]['range_out']
                        pri_stats['internal'] = inter_stats

                G.remove_all(nodes[1:])
                LOG.info("combining attention norm nodes %s - new axes %s",
                         ",".join(node.name for node in nodes), primary_node.axes)
                for to_node, to_idx in out_node_pairs:
                    G.add_edge(NNEdge(from_node=primary_node, to_idx=to_idx, to_node=to_node))

        return has_modified_graph
