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

import logging
from copy import deepcopy

from nntool.graph.types import (Conv2DNode, ConvFusionNode,
                                DepthSeparableConvFusionNode, FusionInputNode,
                                FusionOutputNode, ReluNode)
from nntool.quantization.new_qrec import QRec
from nntool.utils.graph import Edge, GraphView

from ..matcher import (Matcher, description, match_name)

LOG = logging.getLogger(__name__)

class MergeStopError(Exception):
    pass


class MergeAbortError(Exception):
    pass

class DSConvMatcher():
    def __init__(self) -> None:
        self.first_conv = None
        self.first_conv_fusion = None
        self.second_conv = None
        self.second_conv_fusion = None
        self.valid_activations = (ReluNode, )
        self.order = []

    @classmethod
    def from_node(cls, G, node) -> 'DSConvMatcher':
        matcher = cls()
        try:
            matcher.add_node(node)
            while node:
                edges = G.out_edges(node)
                if len(edges) > 1:
                    break
                node = edges[0].to_node
                matcher.add_node(node)
        except MergeStopError:
            pass
        except MergeAbortError:
            return None
        return matcher

    def add_node(self, params, fusion=None):

        if isinstance(params, ConvFusionNode):
            for cnode in params.contained_nodes():
                self.add_node(cnode, fusion=params)
        elif isinstance(params, Conv2DNode):
            if self.first_conv is None:
                if params.is_depthwise_conv() and params.filter_dim.h == 3 and params.filter_dim.w == 3:
                    self.first_conv = params
                    self.first_conv_fusion = fusion
                else:
                    raise MergeAbortError()
            elif self.second_conv is None:
                if params.filter_dim.h == 1 and params.filter_dim.w == 1:
                    self.second_conv = params
                    self.second_conv_fusion = fusion
                else:
                    raise MergeAbortError()
            else:
                raise MergeStopError()
            self.order.append(params)

        elif isinstance(params, self.valid_activations):
            self.order.append(params)
        else:
            raise MergeStopError()  # @IgnoreException

    def fuse(self, G: GraphView):
        fusion_node_name = G.unique_name(f'{self.first_conv.name}_{self.second_conv.name}_fusion')

        nodes_in_fusion = 0
        if self.first_conv_fusion is not None:
            in_edges = G.indexed_in_edges(self.first_conv_fusion)
            nodes_in_fusion += len(self.first_conv_fusion.contained_nodes())
            subg1 = self.first_conv_fusion.subgraph
            subg_output = subg1.outputs()
            last_node = subg1.in_edges(subg_output[0])[0].from_node
            assert len(subg_output) == 1
            subg1.remove_all(subg_output)
            G.remove(self.first_conv_fusion)
        else:
            in_edges = G.indexed_in_edges(self.order[0])
            subg1 = GraphView()
            subg1.add_node(self.first_conv)
            in_edges = G.indexed_in_edges(self.first_conv)
            G.remove(self.first_conv)

        if self.second_conv_fusion is not None:
            in_edges += G.indexed_in_edges(self.second_conv_fusion)[1:]
            fusion_outputs = G.out_edges(self.second_conv_fusion)
            subg2 = self.second_conv_fusion.subgraph
            subg_inputs = subg2.inputs()
            first_node = subg2.out_edges(subg_inputs[0])[0].to_node
            subg2.remove(subg_inputs[0])
            subg2.merge(subg1)
            subg2.add_edge(Edge(from_node=last_node, to_node=first_node))
            G.remove(self.second_conv_fusion)
        else:
            fusion_outputs = G.out_edges(self.order[-1])
            subg2 = GraphView()
            subg2.add_node(self.second_conv)

        fusion = DepthSeparableConvFusionNode(
            fusion_node_name,
            first_conv=self.first_conv,
            second_conv=self.second_conv,
            fusion_type="depthseparable_conv",
            subgraph=subg2,
            in_dims_hint=self.first_conv.in_dims_hint,
            out_dims_hint=self.second_conv.out_dims_hint,
            in_dims=deepcopy(self.first_conv.in_dims),
            out_dims=deepcopy(self.order[-1].out_dims),
            inout_set=True,
        )
        G.add_node(fusion)

        for idx, edge in enumerate(in_edges):
            G.add_edge(edge.clone(to_node=fusion, to_idx=idx))

        for edge in fusion_outputs:
            G.add_edge(edge.clone(from_node=fusion))

        if G.quantization:
            for node in self.order:
                G.quantization.move_to_fusion(node, fusion)
            in_len = len(subg2.nodes(node_classes=FusionInputNode))
            in_qs = [None] * in_len
            ktype = None
            for node in subg2.nodes(node_classes=FusionInputNode):
                edge = subg2.out_edges(node)[0]
                qrec = G.quantization.get((self.first_conv_fusion.name, edge.to_node.name))
                if qrec is None:
                    qrec = G.quantization.get((self.second_conv_fusion.name, edge.to_node.name))

                if ktype is None:
                    ktype = qrec.ktype
                in_qs[node.idx] = qrec.in_qs[edge.to_idx]
            out_len = len(subg2.nodes(node_classes=FusionOutputNode))
            out_qs = [None] * out_len
            for node in subg2.nodes(node_classes=FusionOutputNode):
                edge = subg2.in_edges(node)[0]
                qrec = G.quantization[(self.second_conv_fusion.name, edge.from_node.name)]
                out_qs[node.idx] = qrec.out_qs[edge.from_idx]
            G.quantization[fusion_node_name] = QRec(in_qs=in_qs, out_qs=out_qs, ktype=ktype)
        s = 1


@match_name("fuse_depthseparable_conv")
@description("""Fuse Depthseparable convolution pattern (DW + PW convolution like Mobilenet V1)""")
class MatchDepthseparableConv(Matcher):
    def _match(self, G: GraphView, **kwargs):
        has_modified_graph = False

        for conv_node in G.nodes(node_classes=(Conv2DNode, ConvFusionNode)):
            if not conv_node in G.nodes():
                continue
            matcher = DSConvMatcher.from_node(G, conv_node)
            if not matcher:
                continue
            has_modified_graph = True
            matcher.fuse(G)

        return has_modified_graph
