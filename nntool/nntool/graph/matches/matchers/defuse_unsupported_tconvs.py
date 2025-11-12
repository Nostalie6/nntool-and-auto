# Copyright (C) 2024  GreenWaves Technologies, SAS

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

from nntool.graph.dim import PadDim, StrideDim, Conv2DFilterDim
from nntool.graph.types import (Conv2DNode, DilateResizeNode, NNEdge,
                                TransposeConv2DNode)
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, groups, match_name,
                       modifies_dimensions, needs_valid_dimension,
                       run_before, run_qtune_on_match)

LOG = logging.getLogger(__name__)


@match_name("defuse_unsupported_tconvs")
@description("Convert certain transposed convolutions to resizes followed by convolutions")
@run_before('fuse_gap_convs')
@groups('*')
@needs_valid_dimension
@modifies_dimensions(True)
@run_qtune_on_match
class DefuseUnsupportedTConvs(Matcher):

    def _match(self, G: GraphView, **kwargs):
        modified_graph = False

        for node in G.nodes(node_classes=TransposeConv2DNode):
            if node.groups == 1 and all(dilate == 1 for dilate in node.dilation):
                continue
            modified_graph = True
            in_edges = G.indexed_in_edges(node)
            out_edges = G.out_edges(node)
            G.remove(node)
            in_order = tuple(node.in_dims_hint[0])
            k_h, k_w = node.filter_dim.h, node.filter_dim.w
            s_h, s_w = node.stride.h, node.stride.w
            p_t = k_h - node.padding.t - 1
            p_b = k_h - node.padding.b + node.output_padding.h - 1
            p_l = k_w - node.padding.l - 1
            p_r = k_w - node.padding.r + node.output_padding.w - 1
            resize = DilateResizeNode(G.unique_name(f'{node.name}_resize'),
                                      axes=(in_order.index('h'), in_order.index('w')),
                                      strides=(s_h, s_w))
            filt_dim = node.filter_dim
            new_filt_dim = Conv2DFilterDim(
                h=filt_dim.h,
                w=filt_dim.w,
                out_c=filt_dim.out_c * node.groups if node.is_depthwise_conv() else filt_dim.out_c,
                in_c=1 if node.is_depthwise_conv() else filt_dim.in_c
            )
            if node.is_depthwise_conv():
                w_node = in_edges[1].from_node
                w_node.value = w_node.value.transpose((1,0,2,3))
            conv = Conv2DNode(
                G.unique_name(f'{node.name}_conv'),
                filter_dim=new_filt_dim,
                in_dims_hint=node.in_dims_hint,
                out_dims_hint=node.out_dims_hint,
                ker_in_order=node.ker_in_order,
                ker_out_order=node.ker_out_order,
                dilation=node.dilation,
                groups=node.groups,
                filt_in_c_per_group=1 if node.is_depthwise_conv() else filt_dim.in_c // node.groups,
                filt_out_c_per_group=1 if node.is_depthwise_conv() else None,
                stride=StrideDim(1),
                padding=PadDim(p_t, p_b, p_l, p_r))
            G.add_edge(NNEdge(resize, conv))
            G.add_edge(NNEdge.from_pairs(in_edges[0].from_pair, (resize, 0)))
            G.add_edge(NNEdge.from_pairs(in_edges[1].from_pair, (conv, 1)))
            G.add_edge(NNEdge.from_pairs(in_edges[2].from_pair, (conv, 2)))
            for edge in out_edges:
                G.add_edge(NNEdge.from_pairs((conv, 0), edge.to_pair))

            if G.quantization:
                qrec = G.quantization.get(node.name)
                if qrec:
                    G.quantization[conv.name] = qrec
                    del G.quantization[node.name]

        return modified_graph
