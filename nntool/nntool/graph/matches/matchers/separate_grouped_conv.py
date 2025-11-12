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

from copy import deepcopy
import logging

from nntool.graph.types import (Conv2DNode, ConcatNode, NNEdge,
                                ConstantInputNode, SplitNode)
from nntool.utils.exception import NNToolInternalError
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, match_name,
                       modifies_dimensions)

LOG = logging.getLogger(__name__)

def copy_stat(graph, old_node_name, new_node_name, n_inp=None, n_outs=None):
    old_stat = graph.quantization.stats.get(old_node_name)
    if old_stat is not None:
        graph.quantization.stats[new_node_name] = old_stat
        if n_inp is not None:
            graph.quantization.stats[new_node_name]["range_in"] = [old_stat["range_in"][0]] * n_inp
        if n_outs is not None:
            graph.quantization.stats[new_node_name]["range_out"] = [old_stat["range_out"][0]] * n_outs

@match_name("separate_grouped_conv")
@description("Split grouped convolution into single layers (this is needed in HWC layout since grouped conv are not supported)")
@modifies_dimensions(True)
class SeparateGroupedConvs(Matcher):

    def _match(self, G: GraphView, **kwargs):
        modified_graph = False
        opts = kwargs.get('opts', {})
        nodes = opts.get('node_names', tuple())
        for node in G.nodes(node_classes=Conv2DNode):
            if node.groups == 1 or node.is_depthwise_conv():
                continue
            if nodes and node.name not in nodes:
                continue
            groups = node.groups

            modified_graph = True
            in_edges = G.indexed_in_edges(node)
            w_in_order = node.in_dims_hint[1]
            in_c_idx = w_in_order.index('in_c')
            out_c_idx = w_in_order.index('out_c')
            w_node = in_edges[1].from_node
            dim_w_node = deepcopy(w_node.dims)

            if node.filt_in_c_per_group is not None:
                assert node.filt_out_c_per_group is None
                filt_in_c_per_group = node.filt_in_c_per_group
                filt_out_c_per_group = dim_w_node[out_c_idx]
            elif node.filt_out_c_per_group is not None:
                filt_in_c_per_group = dim_w_node[in_c_idx]
                filt_out_c_per_group = node.filt_out_c_per_group
            else:
                raise NNToolInternalError(
                    f'node {node.name} - groups is set but neither filt_in_c_per_group '
                    'nor filt_out_c_per_group are set')

            dim_w_node[in_c_idx] = filt_in_c_per_group
            dim_w_node[out_c_idx] = filt_out_c_per_group

            b_node = in_edges[2].from_node
            dim_b_node = deepcopy(b_node.dims)
            dim_b_node[0] = filt_out_c_per_group
            out_edges = G.out_edges(node)
            G.remove(node)
            G.remove(w_node)
            G.remove(b_node)
            in_order = tuple(node.in_dims_hint[0])
            out_order = tuple(node.out_dims_hint[0])
            in_shape = node.in_dims[0].shape

            split_in_ch = SplitNode.from_splits(
                G.unique_name(f'{node.name}_split_inc'),
                in_shape,
                axis=in_order.index("c"),
                num_splits=groups
            )
            G.add_edge(NNEdge(in_edges[0].from_node, split_in_ch))

            out_concat = ConcatNode(
                G.unique_name(f'{node.name}_concat_out_c'),
                axis=out_order.index("c"),
            )

            in_c_off = out_c_off = 0
            for g in range(groups):
                w_slices = tuple(
                    (slice(out_c_off, out_c_off+filt_out_c_per_group, 1) if axis == out_c_idx else
                    (slice(in_c_off, in_c_off+filt_in_c_per_group, 1) if axis == in_c_idx else
                     slice(0, dim, 1))
                    )
                    for axis, dim in enumerate(w_node.dqvalue.shape)
                )
                new_filt_dim = deepcopy(node.filter_dim)
                new_filt_dim.in_c = filt_in_c_per_group
                new_filt_dim.out_c = filt_out_c_per_group
                new_w_node = ConstantInputNode(
                    name=f"{w_node.name}_g{g}",
                    dims=deepcopy(dim_w_node),
                    value=w_node.dqvalue[w_slices]
                )
                assert new_w_node.value.shape == tuple(dim_w_node)
                new_b_node = ConstantInputNode(
                    name=f"{b_node.name}_g{g}",
                    dims=deepcopy(dim_b_node),
                    value=b_node.dqvalue[slice(out_c_off, out_c_off+filt_out_c_per_group, 1)]
                )
                conv = Conv2DNode(
                    G.unique_name(f'{node.name}_conv_group{g}'),
                    filter_dim=new_filt_dim,
                    in_dims_hint=deepcopy(node.in_dims_hint),
                    out_dims_hint=deepcopy(node.out_dims_hint),
                    ker_in_order=deepcopy(node.ker_in_order),
                    ker_out_order=deepcopy(node.ker_out_order),
                    dilation=deepcopy(node.dilation),
                    groups=1,
                    stride=deepcopy(node.stride),
                    padding=deepcopy(node.padding)
                )
                if G.quantization:
                    copy_stat(G, in_edges[0].from_node.name, split_in_ch.name, n_outs=groups)
                    copy_stat(G, w_node.name, new_w_node.name)
                    copy_stat(G, b_node.name, new_b_node.name)
                    copy_stat(G, node.name, conv.name)
                    copy_stat(G, out_concat.name, conv.name, n_inp=groups)

                G.add_edge(NNEdge.from_pairs((split_in_ch, g), (conv, 0)))
                G.add_edge(NNEdge.from_pairs((new_w_node, 0), (conv, 1)))
                G.add_edge(NNEdge.from_pairs((new_b_node, 0), (conv, 2)))

                G.add_edge(NNEdge.from_pairs((conv, 0), (out_concat, g)))

                if node.filt_in_c_per_group is not None:
                    in_c_off += filt_in_c_per_group
                else:
                    out_c_off += filt_out_c_per_group

            for edge in out_edges:
                G.add_edge(NNEdge.from_pairs((out_concat, 0), edge.to_pair))

        return modified_graph