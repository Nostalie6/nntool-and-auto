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

from itertools import zip_longest
import logging
import typing

from nntool.graph.dim import DilationDim, Dim, PadDim
from nntool.graph.nngraph_graph_matcher import NNGraphMatcher
from nntool.graph.types import Conv2DNode, NNEdge, ReshapeNode
from nntool.graph.types.activations import ActivationNodeBase
from nntool.graph.types.tensor_shape import (BatchToSpaceNode,
                                             SpaceToBatchNode,
                                             StridedSliceNode)
from nntool.utils.graph_matcher_base import NodePattern

from ..matcher import Matcher, description, groups, match_name, run_before

if typing.TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph


LOG = logging.getLogger(__name__)

@groups('*')
@match_name("fuse_dilation")
@description("""Fuse dilation patterns with space to batch and batch to space into convs""")
@run_before('*')
class FuseDilation(Matcher):

    def _match(self, G: 'NNGraph', **kwargs):
        # setup match pattern
        conv_wo_act = lambda input: (NodePattern(
            'conv2d',
            name='conv',
            inputs=[input, None, None]
        ))
        conv_with_act = lambda input: (NodePattern(
            ActivationNodeBase,
            name='act',
            inputs=[
                NodePattern(
                    'conv2d',
                    name='conv',
                    inputs=[
                        input,
                        None,
                        None]
                )]))
        wo_reshape = lambda input: conv_with_act(input)|conv_wo_act(input)
        with_reshape = lambda input: (NodePattern('reshape', name='reshapeout', inputs=[
            wo_reshape(NodePattern('reshape', name='reshapein', inputs=[
                input
            ]))
        ]))
        with_or_without_reshape = lambda input: wo_reshape(input)|with_reshape(input)
        pattern = NodePattern('batch_to_space', name='bts', inputs=[
            with_or_without_reshape(
                NodePattern('space_to_batch', name='stb')
            )]
        )

        modified_graph = False
        for match in NNGraphMatcher(pattern).match_graph(G):
            dilation = None
            padding = None
            if not match.get_op('reshapein'): # 2D case
                stb, conv, act, bts = [
                    op.nngraph_op if op else None
                    for op in match.get_ops('stb', 'conv', 'act', 'bts')]
                after_node = conv
                before_node = conv
                if not stb:
                    continue
                if (not conv.in_dims_hint or conv.in_dims_hint[0] != ['n', 'h', 'w', 'c']):
                    continue
                block_shape = stb.block_shape
                if len(block_shape) != 2:
                    continue
                dilation = tuple(block_shape)
                padding = stb.pads
                new_shape = stb.in_dims[0].shape[1:]
                remove_batch = ReshapeNode(
                    G.unique_name(f'{conv.name}_rbatch'),
                    shape=new_shape)
                G.insert_node_before(remove_batch, conv, edge_class=NNEdge)
                insert_batch = ReshapeNode(
                    G.unique_name(f'{conv.name}_ibatch'),
                    shape=bts.out_dims[0].shape)
                G.insert_node_after(act if act else conv, insert_batch, edge_class=NNEdge)
                crops = bts.crops
            else: # 1D case
                stb, before_node, conv, act, after_node, bts = [
                    op.nngraph_op if op else None
                    for op in match.get_ops('stb', 'reshapein', 'conv', 'act', 'reshapeout', 'bts')]
                if (not conv.in_dims_hint or conv.in_dims_hint[0] != ['n', 'h', 'w', 'c']):
                    continue
                block_shape = stb.block_shape
                if len(block_shape) != 1:
                    continue
                # pad the input shape to the stb in line with the reshape that
                # is doing the 1D -> 2D
                in_dim = list(stb.in_dims[0].shape)
                if before_node.shape[1] == 1:
                    dilation = tuple([1, block_shape[0]])
                    padding = [(0, 0), stb.pads[0]]
                    new_shape = [1] + in_dim[1:] # shape after expand 1D 2D without batch
                    crops = [(0, 0)] + bts.crops
                elif before_node.shape[2] == 1:
                    dilation = tuple([block_shape[0], 1])
                    padding = [stb.pads[0], (0, 0)]
                    new_shape = in_dim[1:2] + [1, in_dim[2]] # shape after expand 1D 2D without batch
                    crops = bts.crops + [(0, 0)]
                else:
                    continue
                # rewrite reshapes - the reshapes are within the stb -> bts
                before_node.shape = Dim.unnamed(new_shape)
                after_node.shape = Dim.unnamed(bts.out_dims[0].shape)

            modified_graph = True

            # remove the stb -> bts pair
            G.remove_and_reconnect(stb, edge_class=NNEdge)
            G.remove_and_reconnect(bts, edge_class=NNEdge)

            # modify the conv
            # add new dilation and padding
            conv.dilation = DilationDim(*dilation)
            padding = [dim for dim_set in padding for dim in dim_set]
            pad_dim = PadDim(*padding)
            if pad_dim != 0:
                conv.padding = pad_dim
            # remove the batch dimension
            conv.remove_batch()

            # if there is a crop place that after the convolution
            if any(crop != 0 for crop_pair in crops for crop in crop_pair):
                # calculate new output shape
                out_shape = conv.get_output_size(
                    [Dim.named_ordered(
                        h=new_shape[0], w=new_shape[1], c=new_shape[2])])[0]
                # calculate slice and output shape
                slices = [(crop_start, dim-crop_end, 1)
                        for dim, (crop_start, crop_end)
                        in zip_longest(out_shape, crops, fillvalue=(0, 0))]
                out_shape = [sl[1] - sl[0] for sl in slices]
                ssnode = StridedSliceNode(
                    G.unique_name(f'{conv.name}_slice'),
                    act_slice=slices, out_shape=out_shape)
                G.insert_node_after(conv, ssnode, edge_class=NNEdge)

        return modified_graph
