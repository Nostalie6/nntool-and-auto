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

import logging

import numpy as np

from nntool.graph.dim import (PAD_HORIZ_DIMS, PAD_VERT_DIMS, Conv2DFilterDim,
                              FcFilterDim)
from nntool.graph.manipulations.eliminate_transposes.transpose_helpers import \
    apply_transpose
from nntool.graph.types import (ActivationNodeBase, ConcatNode, Conv2DNode,
                                ConvFusionNode, LinearFusionNode, LinearNode,
                                NNEdge, OutputNode, PoolingNodeBase, Conv2DBase,
                                ReshapeNode, SplitNode, TransposeNode)
from nntool.utils.graph import Edge, GraphView

from ..matcher import (Matcher, description, groups, match_name, run_after,
                       run_again_on_match, run_qtune_on_match)

LOG = logging.getLogger(__name__)


def search_for_filter(G: GraphView, edge: Edge, edges=None):
    if edges is None:
        edges = []
    if len(G.out_edges(edge.from_node)) > 1:
        return None
    edges.insert(0, edge)
    if isinstance(edge.from_node, (Conv2DNode, ConvFusionNode, LinearFusionNode, LinearNode)):
        return edges
    if isinstance(edge.from_node, (ReshapeNode, TransposeNode, ActivationNodeBase, PoolingNodeBase)):
        return search_for_filter(G, G.in_edges(edge.from_node)[0], edges=edges)
    return None


def list_index(seq, elem):
    return next(iter([idx for idx, elems in enumerate(seq) if elem in elems]), -1)


def adjust_to_shape(new_shape, old_hint, old_shape):
    old_idx, new_idx = 0, 0
    new_hint = []
    hint_seq = []
    addit = False

    while old_idx < len(old_shape):
        new_dim, old_dim = new_shape[new_idx], old_shape[old_idx]
        if new_dim == old_dim:
            hint_seq.extend(old_hint[old_idx])
            addit = True
            new_idx += 1
            old_idx += 1
        elif new_dim == 1:
            hint_seq.append(None)
            addit = True
            new_idx += 1
        elif old_dim == 1:
            hint_seq.extend(old_hint[old_idx])
            old_idx += 1
        elif old_dim < new_dim:
            factor = 1
            while factor < new_dim and old_idx < len(old_shape):
                factor *= old_shape[old_idx]
                hint_seq.extend(old_hint[old_idx])
                old_idx += 1
            if factor != new_dim:
                return None
            addit = True
        else:  # old_dim > new_dim:
            return None
            # TODO - Support expansion of dimensions
            # factor = 1
            # while factor < old_dim and new_idx < len(old_shape):
            #     factor *= new_shape[old_idx]
            #     hint_seq.extend(old_hint[old_idx])
            #     new_hint.append(hint_seq)
            #     new_idx += 1
            # if factor != old_dim:
            #     return None
        if addit:
            # c mixed with spatial or batch not supported
            # TODO - relax if it is 'unmixed' later
            if 'c' in hint_seq and len(hint_seq) > 1:
                return None
            new_hint.append(hint_seq)
            hint_seq = []
            addit = False

    return new_hint


def reduce_slices(sl_list, axis, amount):
    return [
        [(sl[0] - amount, sl[1] - amount, sl[2]) if axis == idx else sl
         for idx, sl in enumerate(sl_elem)]
        for sl_elem in sl_list]

def process_intermediate_nodes(filter_edges, hint, shape):
    final_hint, final_shape = hint, shape
    reshapes = []
    for edge in filter_edges:
        if isinstance(edge.to_node, ReshapeNode):
            hint_before = final_hint
            final_hint = adjust_to_shape(
                        edge.to_node.shape, final_hint, final_shape)
            if final_hint is None:
                break
            reshapes.append(
                        (edge.to_node, hint_before, final_hint))
            final_shape = edge.to_node.shape
        elif isinstance(edge.to_node, TransposeNode):
            final_hint = apply_transpose(
                        final_hint, edge.to_node.transpose)
            final_shape = apply_transpose(
                        final_shape, edge.to_node.transpose)
    return final_hint,final_shape,reshapes

@groups('*')
@match_name("remove_split_unused")
@run_qtune_on_match
@run_after('slice_to_split')
@run_again_on_match('trim_unused_kernel', 'split_concat', 'remove_noops', 'remove_copies', 'insert_copies')
@description("removes splits that go to unused outputs if the removed items can be eliminated earlier in the graph")
class RemoveSplitUnusedMatch(Matcher):
    def _match(self, G: GraphView, **kwargs) -> bool:
        # TODO - Extend this to handle slices (or perhaps another matcher but probably not)
        # TODO - Add support for matmuls
        graph_changed = False
        run_again = True
        while run_again: # To make things easier to understand slice off one unused output at a time
            if graph_changed:
                G.add_dimensions()
            run_again = False
            splits_seen = set()
            for unused_output in [node for node in G.nodes(node_classes=OutputNode) if node.not_used]:
                in_edge = G.in_edges(unused_output)[0]
                split_node = in_edge.from_node
                split_out_edges = G.indexed_out_edges(split_node)
                if not isinstance(split_node, SplitNode):
                    continue
                if split_node in splits_seen:
                    run_again = True
                    continue
                filter_edges = search_for_filter(G, G.in_edges(split_node)[0])
                if filter_edges is None:
                    continue
                filter_node = start_node = filter_edges[0].from_node
                if isinstance(filter_node, (ConvFusionNode, LinearFusionNode)):
                    filter_node = next(iter(node for node in filter_node.contained_nodes(
                    ) if isinstance(node, (Conv2DNode, LinearNode))))
                if isinstance(filter_node,
                 Conv2DNode):
                    hint = filter_node.out_dims[0].order
                elif isinstance(filter_node, LinearNode):
                    if filter_node.batch_size > 1:
                        hint = ['c', 'n'] if filter_node.batch_minor else ['n', 'c']
                    else:
                        hint = ['c']
                hint = [elem if isinstance(elem, list) else [
                    elem] for elem in hint]
                shape = start_node.out_dims[0].shape
                final_hint, final_shape, reshapes = process_intermediate_nodes(filter_edges, hint, shape)
                if final_hint is None:
                    continue
                split_dim = final_hint[split_node.axis]

                if 'h' in split_dim or 'w' in split_dim:
                    # if h and w have been combined we can still cope if 1D
                    if 'h' in split_dim and 'w' in split_dim:
                        if len(split_dim) != 2:  # can't cope with mixed spatial and channel
                            continue
                        if shape[hint.index(['h'])] == 1:
                            split_dim = ['w']
                        elif shape[hint.index(['w'])] == 1:
                            split_dim = ['h']
                        else:
                            continue  # can't cope with mixed 2D spatial

                if len(split_dim) > 1:
                    continue
                split_dim = split_dim[0]
                split_filter_idx = hint.index([split_dim])
                cut_outputs = split_node.act_slices[in_edge.from_idx][split_node.axis]
                if cut_outputs[2] != 1:  # assume stride of 1 for now
                    continue
                reduce_by = (cut_outputs[1] - cut_outputs[0])

                # linear batch case
                if split_dim == 'n':
                    LOG.warning(f"elimination of redundant batch dims on {filter_node.name} not supported")
                    continue # TODO - Could be done. Need to insert a reshape and then a split to slice off unused
                # channel case
                elif split_dim == 'c':
                    # this can be relaxed if c is split over multiple dimensions
                    # but c will need to be indexed i.e. c0 c1 etc if split to track transposes
                    if final_shape[split_node.axis] != shape[split_filter_idx]:
                        continue
                    if isinstance(filter_node, Conv2DBase) and filter_node.groups > 1:
                        continue

                    LOG.info(
                        f'removing unused output on split {split_node.name} by removing '
                        f'output channels {cut_outputs[0]} to {cut_outputs[1] - 1} on {filter_node.name}')
                    splits_seen.add(split_node)
                    filter_in_edges = G.in_edges(start_node)
                    if isinstance(filter_node, (Conv2DNode, LinearNode)):
                        # remove channels from output
                        weights = filter_in_edges[1].from_node
                        biases = filter_in_edges[2].from_node
                        old_filter_dim = filter_node.filter_dim
                        if isinstance(filter_node, Conv2DNode):
                            filter_node.filter_dim = Conv2DFilterDim(
                                old_filter_dim.h,
                                old_filter_dim.w,
                                old_filter_dim.out_c - reduce_by,
                                old_filter_dim.in_c)
                        else:
                            filter_node.filter_dim = FcFilterDim(
                                old_filter_dim.out_c - reduce_by,
                                old_filter_dim.in_c)
                        filter_node.filter_dim.impose_order(
                            old_filter_dim.order)

                        weights_slice_start = tuple(
                            slice(0, cut_outputs[0], 1) if idx == split_filter_idx else slice(
                                0, dim, 1)
                            for idx, dim in enumerate(old_filter_dim.shape))
                        weights_slice_end = tuple(
                            slice(cut_outputs[1], dim, 1) if idx == split_filter_idx else slice(
                                0, dim, 1)
                            for idx, dim in enumerate(old_filter_dim.shape))
                        weights.value = np.concatenate(
                            (weights.value[weights_slice_start],
                             weights.value[weights_slice_end]),
                            axis=split_filter_idx)
                        biases.value = np.concatenate(
                            (biases.value[0:cut_outputs[0]], biases.value[cut_outputs[1]:]))
                # spatial dim case
                elif split_dim in ['h', 'w']:
                    if any(isinstance(edge.from_node, PoolingNodeBase) for edge in filter_edges):
                        continue  # TODO - can't cope with pooling if spatial
                    # if filter_node.dilation != 1:
                    #     continue  # TODO - can't cope with dilation
                    if filter_node.input_dilation:
                        continue # don't cope with input dilation
                    spatial_dim = shape[split_filter_idx]
                    split_dim = split_dim[0]
                    if final_shape[split_node.axis] != spatial_dim:
                        continue
                    filter_dim = getattr(filter_node.filter_dim, split_dim)
                    dilation = getattr(filter_node.dilation, split_dim)
                    filter_dim = filter_dim + (filter_dim - 1) * (dilation - 1)
                    pad_dims = [getattr(filter_node.padding, pad_dim)
                                for pad_dim in (PAD_VERT_DIMS if split_dim == "h" else PAD_HORIZ_DIMS)]
                    # as long as this fusion doesn't delete used pad elements this should be ok
                    # need to add another fusion where filter kernel elements that only hit pad are removed
                    # if sum(pad_dims) > 0 and filter_node.pad_type != "zero":
                    #     continue
                    stride_dim = getattr(filter_node.stride, split_dim)

                    middle_cut = (cut_outputs[0] != 0 and cut_outputs[1] != spatial_dim)
                    if filter_dim > 1 and middle_cut:
                        continue  # don't allow middle cut if filter > 1

                    splits_seen.add(split_node)

                    LOG.info(
                        f'removing unused output on split {split_node.name} by extracting spatial '
                        f'output {split_dim} {cut_outputs[0]} to {cut_outputs[1] - 1} on {filter_node.name}')

                    # Padded Input size from output size
                    # I + Pr + Pl = K + OS - S

                    # From here on when I say left or right (W) that could also be top or bottom (H)
                    # find out how much pad and input to keep each side
                    # we could be slicing the left or the right
                    original_input_size = getattr(
                        filter_node.in_dims[0], split_dim)
                    if cut_outputs[0] <= 0:
                        padded_input_dim_left = 0
                    else:
                        padded_input_dim_left = filter_dim + cut_outputs[0] * stride_dim - stride_dim
                    out_dim_rignt = spatial_dim - cut_outputs[1]
                    if out_dim_rignt <= 0:
                        padded_input_dim_right = 0
                    else:
                        padded_input_dim_right = filter_dim + out_dim_rignt * stride_dim - stride_dim

                    keep_outputs = []
                    throw_outputs = []
                    splits = []
                    if middle_cut:
                        reduce_by = cut_outputs[1] - cut_outputs[0]
                        keep_pad_left = min(pad_dims[0], padded_input_dim_left)
                        keep_pad_left += keep_pad_left%stride_dim
                        padded_input_dim_left = padded_input_dim_left - keep_pad_left
                        padded_input_dim_left += abs(padded_input_dim_left) % stride_dim
                        keep_pad_right = min(pad_dims[1], padded_input_dim_right)
                        padded_input_dim_right = original_input_size - (padded_input_dim_right - keep_pad_right)
                        keep_pad = [keep_pad_left, keep_pad_right]
                        out_idx = 0
                        if padded_input_dim_left:
                            splits.append(padded_input_dim_left)
                            keep_outputs.append(out_idx)
                            out_idx += 1                        
                        splits.append(padded_input_dim_right - padded_input_dim_left)
                        throw_outputs.append(out_idx)
                        out_idx += 1
                        if original_input_size - padded_input_dim_right > 0:
                            splits.append(original_input_size - padded_input_dim_right)
                            keep_outputs.append(out_idx)
                    else:
                        # logic here is to look from left and right and overflow into the opposite side padding
                        # start from left side
                        keep_pad_left = pad_dims[0] if padded_input_dim_left > pad_dims[0] else 0
                        padded_input_dim_left -= keep_pad_left
                        if padded_input_dim_left > 0:
                            keep_input_left = min(
                                original_input_size, padded_input_dim_left)
                            padded_input_dim_left -= keep_input_left
                            keep_pad_right_forced = padded_input_dim_left
                        else:
                            keep_input_left = keep_pad_right_forced = 0

                        # start from right side
                        keep_pad_right = pad_dims[1] if padded_input_dim_right > pad_dims[1] else 0
                        padded_input_dim_right -= keep_pad_right
                        if padded_input_dim_right > 0:
                            keep_input_right = min(
                                original_input_size, padded_input_dim_right)
                            padded_input_dim_right -= keep_input_right
                            keep_pad_left_forced = padded_input_dim_right
                        else:
                            keep_input_right = keep_pad_left_forced = 0

                        # final pad keep
                        keep_pad = [
                            max(keep_pad_left_forced, keep_pad_left),
                            max(keep_pad_right_forced, keep_pad_right)]

                        # keeping less input than current so need to slice input to filter a bit
                        if keep_input_left + keep_input_right < original_input_size:
                            # this can end up as a 2 or 3 output split with a concat if 3 output
                            out_idx = 0
                            if keep_input_left:
                                splits.append(keep_input_left)
                                keep_outputs.append(out_idx)
                                out_idx += 1

                            splits.append(original_input_size -
                                        keep_input_left - keep_input_right)
                            throw_outputs.append(out_idx)

                            out_idx += 1
                            if keep_input_right:
                                splits.append(keep_input_right)
                                keep_outputs.append(out_idx)

                    if len(splits) > 1:
                        act_slices, out_shapes, axis = SplitNode.get_splits(
                            in_shape=filter_node.in_dims[0].shape,
                            axis=filter_node.in_dims[0].get_order_idx(
                                split_dim),
                            splits=splits)
                        new_split = SplitNode(
                            G.unique_name(f'{filter_node.name}_unused_split'),
                            act_slices=act_slices,
                            out_shapes=out_shapes,
                            axis=axis
                        )
                        orig_in_edge = G.indexed_in_edges(start_node)[0]
                        G.remove_edge(orig_in_edge)
                        G.add_edge(orig_in_edge.clone(
                            to_node=new_split,
                        ))
                        for idx in throw_outputs:
                            G.add_edge(NNEdge(
                                from_node=new_split,
                                from_idx=idx,
                                to_node=G.add_output(not_used=True)))
                        if len(keep_outputs) == 2:
                            new_concat = ConcatNode(
                                G.unique_name(
                                    f'{filter_node.name}_used_concat'),
                                axis=axis
                            )
                            for to_idx, from_idx in enumerate(keep_outputs):
                                G.add_edge(NNEdge(
                                    from_node=new_split,
                                    from_idx=from_idx,
                                    to_node=new_concat,
                                    to_idx=to_idx))
                            G.add_edge(NNEdge(
                                from_node=new_concat,
                                to_node=start_node))
                        else:
                            G.add_edge(NNEdge(
                                from_node=new_split,
                                from_idx=keep_outputs[0],
                                to_node=start_node))

                    # set the new pad
                    for idx, pad_dim in enumerate((PAD_VERT_DIMS if split_dim == "h" else PAD_HORIZ_DIMS)):
                        setattr(filter_node.padding, pad_dim, keep_pad[idx])

                graph_changed = True

                # adjust reshapes dimensions
                for reshape, hint_from, hint_to in reshapes:
                    oc_idx_from, oc_idx_to = list_index(
                        hint_from, split_dim), list_index(hint_to, split_dim)
                    reshape.old_shape = tuple(
                        dim-reduce_by if idx == oc_idx_from else dim
                        for idx, dim in enumerate(reshape.old_shape))
                    reshape.shape = tuple(
                        dim-reduce_by if idx == oc_idx_to else dim
                        for idx, dim in enumerate(reshape.shape))

                # remove split output and reduce slices if after
                split_node.act_slices = (split_node.act_slices[:in_edge.from_idx] +
                                         reduce_slices(
                                            split_node.act_slices[in_edge.from_idx+1:],
                                            split_node.axis,
                                            reduce_by))
                split_node.out_shapes = (split_node.out_shapes[:in_edge.from_idx] +
                                         split_node.out_shapes[in_edge.from_idx+1:])

                # remove unused output
                idx = None
                for edge_bundle in split_out_edges:
                    if len(edge_bundle) == 1 and edge_bundle[0] == in_edge:
                        idx = edge_bundle[0].from_idx
                        G.remove(unused_output)
                    elif idx is not None:
                        for edge in edge_bundle:
                            G.remove_edge(edge)
                            G.add_edge(edge.clone(from_idx=idx))
                        idx += 1

        return graph_changed
