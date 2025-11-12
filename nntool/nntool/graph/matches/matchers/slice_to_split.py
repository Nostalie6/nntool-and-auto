# Copyright (C) 2020, 2023  GreenWaves Technologies, SAS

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
from collections.abc import MutableMapping
from functools import reduce

import numpy as np

from nntool.graph.dim import Dim
from nntool.graph.manipulations.eliminate_transposes.transpose_helpers import \
    reverse_transpose
from nntool.graph.types import (NNEdge, OutputNode, ReshapeNode, SplitNode,
                                StridedSliceNode, TransposeNode)
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, groups, match_name,
                       run_adjust_on_match, run_again_on_match,run_qtune_on_match,
                       run_before)
from .remove_unnecessary_quantize_operators import \
    RemoveUnnecessaryQuantizeOperators

LOG = logging.getLogger(__name__)


class SpecialOrderedDict(MutableMapping):
    def __init__(self, init=None) -> None:
        self._keys = []
        self._values = {}
        if init:
            for item in init:
                self[item[0]] = item[1]

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._keys[key]
        return self._values.__getitem__(key) # @IgnoreException

    def __delitem__(self, key) -> None:
        if isinstance(key, int):
            key = self._keys[key]
        self._values.__delitem__(key)
        self._keys.__delitem__(key)

    def __setitem__(self, key, value) -> None:
        if isinstance(key, int):
            raise ValueError('key cannot be numeric')
        if key not in self._keys:
            self._keys.append(key)
        self._values.__setitem__(key, value)

    def insert(self, index, item):
        key, value = item
        if key in self._keys:
            raise ValueError('key already present')
        if index < 0:
            index += len(self)
        index = min(max(index, 0), len(self))
        self._keys.insert(index, key)
        self._values[key] = value

    def move(self, index, key):
        if key not in self._keys:
            raise KeyError(f'key {key} not found')
        value = self[key]
        del self[key]
        self.insert(index, (key, value))

    def __iter__(self):
        return self._keys.__iter__()

    def __len__(self) -> int:
        return self._keys.__len__()


def sort_recursive(tree):
    if 'node' in tree:
        return tree
    return SpecialOrderedDict(sorted([(k, sort_recursive(v)) for k, v in tree.items()], key=lambda x: x[0]))


def build_slice_tree(slices, slice_nodes):
    # Build a sorted tree of the slices.
    tree = {}
    for idx, slice_set in enumerate(zip(*slices)):
        leaf = tree
        for sub_slice in slice_set:
            leaf = leaf.setdefault(sub_slice, {})
        if slice_nodes is not None:
            leaf['node'] = slice_nodes[idx]

    return sort_recursive(tree)


def check_tree_complete(tree, lengths, each_complete=False, allow_overlap=False, complete_unused=False):
    # Check that each subtree is a complete set of slices of all the iteration space below it.
    # if it isn't there are gaps and we cannot slice properly
    # if any space has a length greater than one the individual spaces below it must be complete
    if not tree or 'node' in tree:
        return True, False
    slices = list(tree.keys())
    # slices must not overlap
    no_overlap = all(sl[1] == slices[i+1][0]
                     for i, sl in enumerate(slices[:-1:]))
    if each_complete:
        if set(sl[1]-sl[0] for sl in slices) != {lengths[0]}:
            return False, True
    elif complete_unused:
        seg_idx = 0
        offset = 0
        while seg_idx < len(tree):
            sl = tree[seg_idx]
            if sl[0] > offset:
                tree.insert(
                    seg_idx, ((offset, sl[0], 1), {'node': '__UNUSED__'}))
            offset = max(offset, sl[1])
            seg_idx += 1
        if offset < lengths[0]:
            tree.insert(
                seg_idx, ((offset, lengths[0], 1), {'node': '__UNUSED__'}))

    else:
        # length of all the slices should equal the level interation space
        length = reduce(lambda s, x: None if s is None or s !=
                        x[0] else s+x[1]-x[0], slices, 0)
        if length != lengths[0]:
            return False, not no_overlap

    if not allow_overlap and not no_overlap:
        return False, not no_overlap
    rest = list(zip(*[check_tree_complete(
            tree[k],
            lengths[1::],
            each_complete=each_complete or (k[1]-k[0]) > 1,
            allow_overlap=allow_overlap,
            complete_unused=complete_unused)
            for k in tree]))
    return all(rest[0]), any(rest[1])


def build_slices_from_tree(tree, lengths, start=0, shape=None, multiple=1):
    if shape is None:
        shape = []
    slices = []
    ilen = np.prod(lengths[1::]) if lengths else 1
    for sl, subtree in tree.items():
        if subtree and 'node' not in subtree:
            sub_shape = shape.copy()
            sub_shape.append((sl[1]-sl[0]))
            slices.extend(build_slices_from_tree(
                subtree, lengths[1::], start=start+ilen*sl[0], multiple=(sl[1]-sl[0])*multiple, shape=sub_shape))
        else:
            slice_desc = (start+sl[0], start+sl[0]+(sl[1]-sl[0])*multiple, 1)
            shape_desc = tuple(shape+[sl[1]-sl[0]])
            if 'node' in subtree:
                slices.append((slice_desc, shape_desc, subtree['node']))
            else:
                slices.append((slice_desc, shape_desc))
    return slices


def combine_slices(lengths, slices, slice_nodes=None, allow_overlap=False, complete_unused=False):
    sl_tree = build_slice_tree(slices, slice_nodes)
    complete, overlap = check_tree_complete(sl_tree, lengths, allow_overlap=allow_overlap, complete_unused=complete_unused)
    if not complete:
        return None, overlap
    return build_slices_from_tree(sl_tree, lengths), overlap


def expand_slices(slices_and_shapes, shape_rest):
    slices = [tuple([sands[0]] + [(0, dim, 1) for dim in shape_rest]) for sands in slices_and_shapes]
    shapes = [tuple(list(sands[1]) + list(shape_rest))
              for sands in slices_and_shapes]
    nodes = [sands[2] for sands in slices_and_shapes]
    return slices, shapes, nodes

def reduce_first(shape, num):
    return (np.prod(shape[:num]),) + shape[num:]

@match_name("slice_to_split")
@description("collects slices from a single node and converts to a single split")
@run_before('remove_split_unused', 'insert_copies')
@groups('*')
@run_adjust_on_match
@run_again_on_match('split_concat', 'concat_split', 'combine_splits', 'remove_noops')
class SliceToSplitMatch(Matcher):
    @ staticmethod
    def slice_to_split(G, slice_nodes, slices):
        slice_node = slice_nodes[0]
        in_dims = slice_node.in_dims[0].shape
        slices = [sl[0] for sl in slices]
        if any(sl[2] != 1 for sl in slices):
            return False
        szes = tuple([sl[1] - sl[0] for sl in slices])
        # find sliced axes that differ
        diff_axis = tuple(idx for idx, (d1, d2) in enumerate(
            zip(szes, in_dims)) if d1 != d2)
        if len(diff_axis) != 1:
            return False
        # good to convert to a split
        axis = diff_axis[0]
        axis_slice = slices[axis]
        axis_dim = in_dims[axis]
        outs = []
        splits = []
        two_unused = axis_slice[0] > 0 and axis_slice[1] < axis_dim
        if axis_slice[0] > 0:
            two_unused = True
            splits.append(axis_slice[0])
            oparams = OutputNode(
                G.unique_name(
                    f'{slice_node.name}_unused{0 if two_unused else ""}'),
                not_used=True)
            oparams.at_options.allocate = 1
            outs.append(
                ((oparams, 0),))
        splits.append(axis_slice[1] - axis_slice[0])
        outs.append([(edge.to_node, edge.to_idx)
                     for edge in G.out_edges(slice_node.name)])
        if axis_slice[1] < axis_dim:
            splits.append(axis_dim - axis_slice[1])
            oparams = OutputNode(
                G.unique_name(
                    f'{slice_node.name}_unused{1 if two_unused else ""}'),
                not_used=True)
            oparams.at_options.allocate = 1
            outs.append(
                ((oparams, 0),))
        in_edge = G.in_edges(slice_node.name)[0]
        G.remove(slice_node)
        act_slices, out_shapes, axis = SplitNode.get_splits(
            in_dims, axis, splits=splits)
        LOG.info('replacing strided slice %s with split with %s redundant outputs',
                 slice_node.name, len(outs) - 1)
        split_params = SplitNode(slice_node.name, act_slices=act_slices,
                                 out_shapes=out_shapes, axis=axis)
        G.add_edge(NNEdge(from_node=in_edge.from_node,
                          from_idx=in_edge.from_idx, to_node=split_params))
        for out_idx, out_cons in enumerate(outs):
            for out_con in out_cons:
                G.add_edge(NNEdge(from_node=split_params, from_idx=out_idx,
                                  to_node=out_con[0], to_idx=out_con[1]))
        if G.quantization:
            G.add_dimensions()
            G.quantize(None)
            RemoveUnnecessaryQuantizeOperators().match(G)
        return True

    def _match(self, G: GraphView, **kwargs) -> bool:
        has_modified_graph = False
        slices_by_origin = {}
        for slice_node in [node for node in G.nodes() if isinstance(node, StridedSliceNode)]:
            in_edge = G.in_edges(slice_node.name)[0]
            group = slices_by_origin.setdefault(
                (in_edge.from_node, in_edge.from_idx), [])
            group.append(slice_node)
        for in_edge, slice_nodes in slices_by_origin.items():
            slices = list(zip(*[node.act_slice for node in slice_nodes]))
            if len(slice_nodes) == 1:
                if self.slice_to_split(G, slice_nodes, slices):
                    has_modified_graph = True
                continue

            # strides must be one
            if any(sl[2] != 1 for sl_axis in slices for sl in sl_axis):
                continue

            diff_axes = list([idx for idx, elems in enumerate(
                slices) if not all(elems[0] == elem for elem in elems[1::])])
            not_diff_axes = [idx for idx in range(
                len(slices)) if idx not in diff_axes]
            diff_slices = [sl for idx, sl in enumerate(
                slices) if idx in diff_axes]
            axis_lengths = in_edge[0].out_dims[in_edge[1]].shape
            if not_diff_axes and min(not_diff_axes) < max(diff_axes):
                transpose_from = tuple(range(len(slices)))
                transpose_to = tuple(diff_axes + not_diff_axes)
                axis_lengths = [axis_lengths[idx] for idx in transpose_to]
            else:
                transpose_from = transpose_to = None
            diff_axis_lengths = axis_lengths[0:len(diff_axes):]

            diff_slices, _ = combine_slices(
                diff_axis_lengths, diff_slices, slice_nodes, allow_overlap=True, complete_unused=True)
            if diff_slices is None:
                continue

            if len(diff_axes) > 1:
                reshape_from = axis_lengths
                reshape_to = [np.prod(diff_axis_lengths)] + \
                    axis_lengths[len(diff_axes)::]
            else:
                reshape_from = None
                reshape_to = slice_nodes[0].in_dims[0].shape
                if transpose_from:
                    reshape_to = [reshape_to[idx] for idx in transpose_to]

            act_slices, shapes, sorted_nodes = expand_slices(
                diff_slices, axis_lengths[len(diff_axes)::])

            first_slice = next(node for node in sorted_nodes if isinstance(node, StridedSliceNode))
            name_prefix = first_slice.name

            in_edge = G.in_edges(name_prefix)[0]
            in_node = in_edge.from_node
            in_idx = in_edge.from_idx

            if transpose_from:
                params = TransposeNode(
                    G.unique_name(name_prefix + '_tin'), transpose=transpose_to)
                G.add_edge(NNEdge(from_node=in_node,
                                  to_node=params, from_idx=in_idx))
                in_node = params
                in_idx = 0

            if reshape_from:
                params = ReshapeNode(
                    G.unique_name(name_prefix + '_reshape'),
                    old_shape=Dim.unnamed(reshape_from), shape=Dim.unnamed(reshape_to))
                G.add_edge(NNEdge(from_node=in_node,
                                  to_node=params, from_idx=in_idx))
                in_node = params
                in_idx = 0

            out_shapes = [reduce_first(shape, len(diff_axes)) for shape in shapes]
            axis = 0
            # act_slices, out_shapes, axis = SplitNode.get_splits(
            #     reshape_to, 0, splits=sizes)
            split_node = SplitNode(
                G.unique_name(name_prefix + '_split'), act_slices=act_slices, out_shapes=out_shapes, axis=axis)

            G.add_edge(NNEdge(from_node=in_node, from_idx=in_idx,
                              to_node=split_node))

            sub_names = []
            for idx, node in enumerate(sorted_nodes):
                if node == "__UNUSED__":
                    out_node = G.add_output(not_used=True)
                    G.add_edge(NNEdge(from_node=split_node, from_idx=idx, to_node=out_node))
                    continue
                sub_names.append(node.name)
                out_edges = G.out_edges(node.name)
                G.remove(node)
                for out_edge in out_edges:
                    params = split_node
                    out_idx = idx
                    if reshape_from:
                        from_node = params
                        params = ReshapeNode(
                            G.unique_name(name_prefix + f'_reshape{idx}'), shape=Dim.unnamed(shapes[idx]))
                        G.add_edge(NNEdge(from_node=from_node,
                                          to_node=params, from_idx=out_idx))
                        out_idx = 0
                    if transpose_from:
                        from_node = params
                        params = TransposeNode(
                            G.unique_name(name_prefix + f'_tout{idx}'), transpose=reverse_transpose(transpose_to))
                        G.add_edge(NNEdge(from_node=from_node,
                                          to_node=params, from_idx=out_idx))
                        out_idx = 0
                    if node.changes_shape:
                        from_node = params
                        params = ReshapeNode(
                            G.unique_name(name_prefix + f'_reshape{idx}'), shape=node.out_shape)
                        G.add_edge(NNEdge(from_node=from_node,
                                          to_node=params, from_idx=out_idx))
                        out_idx = 0

                    G.add_edge(NNEdge(from_node=params, to_node=out_edge.to_node,
                                      from_idx=out_idx, to_idx=out_edge.to_idx))

            LOG.info(
                'replaced slice nodes %s with split node %s',
                ",".join(sub_names), split_node.name)

            has_modified_graph = True

        return has_modified_graph
