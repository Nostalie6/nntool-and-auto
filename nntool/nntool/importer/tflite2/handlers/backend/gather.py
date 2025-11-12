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

from typing import Sequence

import numpy as np

from nntool.graph.types import (ConcatNode, ConstantInputNode, GatherNode,
                                NNEdge, ReshapeNode, StridedSliceNode)
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.tflite2.common import LOG, TFLiteImportException
from nntool.importer.tflite2.common.tflite_node import TFLiteNode
from nntool.importer.tflite2.tflite_schema_head.GatherOptions import \
    GatherOptions

from ..backend_handler import BackendHandler
from ..handler import partial_support, ps_description, tflite_op


def sequence_to_slices_int(seq: Sequence, cur_slice: Sequence=None):
    """ Converts sequence of gather elements to strided slices. The sequence can
    be > 1D """
    all_slices = []
    for elem in seq:
        try:
            elem = int(elem)
        except TypeError:
            sub_sequences, cur_slice = sequence_to_slices_int(elem, cur_slice=cur_slice)
            all_slices.extend(sub_sequences)
            continue
        if cur_slice is None:
            cur_slice = [elem, elem + 1, 1]
        elif cur_slice[2] == 1:
            if elem == cur_slice[1]:
                cur_slice[1] = elem + 1
                continue
            step = elem - cur_slice[0]
            if step < 0:
                cur_slice[1] = elem - 1
                cur_slice[2] = step
            elif step > 0:
                cur_slice[1] = elem + 1
                cur_slice[2] = step
            else:
                all_slices.append(tuple(cur_slice))
                cur_slice = [elem, elem + 1, 1]
        elif cur_slice[2] < 0 and elem == cur_slice[1] + cur_slice[2] + 1:
            cur_slice[1] = elem - 1
        elif cur_slice[2] > 0 and elem == cur_slice[1] + cur_slice[2] - 1:
            cur_slice[1] = elem + 1
        else:
            all_slices.append(tuple(cur_slice))
            cur_slice = [elem, elem + 1, 1]
    return all_slices, cur_slice

def sequence_to_slices(seq: Sequence):
    all_slices, cur_slice = sequence_to_slices_int(seq)
    if cur_slice:
        all_slices.append(tuple(cur_slice))
    return all_slices

def gather_result_shape(p_shape, i_shape, axis=0):
    return p_shape[:axis] + i_shape + p_shape[axis+1:]

@tflite_op("GATHER")
@partial_support(True)
@ps_description('Gather is supported on constants and is folded to a constant value. Some 1D gather paterns are converted to slices or splits.')
class Gather(BackendHandler):

    @classmethod
    def _common(cls, node: TFLiteNode, **kwargs):
        node_opts = node.get_options(GatherOptions)
        G = kwargs['G']
        opts = kwargs['opts']
        all_nodes = kwargs['all_nodes']

        inputs = [all_nodes[t] for t in node.input]
        x = inputs[0]
        x_shape = x[2].shape
        indices = np.atleast_1d(cls._verify_constant(inputs[1]))
        axis = node_opts.Axis()
        if axis < 0:
            axis += len(x_shape)

        if cls._is_constant(x):
            inp = cls._get_constant(x)
            inp = np.take(inp, indices, axis=axis)
            pout_shape = inp.shape
            LOG.info("reducing %s to a constant", node.name)
            params = ConstantInputNode(
                node.name, value=inp, dims=pout_shape)
            pout_shape = ProvisionalDim(pout_shape)
        else:
            slices = sequence_to_slices(indices)
            if len(slices) == 1 and slices[0][2] == 1:
                sl_len = slices[0][1] - slices[0][0]
                if (sl_len == x_shape[axis]) or (sl_len == 1 and x_shape[axis] is None):
                    all_nodes[node.output[0]] = x
                    return None

            if x_shape[axis] is None:
                raise TFLiteImportException(
                    f'GATHER {node.name} - gather > 1 on unknown axis not supported')

            pout_shape = ProvisionalDim(gather_result_shape(x_shape, list(indices.shape), axis))

            if len(slices) > 10:
                indices[indices<0] += x_shape[axis]
                axis -= sum(1 for idx, dim in enumerate(x_shape) if dim is None and idx < axis)
                params = GatherNode(node.name, axis=axis, indices=indices)
            else:
                # expand slices with other defined axes
                slices = [
                    tuple(
                        [(0, dim, 1) for dim in x_shape[:axis] if dim is not None] +
                        [sl] +
                        [(0, dim, 1) for dim in x_shape[axis+1:] if dim is not None]
                    )
                    for sl in slices
                ]
                shapes = [
                    tuple([1 + (sl[1] - 1 - sl[0])//sl[2] for sl in full_slice]) for full_slice in slices
                ]

                slice_nodes = []
                for idx, (sl, shape) in enumerate(zip(slices, shapes)):
                    params = StridedSliceNode(
                        G.unique_name(f'{node.name}_slice_{idx}'),
                        act_slice=sl,
                        out_shape=shape)
                    slice_nodes.append(params)
                    G.add_edge(NNEdge(from_node=x[0], from_idx=x[1], to_node=params))

                if len(slice_nodes) > 1:
                    params = ConcatNode(f'{node.name}_concat', axis=axis)
                    for idx, sl_node in enumerate(slice_nodes):
                        G.add_edge(NNEdge(from_node=sl_node, to_node=params, to_idx=idx))

                if len(indices.shape) > 1:
                    reshape = ReshapeNode(
                        f'{node.name}_concat',
                        shape=pout_shape.known_shape)
                    G.add_edge(NNEdge(from_node=params, to_node=reshape))
                    params = reshape

        if opts.get('load_quantization'):
            G.quantization[params.name] = cls.load_tf_quantization(
                node.input, node.output)
        all_nodes[node.output[0]] = (params, 0, pout_shape)
        return params

    @classmethod
    def version_1(cls, node: TFLiteNode, **kwargs):
        return cls._common(node, **kwargs)
