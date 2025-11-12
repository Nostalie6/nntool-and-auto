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

import numpy as np

from nntool.graph.dim import Dim
from nntool.graph.manipulations.eliminate_transposes.transpose_helpers import (
    apply_transpose, reverse_transpose)
from nntool.graph.types import (BilinearResizerNode, ConstantInputNode,
                                NearestNeighborResizerNode, NNEdge,
                                ReshapeNode, TransposeNode)
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.onnx.common import logger

from ..backend_handler import BackendHandler
from ..handler import onnx_op, partial_support, ps_description


@onnx_op("Resize")
@partial_support(True)
@ps_description("""Only 'round_prefer_ceil' is supported as 'nearest_mode'
4D and 3D tensors with input in NCHW and NCF mode with the resize on H and W or F is
supported. The 'coordinate_transformation_mode' is 'half_pixel'. Only nearest and linear
modes are supported.""")
class Resize(ConstantMixin, BackendHandler):

    @classmethod
    def _common(cls, node, scales, sizes, nearest_mode='round_prefer_ceil', coord_transmode=None, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] if inp else None for inp in node.input]
        x = inputs[0]
        x_shape = x[2].shape

        if scales is not None:
            sizes = [int(shape * scale) if shape is not None else None
                     for shape, scale in zip(x_shape, scales)]
        else:
            sizes = [None if x_shape[idx] is None else dim
                    for idx, dim in enumerate(sizes)]
        
        if np.prod([sz for sz in sizes if sz is not None]) == 0:
            logger.warning(f'{valid_name} has null output shape')
            params = ConstantInputNode(valid_name, value=np.array([]))
            all_nodes[node.output[0]] = (params, 0, ProvisionalDim([]), x[3])
            return params

        pout_dims = ProvisionalDim(sizes)

        # strip unknown dimention from sizes for all reshape / transpose insertion
        if scales is not None:
            scales = [sc for sc, sz in zip(scales, sizes) if sz is not None]
        sizes = [sz for sz in sizes if sz is not None]
        x_shape = [dim for dim in x_shape if dim is not None]
        resized_axes = [in_sz != out_sz for in_sz, out_sz in zip(x_shape, sizes)]
        spatial_size = sum(1 if dim else 0 for dim in resized_axes)
        channel_size = sum(1 if not dim else 0 for dim in resized_axes)

        if spatial_size > 2:
            raise NotImplementedError(f"{valid_name} resize is on more than 2 spatial dimensions")

        trans_in = trans_out = reshape_in = reshape_out = None
        channel_axes = [idx for idx, is_resized in enumerate(resized_axes) if not is_resized]
        trans_channel_axes = list(range(channel_size))
        if set(channel_axes) != set(trans_channel_axes):
            # move all channel dimensions to start
            trans_in = channel_axes + [idx for idx, is_resized in enumerate(resized_axes) if is_resized]
            trans_out = reverse_transpose(trans_in)
            resized_axes = apply_transpose(resized_axes, trans_in)
            sizes = apply_transpose(sizes, trans_in)
            x_shape = apply_transpose(sizes, x_shape)
        first_spatial_axis = len(channel_axes)
        if channel_size > 1:
            # reduce channels to one dimension
            reshape_out = sizes.copy()
            x_shape = [int(np.prod(x_shape[:first_spatial_axis], initial=1))] + x_shape[first_spatial_axis:]
            sizes = [int(np.prod(sizes[:first_spatial_axis], initial=1))] + sizes[first_spatial_axis:]
            reshape_in = x_shape.copy()
        if spatial_size == 0:
            # resize does nothing
            all_nodes[node.output[0]] = x
            return x[0]
        elif spatial_size < 2:
            # add extra spatial axes to get to 2D
            add_dims = ([1] * (2 - spatial_size))
            if reshape_in:
                reshape_in = reshape_in[:1] + add_dims + reshape_in[1:]
            else:
                reshape_in = x_shape[:1] + add_dims + x_shape[1:]
            # if reshape is set it is good and expands channels as well
            if reshape_out is None:
                reshape_out = sizes.copy()
            sizes = sizes[:1] + add_dims + sizes[1:]
            if scales is None and coord_transmode == "half_pixel":
                # Need to define scales if coord_transmode is half_pixel
                scales = [sz / in_sz for sz, in_sz in zip(sizes, reshape_in)]

            scales = [1.0, scales[first_spatial_axis]] if scales is not None else None
        else:
            if scales is None and coord_transmode == "half_pixel":
                # Need to define scales if coord_transmode is half_pixel
                scales = [sz / in_sz for sz, in_sz in zip(sizes, reshape_in)]

            scales = [scales[first_spatial_axis], scales[first_spatial_axis+1]] if scales is not None else None

        params = x[0]
        in_idx = x[1]

        if trans_in:
            trans = TransposeNode(G.unique_name(f'{valid_name}_tin'), transpose=trans_in)
            G.add_edge(NNEdge(params, trans, from_idx=in_idx))
            params = trans
            in_idx = 0
        if reshape_in:
            reshape = ReshapeNode(G.unique_name(f'{valid_name}_rin'), old_shape=x_shape, shape=reshape_in)
            G.add_edge(NNEdge(params, reshape, from_idx=in_idx))
            params = reshape
            in_idx = 0

        mode = node.attrs.get('mode', 'nearest')
        if mode != 'nearest' and mode != 'linear':
            raise ValueError(f'{valid_name} - resize only supports nearest and linear modes not {mode}')

        if mode == "nearest" and nearest_mode != 'round_prefer_ceil':
            logger.warning(f'{valid_name} - only round_prefer_ceil is supported for nearest mode not {nearest_mode}')

        resizer_class = BilinearResizerNode if mode == 'linear' else NearestNeighborResizerNode

        # at this point sizes will be HWC
        resizer = resizer_class(
            valid_name,
            new_shape=tuple(sizes[1:]),
            spatial_axes=(1, 2),
            coordinate_transformation_mode=coord_transmode,
            scales=scales
            # in_dims_hint=[['c', 'h', 'w']],
            # out_dims_hint=[['c', 'h', 'w']]
        )

        G.add_edge(NNEdge(params, resizer, from_idx=in_idx))
        params = resizer
        in_idx = 0

        if reshape_out:
            reshape = ReshapeNode(G.unique_name(f'{valid_name}_rout'), old_shape=sizes, shape=reshape_out)
            G.add_edge(NNEdge(params, reshape, from_idx=in_idx))
            params = reshape
            sizes = reshape_out

        if trans_out:
            trans = TransposeNode(G.unique_name(f'{valid_name}_tout'), transpose=trans_out)
            G.add_edge(NNEdge(params, trans, from_idx=in_idx))
            params = trans

        all_nodes[node.output[0]] = (params, 0, pout_dims, x[3])
        return params

    @classmethod
    def version_10(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        scales = cls.get_constant(all_nodes[node.input[1]])
        return cls._common(node, scales, None, **kwargs)

    @classmethod
    def common_11_13(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        inputs = [all_nodes[inp] if inp else None for inp in node.input]
        x = inputs[0]
        x_shape = x[2].shape
        nearest_mode = node.attrs.get('nearest_mode', 'round_prefer_floor')
        coord_transmode = node.attrs.get(
            'coordinate_transformation_mode', 'half_pixel')
        if coord_transmode not in ['align_corners', 'half_pixel']:
            logger.warning(
                f'only "align_corners" and "half_pixel" are supported as coordinate_transformation_mode not {coord_transmode}')

        scales_inp = inputs[2]
        scales_shape = scales_inp[2].shape if scales_inp else None
        if scales_inp and len(scales_shape) > 0 and scales_shape[0] == len(x_shape):
            scales = cls.get_constant(inputs[2])
            return cls._common(node, scales, None, nearest_mode=nearest_mode, coord_transmode=coord_transmode, **kwargs)
        else:
            sizes_inp = inputs[3]
            sizes_shape = sizes_inp[2].shape if sizes_inp else None
            if not sizes_shape or len(sizes_shape) < 1 or sizes_shape[0] != len(x_shape):
                raise ValueError(
                    'neither sizes nor scales input is valid for reshape')
            sizes = cls.get_constant(sizes_inp)
            return cls._common(node, None, sizes, nearest_mode=nearest_mode, coord_transmode=coord_transmode, **kwargs)

    @classmethod
    def version_11(cls, node, **kwargs):
        return cls.common_11_13(node, **kwargs)

    @classmethod
    def version_13(cls, node, **kwargs):
        return cls.common_11_13(node, **kwargs)
