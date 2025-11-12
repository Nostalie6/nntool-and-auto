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
from math import ceil

import numpy as np
from nntool.graph.dim import Conv2DFilterDim, DilationDim, Dim, Dim2D, PadDim, StrideDim
from nntool.graph.types import ConstantInputNode, TransposeConv2DNode, ReshapeNode
from nntool.graph.types.base import NNEdge
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.onnx.common import logger

from .pad_mixin import PadMixin
from ..backend_handler import BackendHandler
from ..handler import onnx_op

def expand_dim(shape, length, val):
    if shape is None:
        return None
    return ([val] * length) + list(shape)

@onnx_op("ConvTranspose")
class ConvTranspose(PadMixin, BackendHandler, ConstantMixin):
    ONNX_TRANSFILTER_ORDER = ['in_c', 'out_c', 'h', 'w']

    @classmethod
    def calc_shapes(cls, node, spatial_size, input_size, kernel_shape):
        padding = node.attrs.get('pads', None)
        auto_pad = node.attrs.get('auto_pad', 'NOTSET')
        output_shape = expand_dim(node.attrs.get('output_shape', None), 2 - spatial_size, 1)
        output_padding = Dim2D(*expand_dim(node.attrs.get('output_padding', [0] * spatial_size), 2 - spatial_size, 0))
        dilations = DilationDim(*expand_dim(node.attrs.get('dilations', [1] * spatial_size), 2 - spatial_size, 1))
        strides = StrideDim(*expand_dim(node.attrs.get('strides', [1] * spatial_size), 2 - spatial_size, 1))
        if output_shape:
            total_padding = strides * (input_size - 1) + output_padding + ((kernel_shape - 1) * dilations + 1) - output_shape
            if auto_pad == 'SAME_UPPER':
                pad_start = total_padding // 2
                pad_end = total_padding - pad_start
            else:
                pad_end = total_padding // 2
                pad_start = total_padding - pad_end
            padding = PadDim(pad_start.h, pad_end.h, pad_start.w, pad_end.w)
        elif auto_pad == 'NOTSET' and padding:
            assert padding, 'pads not set and auto_pad is NOTSET'
            padding = PadDim(*cls.mix_pads(padding))
        elif auto_pad == 'VALID' or auto_pad == 'NOTSET':
            padding = PadDim.valid()
        return padding, dilations, strides, output_padding

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] for inp in node.input]
        # input N x C x H x W
        x = inputs[0]
        x_rank = len(x[2].shape)
        x_shape = x[2].shape

        batch = x_shape[0]
        in_c = x_shape[1]
        spatial_shape = x_shape[2::]

        # 4 cases:
        # Batch is None
        # - No reshapes on input or output
        # - Prov dim includes none
        # Batch is 1 and Channel is None
        #   - No reshapes on input or output
        # Batch is 1 and channel is not None
        # - Prov dim includes 1
        # - Reshape on input and output to insert batch
        # Batch is > 1
        # Leave batch in with batched conv
        if batch is not None:
            if batch > 1:
                orig_input_shape = x_shape.copy()
                # support for multi batch is very limited
                has_batch = True
                logger.warning(
                    f"{valid_name} has a non 1 batch dimension of {batch} -"
                    " this is not supported by nntool or autotiler kernels but may be eliminated")
            else:
                # if the batch is specified but is 1 then the input will be reshaped
                # and the output will have the batch dim set as unknown.
                batch = 1

                if in_c is None:
                    in_c = 1
                    orig_input_shape = [x_shape[1], x_shape[0]] + list(x_shape[2:])
                    has_batch = False
                else:
                    orig_input_shape = x_shape.copy()
                    has_batch = True
        else:
            orig_input_shape = x_shape.copy()
            batch = None
            has_batch = False

        real_in_shape = ProvisionalDim(orig_input_shape).known_shape

        conv_shape = x_shape

        spatial_size = len(spatial_shape)

        if spatial_size == 0:
            spatial_size = 1
        assert spatial_size == 2 or spatial_size == 1, "only 1D and 2D convolutions supported"

        # M x C/group x kH x kW
        weights_node = inputs[1][0]
        if weights_node in G.nodes():
            weights_node = deepcopy(weights_node)
        new_name = f'{valid_name}_weights'
        cls.move_stat(inputs[1], new_name, **kwargs)
        weights_node.name = new_name
        # invert the order of H, W to apply a standard conv
        if spatial_size == 1:
            weights_node.value = weights_node.value[:, :, ::-1]
        elif spatial_size == 2:
            weights_node.value = weights_node.value[:, :, ::-1, ::-1]
        else:
            raise ValueError("You should never be here")
        weights = cls.get_constant(inputs[1])
        out_c = weights.shape[1]
        group = node.attrs.get("group", 1)

        # filt_out_c = ceil(out_c / group)
        filt_out_c = out_c
        if in_c != weights.shape[0]:
            raise ValueError(f'node {valid_name} has incorrect input channel '
                             f'dimension {in_c} expecting {weights.shape[0]}')
        if spatial_size == 1:
            filt_w = weights.shape[-1]
            filt_h = 1
            # create a new constant node since we are changing the shape
            weights = np.reshape(weights, (in_c, filt_out_c, filt_h, filt_w))
            weights_node = ConstantInputNode(
                f'{valid_name}_weights',
                value=weights,
                dims=Dim.unnamed(weights.shape)
            )
            cls.record_constant_qrec(inputs[1], weights_node, **kwargs)
        else:
            filt_h = weights.shape[-2]
            filt_w = weights.shape[-1]

        h = 1 if spatial_size == 1 else (conv_shape[-2] if conv_shape[-2] is not None else 1)
        w = conv_shape[-1] if conv_shape[-1] is not None else 1

        filt_dim = Conv2DFilterDim(filt_h, filt_w,
                                   filt_out_c, in_c=in_c)
        filt_dim = filt_dim.impose_order(cls.ONNX_TRANSFILTER_ORDER)

        if len(inputs) > 2:
            biases_node = inputs[2][0]
            biases = cls.get_constant(inputs[2])
        else:
            biases = np.zeros([out_c * group], dtype=np.float32)
            biases_node = ConstantInputNode(
                f'{valid_name}_biases', value=biases,
                dims=Dim.unnamed(biases.shape)
            )

        if batch and batch > 1:
            in_hint = ['n', 'c', 'h', 'w']
            out_hint = ['n', 'c', 'h', 'w']
            in_dim = Dim.named_ordered(n=batch, c=in_c, h=h, w=w)
            ker_in_order = [
                ['n', 'c', 'h', 'w'],
                ['out_c', 'in_c', 'h', 'w'],
                ['out_c']]
            ker_out_order = [['n', 'c', 'h', 'w']]
        else:
            in_hint = ['c', 'h', 'w']
            out_hint = ['c', 'h', 'w']
            in_dim = Dim.named_ordered(c=in_c, h=h, w=w)
            ker_in_order = [
                ['c', 'h', 'w'],
                ['out_c', 'in_c', 'h', 'w'],
                ['out_c']]
            ker_out_order = [['c', 'h', 'w']]

        padding, dilations, strides, output_padding = cls.calc_shapes(node, spatial_size, Dim2D(h, w), Dim2D(filt_h, filt_w))
        assert padding.t <= (filt_dim.h - 1), "Cannot have negative pad border in transposed conv"
        assert padding.b <= (filt_dim.h + output_padding.h - 1), "Cannot have negative pad border in transposed conv"
        assert padding.l <= (filt_dim.w - 1), "Cannot have negative pad border in transposed conv"
        assert padding.r <= (filt_dim.w + output_padding.w - 1), "Cannot have negative pad border in transposed conv"

        params = TransposeConv2DNode(
            valid_name,
            filter_dim=filt_dim,
            stride=strides,
            dilation=dilations,
            groups=group,
            filt_in_c_per_group=in_c // group,
            filt_out_c_per_group=None,
            padding=padding,
            has_bias=True,
            ker_in_order=ker_in_order,
            ker_out_order=ker_out_order,
            in_dims_hint=[in_hint, cls.ONNX_TRANSFILTER_ORDER, ['c']],
            out_dims_hint=[out_hint],
            batch=batch if batch and batch > 1 else None,
            output_padding=output_padding
        )

        if batch and batch > 1:
            in_dim = Dim.named_ordered(n=batch, c=in_c, h=h, w=w)
        else:
            in_dim = Dim.named_ordered(c=in_c, h=h, w=w)
        w_dim = Dim.named_ordered(
            out_c=filt_out_c, in_c=in_c, h=filt_h, w=filt_w)
        b_dim = Dim.named_ordered(c=out_c*group)
        out_dims = params.get_output_size([in_dim, w_dim, b_dim])
        G.add_edge(NNEdge(from_node=weights_node,
                          to_node=params, from_idx=0, to_idx=1))
        G.add_edge(NNEdge(from_node=biases_node,
                          to_node=params, from_idx=0, to_idx=2))
        if conv_shape != real_in_shape:
            # insert reshape from [xx,None,xx,xx] -> [None, xx, xx, xx]
            rbatch_params = ReshapeNode(G.unique_name(f'{valid_name}_reshape_batchdim'),
                                          old_shape=Dim.unnamed(conv_shape),
                                          shape=Dim.unnamed(real_in_shape))
            G.add_edge(
                NNEdge(from_node=x[0], to_node=rbatch_params, from_idx=x[1], to_idx=0))
            prev_node = rbatch_params
            prev_idx = 0
        elif batch == 1:
            # insert reshape 
            # --> [1, C, H, W] -> [C, H, W]
            # -->    [1, C, W] ->    [C, W]
            rbatch_params = ReshapeNode(
                G.unique_name(f'{valid_name}_reshape_batchdim'),
                old_shape=Dim.unnamed(conv_shape),
                shape=Dim.unnamed(conv_shape[1:])
            )
            G.add_edge(
                NNEdge(from_node=x[0], to_node=rbatch_params, from_idx=x[1], to_idx=0))
            prev_node = rbatch_params
            prev_idx = 0
        else:
            # [None, C, H, W] or [None, C, W] or [N, C, H, W] or [N, C, W]
            prev_node = x[0]
            prev_idx = x[1]

        # here real_in_shape is always without batch or with None
        # e.g.: [B, C, H, W] - [B, C, W] - [C, H, W] - [C, W] (B can be None or N>1)
        # we need to add H dim in case 
        if spatial_size == 1:
            # batch has been removed if 1 already with a reshape
            batch_dimin = [] if batch is None or batch == 1 else [batch]
            oned_in_shape = batch_dimin + [in_c, w]
            twod_in_shape = batch_dimin + [in_c, 1, w]
            # put back the batch dim also if it's 1
            batch_dimout = [] if batch is None else [batch]
            oned_out_shape = batch_dimout + [out_dims[0].c, out_dims[0].w]
            r1_params = ReshapeNode(
                f'{valid_name}_reshape2d',
                old_shape=Dim.unnamed(oned_in_shape),
                shape=Dim.unnamed(twod_in_shape)
            )
            r2_params = ReshapeNode(
                f'{valid_name}_reshape1d',
                old_shape=out_dims[0],
                shape=Dim.unnamed(oned_out_shape)
            )
            G.add_edge(NNEdge(
                from_node=prev_node,
                to_node=r1_params,
                from_idx=prev_idx,
                to_idx=0
            ))
            G.add_edge(NNEdge(
                from_node=r1_params,
                to_node=params,
                from_idx=0,
                to_idx=0
            ))
            G.add_edge(NNEdge(
                from_node=params,
                to_node=r2_params,
                from_idx=0,
                to_idx=0
            ))
            # put the unknown batch dimension back in if it was None
            p_oned_out_shape = [None] + oned_out_shape if batch is None else oned_out_shape
            pout_dims = ProvisionalDim(p_oned_out_shape)
            all_nodes[node.output[0]] = (r2_params, 0, pout_dims, None)
            return r2_params
        else:
            if batch is None or batch == 1:
                pout_dims = ProvisionalDim([None] + out_dims[0].shape)
            else:
                pout_dims = ProvisionalDim(out_dims[0].shape)
            G.add_edge(
                NNEdge(from_node=prev_node, to_node=params, from_idx=prev_idx, to_idx=0))
            all_nodes[node.output[0]] = (params, 0, pout_dims, None)
            return params


    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_11(cls, node, **kwargs):
        return cls._common(node, **kwargs)
