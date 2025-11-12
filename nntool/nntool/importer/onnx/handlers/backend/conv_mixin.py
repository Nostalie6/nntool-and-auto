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
import numpy as np
from nntool.graph.dim import Conv2DFilterDim, DilationDim, Dim, StrideDim
from nntool.graph.types import (ConstantInputNode, Conv2DNode, NNEdge,
                                ReshapeNode)
from nntool.importer.common.broadcast_mixin import BroadcastMixin
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.onnx.common import logger
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType

from ..handler import partial_support, ps_description
from .pad_mixin import PadMixin


@partial_support(True)
@ps_description("Supports only 1D and 2D convolutions. Supports only constant weights.")
class ConvMixin(BroadcastMixin, PadMixin, ConstantMixin):
    ONNX_FILTER_ORDER = ['out_c', 'in_c', 'h', 'w']

    @classmethod
    def conv(cls, node, quantized=False, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] for inp in node.input]
        # input N x C x H x W
        x = inputs[0]
        x_shape = x[2].shape

        if x_shape[0] is not None:
            if x_shape[0] > 1:
                # support for multi batch is very limited
                batch = x_shape[0]
                has_batch = True
                logger.warning(
                    f"{valid_name} has a non 1 batch dimension of {batch} -"
                    " this is not supported by nntool or autotiler kernels but may be eliminated")
            else:
                # if the batch is specified but is 1 then the input will be reshaped
                # and the output will have the batch dim set as unknown.
                batch = None
                if x_shape[1] is None:
                    x_shape = [x_shape[1], x_shape[0]] + list(x_shape[2:])
                    has_batch = False
                else:
                    x_shape = [None] + list(x_shape[1:])
                    has_batch = True
        else:
            batch = None
            has_batch = False

        real_input_shape = ProvisionalDim(x_shape).known_shape
        spatial_size = len(x_shape) - 2

        if spatial_size == 0:
            spatial_size = 1

        if spatial_size != 2 and spatial_size != 1:
            raise ValueError(
                f"{node.name} only 1D and 2D convolutions supported, spatial size \
                computed as {spatial_size} (input_shape: {x_shape})")

        # Input error checking
        undefined = []
        if x_shape[1] is None:
            undefined.append(
                f"input channel size of filter {valid_name} must be defined.")

        if not all(dim is not None for dim in x_shape[-spatial_size:]):
            undefined.append(
                f"input spatial size {x_shape} of filter {valid_name} must be defined.")
        if undefined:
            raise ValueError(
                f"{' '.join(undefined)}. You may need to override input dimensions.")

        # M x C/group x kH x kW
        weights_idx = 3 if quantized else 1
        weights_node = inputs[weights_idx][0]
        if weights_node in G.nodes():
            weights_node = deepcopy(weights_node)
        new_name = f'{valid_name}_weights'
        cls.move_stat(inputs[weights_idx], new_name, **kwargs)
        weights_node.name = new_name
        weights = cls.get_constant(inputs[weights_idx])
        kernel_shape = node.attrs.get('kernel_shape', weights.shape[2:])
        kernel_rank = len(kernel_shape)
        # cope with 1D weights and 2D input
        if kernel_rank < spatial_size:
            weights = weights.reshape(list(weights.shape[:2]) + ([1] * (spatial_size - kernel_rank)) + list(kernel_shape))
        out_c = weights.shape[0]
        group = node.attrs.get("group", 1)
        in_c = x_shape[1]
        filt_in_c = in_c // group
        if in_c != weights.shape[1] * group:
            raise ValueError(f'node {valid_name} has incorrect input channel '
                             f'dimension {in_c} expecting {weights.shape[1] * group}')
        if spatial_size == 1:
            filt_w = weights.shape[-1]
            filt_h = h = 1
            w = x_shape[-1]
            # create a new constant node since we are changing the shape
            weights = np.reshape(weights, (out_c, filt_in_c, filt_h, filt_w))
            weights_node = ConstantInputNode(
                G.unique_name(f'{valid_name}_weights'),
                value=weights,
                qtype=weights_node.qtype,
                dims=Dim.unnamed(
                    weights.shape))
            cls.record_constant_qrec(inputs[1], weights_node, **kwargs)
        else:
            filt_h = weights.shape[-2]
            filt_w = weights.shape[-1]
            h = x_shape[-2]
            w = x_shape[-1]

        conv_in_shape = (in_c, h, w)

        # h = 1 if spatial_size == 1 else (
        #     x_shape[-2] if x_shape[-2] is not None else 1)
        # w = x_shape[-1] if x_shape[-1] is not None else 1

        filt_dim = Conv2DFilterDim(filt_h, filt_w,
                                   out_c, in_c=filt_in_c)
        filt_dim = filt_dim.impose_order(cls.ONNX_FILTER_ORDER)

        biases_idx = 8 if quantized else 2
        if len(inputs) > biases_idx:
            biases_node = inputs[biases_idx][0]
            biases = cls.get_constant(inputs[biases_idx])
        else:
            biases = np.zeros([out_c], dtype=np.float32)
            biases_node = ConstantInputNode(G.unique_name(f'{valid_name}_biases'), value=biases,
                                            dims=Dim.unnamed(
                                                biases.shape))

        dilations = cls.pad_start_with(node.attrs.get("dilations", []), [1], 2)
        strides = cls.pad_start_with(node.attrs.get("strides", []), [1], 2)
        pad_dim = cls.calc_pad_dim(node)

        if batch:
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
        params = Conv2DNode(
            valid_name,
            filter_dim=filt_dim,
            stride=StrideDim(strides[0], strides[1]),
            dilation=DilationDim(dilations[0], dilations[1]),
            batch=batch,
            groups=group,
            filt_in_c_per_group=None,
            filt_out_c_per_group=out_c // group,
            padding=pad_dim,
            ker_in_order=ker_in_order,
            ker_out_order=ker_out_order,
            has_bias=True,
            in_dims_hint=[in_hint, cls.ONNX_FILTER_ORDER, ['c']],
            out_dims_hint=[out_hint]
        )

        params.meta['onnx_outputs'] = tuple(node.output)

        if quantized:
            qrecs = kwargs['qrecs']
            x_zp = cls.get_constant(inputs[2])
            x_scale = cls.get_constant(inputs[1])
            x_qtype = QType(dtype=x_zp.dtype, scale=x_scale, zero_point=x_zp)
            w_zp = cls.get_constant(inputs[5])
            w_scale = cls.get_constant(inputs[4])
            quantized_dimension = 0 if len(w_scale) > 1 else None
            weights_node.qtype = w_qtype = QType(
                dtype=w_zp.dtype, scale=w_scale,
                zero_point=w_zp, quantized_dimension=quantized_dimension)
            o_zp = cls.get_constant(inputs[7])
            o_scale = cls.get_constant(inputs[6])
            o_qtype = QType(dtype=o_zp.dtype, scale=o_scale, zero_point=o_zp)
            biases_node.qtype = b_qtype = QType(
                dtype=biases.dtype, scale=w_scale*x_scale, quantized_dimension=quantized_dimension)
            qrecs[params.name] = QRec.scaled(
                in_qs=[x_qtype, w_qtype, b_qtype],
                out_qs=[o_qtype],
            )
        else:
            o_qtype = None

        w_dim = Dim.named_ordered(
            out_c=out_c, in_c=filt_in_c, h=filt_h, w=filt_w)
        b_dim = Dim.named_ordered(c=out_c)
        out_dims = params.get_output_size([in_dim, w_dim, b_dim])
        G.add_edge(NNEdge(from_node=weights_node,
                          to_node=params, from_idx=0, to_idx=1))
        G.add_edge(NNEdge(from_node=biases_node,
                          to_node=params, from_idx=0, to_idx=2))

        # check if input needs a reshape
        if conv_in_shape != real_input_shape:
            # if batch is present add it back
            if batch is not None:
                conv_in_shape = (batch,) + conv_in_shape
            if np.prod(real_input_shape) != np.prod(conv_in_shape):
                raise ValueError(
                    f'shape inference issue {valid_name} filter indicates {conv_in_shape} but has an input of {real_input_shape}')
            r1_params = ReshapeNode(f'{valid_name}_reshape_in',
                                    old_shape=Dim.unnamed(real_input_shape),
                                    shape=Dim.unnamed(conv_in_shape))
            G.add_edge(
                NNEdge(from_node=x[0], to_node=r1_params, from_idx=x[1], to_idx=0))
            G.add_edge(
                NNEdge(from_node=r1_params, to_node=params, from_idx=0, to_idx=0))
        else:
            G.add_edge(
                NNEdge(from_node=x[0], to_node=params, from_idx=x[1], to_idx=0))

        # check if output needs a reshape
        if spatial_size == 1:
            if batch is not None:
                oned_out_shape = [batch, out_dims[0].c, out_dims[0].w]
                pout_dims = ProvisionalDim(oned_out_shape)
            else:
                oned_out_shape = [out_dims[0].c, out_dims[0].w]
                pout_dims = ProvisionalDim([None] + oned_out_shape)

            r2_params = ReshapeNode(f'{valid_name}_reshape_out',
                                    old_shape=out_dims[0],
                                    shape=Dim.unnamed(oned_out_shape))
            G.add_edge(NNEdge(from_node=params,
                              to_node=r2_params, from_idx=0, to_idx=0))
            params = r2_params
        else:
            if batch is None or batch == 1:
                pout_dims = ProvisionalDim([None] + out_dims[0].shape)
            else:
                pout_dims = ProvisionalDim(out_dims[0].shape)

        all_nodes[node.output[0]] = (params, 0, pout_dims, o_qtype)
        return params
