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

from nntool.graph.types import (BatchNormalizationNode, ConstantInputNode,
                                Conv2DBase, MatrixAddNode, MatrixDivNode,
                                MatrixMulNode, MatrixSubNode, NNEdge,
                                NNNodeRef, ReshapeNode, SqrtOpNode,
                                TransposeConv2DNode)
from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.common.handler_options import (HandlerOptions,
                                                    handler_option)
from nntool.importer.common.provisional_dim import ProvisionalDim

from ..backend_handler import BackendHandler
from ..handler import onnx_op


@handler_option(
    'fold_batchnorm',
    val_type=bool,
    default=True,
    desc="fold batch norm operations into filters where possible in ONNX graphs"
)
@onnx_op("BatchNormalization")
class BatchNormalization(ConstantMixin, BackendHandler, HandlerOptions):
    @classmethod
    def find_conv(cls, G, prev_node):
        if isinstance(prev_node, Conv2DBase):
            return prev_node, False
        if isinstance(prev_node, ReshapeNode):
            in_edges = G.in_edges(prev_node.name)
            if len(in_edges) == 1 and isinstance(in_edges[0].from_node, Conv2DBase):
                return in_edges[0].from_node, len(prev_node.old_shape) - 1 == len(prev_node.shape)
        return None, False

    @classmethod
    def _as_discrete(cls, node, epsilon, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] for inp in node.input]
        x = inputs[0]
        x_shape = x[2].shape
        x_rank = len(x[2].shape)

        scale = inputs[1]
        bias = inputs[2]
        input_mean = inputs[3]
        input_var = inputs[4]

        ref_input = NNNodeRef(G, x[0], x[1])

        # check if argumemt shapes need to be adjusted to broadcast on channel
        if x_rank > 1 and x_shape[1] > 1:
            if x_shape[0] is None:
                var_reshape = (x_shape[1],) + ((1,) * (x_rank - 2))
            else:
                var_reshape = (1, x_shape[1]) + ((1,) * (x_rank - 2))
        else:
            var_reshape = None

        ref_input_mean = NNNodeRef(G, input_mean[0], input_mean[1])
        ref_input_var = NNNodeRef(G, input_var[0], input_var[1])

        if var_reshape:
            ref_input_mean = ReshapeNode(
                G.unique_name(f"{valid_name}_mean_broad"),
                shape=var_reshape)(ref_input_mean)
            ref_input_var = ReshapeNode(
                G.unique_name(f"{valid_name}_var_broad"),
                shape=var_reshape)(ref_input_var)

        normed_input = MatrixSubNode(G.unique_name(f"{valid_name}_norm"))(ref_input, ref_input_mean)
        if np.all(epsilon != 0):
            ref_input_var = MatrixAddNode(G.unique_name(f"{valid_name}_varnz"))(
                ref_input_var,
                ConstantInputNode(G.unique_name(f"{valid_name}_eps"), value=np.atleast_1d(epsilon)))

        std_dev = SqrtOpNode(G.unique_name(f"{valid_name}_std"))(ref_input_var)
        bn_output = MatrixDivNode(G.unique_name(f"{valid_name}_div"))(normed_input, std_dev)

        if (not cls.is_constant(scale)) or not np.all(cls.get_constant(scale) == 1.0):
            ref_scale = NNNodeRef(G, scale[0], scale[1])
            if var_reshape:
                ref_scale = ReshapeNode(
                    G.unique_name(f"{valid_name}_scale_broad"),
                    shape=var_reshape)(ref_scale)
            bn_output = MatrixMulNode(G.unique_name(f"{valid_name}_scale"))(bn_output, ref_scale)

        if (not cls.is_constant(bias)) or not np.all(cls.get_constant(bias) == 0.0):
            ref_bias = NNNodeRef(G, bias[0], bias[1])
            if var_reshape:
                ref_bias = ReshapeNode(
                    G.unique_name(f"{valid_name}_bias_broad"),
                    shape=var_reshape)(ref_bias)
            bn_output = MatrixAddNode(G.unique_name(f"{valid_name}_bias"))(bn_output, ref_bias)

        all_nodes[node.output[0]] = (bn_output.node, bn_output.idx, deepcopy(x[2]), None)
        return bn_output.node


    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] for inp in node.input]
        fold_batchnorm = kwargs['opts'].get('fold_batchnorm', True)

        momentum = node.attrs.get("momentum", 0.9)
        epsilon = node.attrs.get("epsilon", 0.9)

        if any(not cls.is_constant(inputs[idx]) for idx in range(1, 4)):
            return cls._as_discrete(node, epsilon, **kwargs)

        x = inputs[0]
        x_shape = x[2].shape
        x_rank = len(x_shape)

        bn_scale = cls.get_constant(inputs[1])
        bn_bias = cls.get_constant(inputs[2])

        running_mean = cls.get_constant(inputs[3])
        running_variance = cls.get_constant(inputs[4])

        # from version 7, force to use test mode
        if cls.SINCE_VERSION >= 7 or node.attrs.get("is_test", 0):
            spatial = None
        else:
            spatial = node.attrs.get("spatial", 1) == 1

        conv, is_1d = cls.find_conv(G, x[0])
        if x_rank <= 4 and fold_batchnorm and conv and conv.filter_dim.out_c == x_shape[1]:
            if (is_1d and x_rank != 3) or (not is_1d and x_rank != 4):
                raise ValueError(
                    f'unable to fold batch normalization at {valid_name} rank is {x_rank}')
            conv_in_edges = G.indexed_in_edges(conv.name)
            weights_node = conv_in_edges[1].from_node
            biases_node = conv_in_edges[2].from_node
            weights = weights_node.value.copy()
            if isinstance(conv, TransposeConv2DNode):
                # transposed conv has a different w order (in_c,out_c,h,w)
                weights = weights.transpose((1,0,2,3))
            assert conv.has_bias, "convolution should always have bias even if zero"
            # fold batch norm into conv weights and biases
            err_state = np.geterr()
            np.seterr(divide="warn", under="warn")
            if weights_node.qtype:
                weights_node.qtype.scale *= (bn_scale / np.sqrt(epsilon + running_variance))
            else:
                w_conv = weights.copy().reshape(weights.shape[0], -1)
                w_bn = np.diag(bn_scale / np.sqrt(epsilon + running_variance))
                w_conv = np.matmul(w_bn, w_conv).reshape(weights.shape)
                if isinstance(conv, TransposeConv2DNode):
                    w_conv = w_conv.transpose((1,0,2,3))
                weights_node.value = w_conv
            np.seterr(**err_state)
            biases = biases_node.dqvalue
            err_set = np.geterr()
            np.seterr(under='ignore') # this will mean 0 for very small values of adjustment
            # keep biases floating point even if there is qtype
            b_bn = bn_bias + ((biases - running_mean) *
                              bn_scale / np.sqrt(running_variance + epsilon))
            np.seterr(**err_set)
            if biases_node.qtype:
                biases_node.value = biases_node.qtype.quantize(b_bn)
            else:
                biases_node.value = b_bn
            all_nodes[node.output[0]] = x
        else:
            # If batch shape is present then reshape this out
            if x_shape[0] is not None:
                real_shape = cls._get_real_dim(x_shape)
                reshape = ReshapeNode(
                    G.unique_name(f'{valid_name}_batch'),
                    old_shape=cls._get_real_dim(x_shape),
                    shape=real_shape[1:])
                G.add_edge(NNEdge(from_node=x[0], from_idx=x[1],
                                to_node=reshape))
                x = (reshape, 0, ProvisionalDim([None] + list(x_shape[1:])))

            params = BatchNormalizationNode(
                valid_name, scale=bn_scale, bias=bn_bias,
                running_mean=running_mean,
                running_variance=running_variance, spatial=spatial,
                momentum=momentum, epsilon=epsilon,
                axis=0)
            G.add_edge(
                NNEdge(from_node=x[0], to_node=params, from_idx=x[1], to_idx=0))
            all_nodes[node.output[0]] = (params, 0, deepcopy(x[2]), None)
            return params

    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_6(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_7(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_9(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_14(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_15(cls, node, **kwargs):
        return cls._common(node, **kwargs)
