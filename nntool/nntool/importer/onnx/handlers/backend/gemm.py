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

from nntool.graph.dim import Dim, FcFilterDim
from nntool.graph.types import (ConstantInputNode, LinearNode, NNEdge,
                                TransposeNode)
from nntool.graph.types.tensor_arithmetic import MatMulTransposedNode, MatrixAddNode
from nntool.graph.types.tensor_shape import ReshapeNode
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.onnx.common import logger
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType

from ..backend_handler import BackendHandler
from ..handler import onnx_op, partial_support, ps_description, domain
from .promote_linear_mixin import PromoteLinearMixin


def transpose_last2(dim: tuple):
    dim = tuple(dim)
    return dim[:-2] + (dim[-1], dim[-2])


def real_shape(shape):
    return tuple(dim for dim in shape if dim is not None)


class GemmMixin(PromoteLinearMixin):

    @classmethod
    def _import_as_matmul(cls, node, inputs, x, y, real_x_shape, real_y_shape, trans_a, trans_b, beta, quantized=False, **kwargs):
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        all_nodes = kwargs['all_nodes']

        if quantized:
            qrecs = kwargs['qrecs']
            x_zp = cls.get_constant(inputs[2])
            x_scale = cls.get_constant(inputs[1])
            if len(x_scale) > 1:
                raise NotImplementedError('QMatMul scales must be scalar')
            x_qtype = QType(dtype=x_zp.dtype, scale=x_scale, zero_point=x_zp)
            y_zp = cls.get_constant(inputs[5])
            y_scale = cls.get_constant(inputs[4])
            if len(y_scale) > 1:
                raise NotImplementedError('QMatMul scales must be scalar')
            y_qtype = QType(
                dtype=y_zp.dtype, scale=y_scale,
                zero_point=y_zp)
            biases = cls.get_constant(inputs[6])
            o_zp = cls.get_constant(inputs[8])
            o_scale = cls.get_constant(inputs[7])
            o_qtype = QType(dtype=o_zp.dtype, scale=o_scale, zero_point=o_zp)
        else:
            o_qtype = None

        if cls.is_constant(inputs[0]) and len(real_x_shape) == 2 and len(real_y_shape) == 2 and len(inputs) == 2:
            trans_b = not trans_a
            trans_a = not trans_b
            trans_out = True
            inputs = inputs[1:2] + inputs[0:1] + inputs[2:]
            x, y = y, x
            real_x_shape, real_y_shape = real_y_shape, real_x_shape
        else:
            trans_out = False

        if trans_a:
            tparams = TransposeNode(G.unique_name(
                f'{valid_name}_tinx'), transpose=(1, 0))
            G.add_edge(NNEdge(from_node=x[0], to_node=tparams, from_idx=x[1]))
            real_x_shape = transpose_last2(real_x_shape)
            x = (tparams, 0)

        if not trans_b:
            real_y_shape = transpose_last2(real_y_shape)
            tparams = TransposeNode(G.unique_name(
                f'{valid_name}_tiny'), transpose=(1, 0))
            G.add_edge(NNEdge(from_node=y[0], to_node=tparams, from_idx=y[1]))
            y = (tparams, 0)

        params = MatMulTransposedNode(G.unique_name(valid_name))
        G.add_edge(
            NNEdge(from_node=x[0], to_node=params, from_idx=x[1], to_idx=0))
        G.add_edge(
            NNEdge(from_node=y[0], to_node=params, from_idx=y[1], to_idx=1))

        out_dims = params.get_output_size(
            [Dim.unnamed(real_x_shape), Dim.unnamed(real_y_shape)])

        if len(inputs) > 2:
            if cls.is_constant(inputs[2]):
                biases = cls.get_constant(inputs[2])
                # force biases shape if 0
                if np.allclose(biases, 0):
                    biases = np.zeros([real_y_shape[0]], dtype=np.float32)
                biases_params = ConstantInputNode(
                    G.unique_name(f'{valid_name}_biases'),
                    dims=Dim.unnamed(biases.shape),
                    value=biases)
                biases_idx = 0
                b_shape = biases.shape
            else:
                b_shape = np.prod(np.atleast_1d(inputs[2][2].known_shape))
                biases_params, biases_idx = inputs[2][0], inputs[2][1]

            # fused biases only work if dim is out_c
            if np.prod(b_shape) == real_y_shape[0] and cls.is_constant(inputs[2]):
                G.add_edge(
                    NNEdge(from_node=biases_params, to_node=params, to_idx=2))
                if len(inputs) > 2:
                    cls.record_constant_qrec(inputs[2], biases_params, **kwargs)
            else:
                cls.add_zero_biases(real_y_shape, G, valid_name, params)
                add_node = MatrixAddNode(G.unique_name(f'{valid_name}_addbias'))
                G.add_edge(
                    NNEdge(from_node=params, to_node=add_node))
                G.add_edge(
                    NNEdge(from_node=biases_params, from_idx=biases_idx, to_node=add_node, to_idx=1))
                params = add_node
        else:
            cls.add_zero_biases(real_y_shape, G, valid_name, params)

        if quantized:
            if isinstance(y[1], ConstantInputNode):
                y[1].qtype = y_qtype
            qrecs[params.name] = QRec.scaled(
                in_qs=[x_qtype, y_qtype, None],
                out_qs=[o_qtype],
            )
        if trans_out:
            tparams = TransposeNode(G.unique_name(
                f'{valid_name}_tout'), transpose=(1, 0))
            G.add_edge(NNEdge(from_node=params, to_node=tparams))
            params = tparams
        all_nodes[node.output[0]] = (params, 0, out_dims[0], None)
        return params

    @classmethod
    def add_zero_biases(cls, real_y_shape, G, valid_name, params):
        biases = np.zeros([real_y_shape[0]], dtype=np.float32)
        zero_biases_params = ConstantInputNode(
                G.unique_name(f'{valid_name}_zerobiases'),
                dims=Dim.unnamed(biases.shape),
                value=biases)
        G.add_edge(
                NNEdge(from_node=zero_biases_params, to_node=params, to_idx=2))

    @classmethod
    def _common(cls, node, quantized=False, **kwargs):

        all_nodes = kwargs['all_nodes']
        trans_a = node.attrs.get('transA', 0)
        trans_b = node.attrs.get('transB', 0)
        alpha = node.attrs.get('alpha', 1.0)
        beta = node.attrs.get('beta', 1.0)

        inputs = [all_nodes[inp] for inp in node.input]

        valid_name = kwargs['valid_name']

        a_idx = 0
        b_idx = 3 if quantized else 1
        c_idx = 6 if quantized else 2
        if all(cls.is_constant(inp) for inp in inputs):
            logger.info("reducing %s to a constant", valid_name)
            a = cls.get_constant(inputs[a_idx])
            b = cls.get_constant(inputs[b_idx])
            c = cls.get_constant(inputs[c_idx]) if len(inputs) > c_idx and inputs[c_idx] else 0
            if trans_a:
                a = a.transpose(1, 0)
            if trans_b:
                b = b.transpose(1, 0)
            res = (a @ b) * alpha + c * beta
            logger.info("reducing %s to a constant", valid_name)
            params = ConstantInputNode(
                valid_name,
                value=res
            )
            all_nodes[node.output[0]] = (
                params, 0, ProvisionalDim(res.shape), None)
            return params

        # shape should already be 2D * 2D
        x = inputs[a_idx]
        x_shape = x[2].shape
        y = inputs[b_idx]
        y_shape = y[2].shape

        if len(x_shape) != 2 or len(y_shape) != 2:
            raise ValueError(f"incorrect input shape {x_shape}{'T' if trans_a else ''}@{y_shape}{'T' if trans_b else ''}")

        x_shape = transpose_last2(x_shape) if trans_a else x_shape
        y_shape = transpose_last2(y_shape) if trans_b else y_shape

        if x_shape[1] != y_shape[0]:
            raise ValueError(
                f"GEMM inputs are incorrect {valid_name} {x_shape} {y_shape}")

        in_c = x_shape[1]
        in_n = x_shape[0]
        out_c = y_shape[1]

        # linear will match (1 or None, in_c) @ constant (in_c, out_c)
        if (in_n is not None and in_n != 1) or not cls.is_constant(y):
            if alpha != 1.0 or (beta != 1.0 and beta != 0.0):
                raise NotImplementedError(
                    'Alpha and Beta not implemented on pure matmul GEMM')
            return cls._import_as_matmul(node, inputs, x, y, x[2].known_shape, y[2].known_shape,
                                         trans_a, trans_b, beta, **kwargs)

        G = kwargs['G']
        if len(inputs) > c_idx and beta != 0.0:
            biases = cls.get_constant(inputs[c_idx]).reshape((out_c,))
            biases_qtype = inputs[c_idx][0].qtype
        else:
            biases = np.zeros([out_c], dtype=np.float32)
            biases_qtype = None

        filt_dim = FcFilterDim(out_c, in_c)

        # always create new constants since they may be modified by this not and could be linked elsewhere
        weights = cls.get_constant(y) * alpha
        if not trans_b:
            weights = np.transpose(weights, [1, 0])
        weights_params = ConstantInputNode(
            f'{valid_name}_weights',
            qtype=y[0].qtype,
            dims=Dim.unnamed(weights.shape),
            value=weights)
        cls.record_constant_qrec(y, weights_params, **kwargs)
        if y[3]:
            if alpha == 1.0:
                cls.record_constant_qrec(y, weights_params, **kwargs)
            else:
                raise NotImplementedError("qtype on Gemm with alpha != 1.0")

        biases = biases * beta
        biases_params = ConstantInputNode(
            f'{valid_name}_biases',
            qtype=biases_qtype,
            dims=Dim.unnamed(biases.shape), value=biases)
        cls.record_constant_qrec(inputs[2], biases_params, **kwargs)

        if len(inputs) > 2 and inputs[2][3]:
            # TODO - could just multiply values by beta / scale?
            if beta == 1.0:
                cls.record_constant_qrec(inputs[2], biases_params, **kwargs)
            else:
                raise NotImplementedError("qtype on Gemm with beta != 1.0")

        params = LinearNode(
            valid_name,
            filter_dim=filt_dim,
            has_bias=True,
            in_dims_hint=[None, ['out_c', 'in_c'], ['out_c']],
            out_dims_hint=[['c']])

        if quantized:
            qrecs = kwargs['qrecs']
            x_zp = cls.get_constant(inputs[2])
            x_scale = cls.get_constant(inputs[1])
            if len(x_scale) > 1:
                raise NotImplementedError('QGemm scales must be scalar')
            x_qtype = QType(dtype=x_zp.dtype, scale=x_scale, zero_point=x_zp)
            y_zp = cls.get_constant(inputs[5])
            y_scale = cls.get_constant(inputs[4])
            if len(y_scale) > 1 and not cls.is_constant(y):
                raise NotImplementedError('QGemm scales must be scalar')

            quantized_dimension = 0 if len(y_scale) > 1 else None
            weights_params.qtype = y_qtype = QType(
                dtype=y_zp.dtype, scale=y_scale,
                zero_point=y_zp, quantized_dimension=quantized_dimension)

            biases_params.qtype = b_qtype = QType(
                dtype=biases.dtype, scale=y_scale*x_scale, quantized_dimension=quantized_dimension)

            o_zp = cls.get_constant(inputs[8])
            o_scale = cls.get_constant(inputs[7])
            o_qtype = QType(dtype=o_zp.dtype, scale=o_scale, zero_point=o_zp)
            qrecs[params.name] = QRec.scaled(
                in_qs=[x_qtype, y_qtype, b_qtype],
                out_qs=[o_qtype],
            )
        else:
            o_qtype = None

        G.add_edge(NNEdge(from_node=weights_params, to_node=params, to_idx=1))
        G.add_edge(NNEdge(from_node=biases_params, to_node=params, to_idx=2))
        out_pshape = ProvisionalDim((in_n, out_c))
        if in_n is not None:
            reshape = ReshapeNode(f'{valid_name}_reshape_in',
                                  old_shape=(in_n, in_c),
                                  shape=(in_c,))
            G.add_edge(
                NNEdge(from_node=x[0], to_node=reshape, from_idx=x[1]))
            G.add_edge(
                NNEdge(from_node=reshape, to_node=params))
            reshape = ReshapeNode(f'{valid_name}_reshape_out',
                                  old_shape=(out_c, ),
                                  shape=(in_n, out_c))
            G.add_edge(
                NNEdge(from_node=params, to_node=reshape, from_idx=x[1], to_idx=0))
            params = reshape
        else:
            G.add_edge(
                NNEdge(from_node=x[0], to_node=params, from_idx=x[1]))

        all_nodes[node.output[0]]=(params, 0, out_pshape, o_qtype)
        return params

@onnx_op("Gemm")
@partial_support(True)
@ps_description("alpha and beta must be 1.0 for operators mapped onto matrix operations and alpha must be 1.0 for operators mapped onto a linear layer")
class Gemm(GemmMixin, BackendHandler):

    @ classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @ classmethod
    def version_6(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @ classmethod
    def version_7(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @ classmethod
    def version_9(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @ classmethod
    def version_11(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @ classmethod
    def version_13(cls, node, **kwargs):
        return cls._common(node, **kwargs)

@onnx_op("QGemm")
@domain("com.microsoft")
@partial_support(True)
class QGemm(GemmMixin, BackendHandler):

    @ classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, quantized=True, **kwargs)
