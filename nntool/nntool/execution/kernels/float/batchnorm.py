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

from nntool.execution.kernels.kernel_base import KernelBase, params_type, qrec_type
from nntool.graph.manipulations.eliminate_transposes.transpose_helpers import apply_transpose, move_axis_to_zero_trans, reverse_transpose
from nntool.graph.types import BatchNormalizationNode
from nntool.graph.types.misc import LayerNormNode
from nntool.quantization.new_qrec import QRec
from nntool.utils.fast_float import np_fastrsqrt

@params_type(BatchNormalizationNode)
@qrec_type('float')
class BatchNormF32(KernelBase):
    @classmethod
    def execute(cls, params: BatchNormalizationNode,
                in_tensors,
                qrec: QRec,
                **kwargs):
        in_tensor = in_tensors[0]
        in_dim, out_dim = params.in_dims[0], params.out_dims[0]
        # if in_dim.is_named:
        #     in_tensor = in_tensor.transpose(in_dim.transpose_to_order(['c', 'h', 'w']))
        transin = move_axis_to_zero_trans(params.axis, in_dim.shape)
        in_tensor = in_tensor.transpose(transin)
        in_shape = in_tensor.shape
        in_tensor = in_tensor.reshape(in_dim.shape[params.axis], -1)

        running_mean = params.running_mean.reshape(-1, 1)
        running_var = params.running_variance.reshape(-1, 1)
        scale = params.scale.reshape(-1, 1)
        bias = params.bias.reshape(-1, 1)
        res = (in_tensor - running_mean) / np.sqrt(running_var + params.epsilon) * scale + bias

        transout = reverse_transpose(transin)
        res = res.reshape(in_shape).transpose(transout).reshape(out_dim.shape)
        # if out_dim.is_named:
        #     res = res.transpose(out_dim.transpose_from_order(['c', 'h', 'w']))
        return [res]

@params_type(LayerNormNode)
@qrec_type('float')
class LayerNormFloat(KernelBase):
    @classmethod
    def execute(cls, params: LayerNormNode,
                in_tensors,
                qrec: QRec,
                **kwargs):
        in_tensor = in_tensors[0]
        in_shape = params.in_dims[0].shape
        if qrec:
            dtype = qrec.in_qs[0].dtype
        else:
            dtype = np.float32

        if params.complex:
            transpose = tuple(idx for idx in range(len(in_shape)) if idx not in params.axes) + tuple(params.axes)
            if transpose == tuple(range(len(in_shape))):
                transpose = None
                new_shape = list(in_shape)
            else:
                in_tensor = np.transpose(in_tensor, transpose)
                new_shape = apply_transpose(new_shape, transpose)
                transpose = reverse_transpose(transpose)
            assert new_shape[params.axes[-1]] % 2 == 0
            new_shape[params.axes[-1]] //= 2
            new_shape = new_shape + [2]
            in_tensor = np.reshape(in_tensor, new_shape)

        # compute mean being careful to match kernel dtype
        sum_tensor = in_tensor.sum(axis=tuple(params.axes), keepdims=True, dtype=np.float32)
        count = np.prod([in_shape[idx] for idx in params.axes])
        # complex has double the amount of parameters
        if params.complex:
            count /= 2
        mean = np.divide(sum_tensor, count, dtype=np.float32).astype(dtype)

        # normalise input tensor
        norm_tensor = np.subtract(in_tensor, mean, dtype=dtype)

        # compute mean squared sum
        norm_tensor_squared = np.multiply(norm_tensor, norm_tensor, dtype=dtype)
        sum_squared_tensor = norm_tensor_squared.sum(axis=tuple(params.axes), keepdims=True, dtype=np.float32)

        # compute inverse std
        inv_std = np_fastrsqrt(sum_squared_tensor.astype(np.float32)/count).astype(dtype)

        # ref_mean = in_tensor.mean(axis=tuple(params.axes), keepdims=True)
        # ref_inv_std = 1/in_tensor.std(axis=tuple(params.axes), keepdims=True)
        # print("mean", mean, ref_mean)
        # print("std", inv_std, ref_inv_std)
        out_tensor = np.multiply(norm_tensor, inv_std, dtype=dtype)
        if params.complex:
            out_tensor = np.reshape(out_tensor, in_shape)
            if transpose:
                out_tensor = np.transpose(out_tensor, transpose)
        return [out_tensor.astype(in_tensor.dtype)]
