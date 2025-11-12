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

import logging

import numpy as np
# from numba import njit, prange
from nntool.execution.kernels.kernel_base import KernelBase, params_type, qrec_type
from nntool.graph.types import TransposeConv2DNode
from nntool.quantization.multiplicative.mulbias import apply_multiplicative_bias
from nntool.quantization.new_qrec import QRec
from nntool.utils.numpy_fast_conv import fast_numpy_conv

FORCE_INT64 = False
DEBUG_ACCUM = {"activate": False}

# pylint: disable=invalid-name

LOG = logging.getLogger(__name__)

prange = range

@params_type(TransposeConv2DNode)
@qrec_type('symmetric', 'scaled', 'scaled_ne16')
class TransposedConv2DSymmetric(KernelBase):
    @classmethod
    def prepare_input(cls, in_tensor: np.array, node: TransposeConv2DNode, pad_value=0):
        k_h, k_w = node.filter_dim.h, node.filter_dim.w
        s_h, s_w = node.stride.h, node.stride.w
        p_t = k_h - node.padding.t - 1
        p_b = k_h - node.padding.b + node.output_padding.h - 1
        p_l = k_w - node.padding.l - 1
        p_r = k_w - node.padding.r + node.output_padding.w - 1
        in_h, in_w = in_tensor.shape[-3], in_tensor.shape[-2]
        new_in_tensor = np.full(
            (
                (in_h - 1) * s_h + 1,
                (in_w - 1) * s_w + 1,
                in_tensor.shape[-1]
            ),
            fill_value=pad_value,
            dtype=in_tensor.dtype
        )
        for h in range(in_h):
            for w in range(in_w):
                new_in_tensor[s_h*h, s_w*w, :] = in_tensor[h, w, :]
        return np.pad(
            new_in_tensor,
            (
                (p_t, p_b), (p_l, p_r), (0, 0)
            ),
            mode='constant',
            constant_values=pad_value
        ), p_t+p_b, p_l+p_r

    @classmethod
    def execute(cls, params: TransposeConv2DNode,
                in_tensors,
                qrec: QRec,
                **kwargs):
        '''3D convolution by sub-matrix summing.
        '''
        details = kwargs.get('details')

        in_dims, w_dims, out_dims = params.in_dims[0], params.filter_dim, params.out_dims[0]
        prepared_in_tensors = qrec.prepare_inputs(
            params, in_tensors, ktype="symmetric")
        in_tensor = prepared_in_tensors[0]
        # expand the weights to apply the zero offset
        weights = prepared_in_tensors[1].astype(
            np.int32) - qrec.in_qs[1].zero_point.astype(np.int32)
        # if zero offset is already applied in biases by constant quantizer this does nothing
        biases = prepared_in_tensors[2]

        acc_q = qrec.cache.get('acc_q') or qrec.in_qs[2]
        calc_q = qrec.cache.get('calc_q') or qrec.in_qs[2]

        if details is not None:
            details['min_acc'] = float("Infinity")
            details['max_acc'] = float("-Infinity")

        in_tensor = in_tensor.transpose(
            in_dims.transpose_to_order(['h', 'w', 'c']))

        if hasattr(qrec.in_qs[0], 'zero_point'):
            in_zeropoint = qrec.in_qs[0].zero_point[0].astype(np.int32)
        else:
            in_zeropoint = np.int32(0)

        in_tensor, pad_h, pad_w = cls.prepare_input(in_tensor, params, pad_value=in_zeropoint)

        d_h, d_w = params.dilation.h, params.dilation.w
        filt_w = w_dims.w
        filt_h = w_dims.h
        # Stride of the standard conv inside a transposed conv is always 1
        filt_str_h = 1
        filt_str_w = 1

        in_h = in_dims.h
        in_w = in_dims.w
        in_c = in_dims.c
        out_h = out_dims.h
        out_w = out_dims.w
        out_c = w_dims.out_c
        groups = params.groups

        dilated_filter_w = (d_w - 1) * (filt_w - 1) + filt_w
        dilated_filter_h = (d_h - 1) * (filt_h - 1) + filt_h

        # input in HWC
        const_h = in_tensor.shape[0] - dilated_filter_h + 1
        const_w = in_tensor.shape[1] - dilated_filter_w + 1

        n_bias = params.groups * params.filt_out_c_per_group if params.filt_out_c_per_group is not None else out_c
        if params.has_bias:
            if acc_q != qrec.in_qs[2]:
                biases = acc_q.expand_from(biases, qrec.in_qs[2])
            result = np.broadcast_to(biases.reshape(
                n_bias, 1, 1), (n_bias, out_h, out_w)).copy().astype(acc_q.dtype)
        else:
            result = np.zeros((n_bias, out_h, out_w),
                              dtype=acc_q.dtype)

        calc_dtype = calc_q.dtype
        if FORCE_INT64:
            result = result.astype(np.int64)
            calc_dtype = np.int64

        out_c = out_dims.c

        weights = weights.transpose(
            w_dims.transpose_to_order(['h', 'w', 'in_c', 'out_c']))
        result, min_acc, max_acc, _ = fast_numpy_conv(
            in_tensor,
            weights,
            result,
            in_c,
            out_h,
            out_w,
            out_c,
            dilated_filter_h,
            dilated_filter_w,
            filt_h,
            filt_w,
            d_h,
            d_w,
            filt_str_h,
            filt_str_w,
            const_h,
            const_w,
            params.groups,
            params.filt_in_c_per_group,
            params.filt_out_c_per_group,
            params.is_depthwise_conv(),
            calc_dtype
        )

        if details:
            details['min_acc'], details['max_acc'] = min_acc, max_acc

        if DEBUG_ACCUM["activate"]:
            DEBUG_ACCUM["results"] = result
        if details:
            details["accum"] = result.transpose(
                out_dims.transpose_from_order(['c', 'h', 'w']))

        final_result = apply_multiplicative_bias(
            qrec, params, result.copy(), 0, ktype="symmetric")

        final_result = final_result.transpose(
            out_dims.transpose_from_order(['c', 'h', 'w']))

        if qrec.out_qs[0] != acc_q:
            final_result = qrec.out_qs[0].reduce_from(
                final_result, acc_q, allow_zero_adjust=True)

        return qrec.get_outputs(params, [final_result], ktype="symmetric")
