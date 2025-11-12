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
from nntool.graph.types import TransposeConv2DNode
from nntool.execution.kernels.kernel_base import KernelBase, params_type, qrec_type
from nntool.quantization.multiplicative.mulbias import apply_multiplicative_bias
from nntool.quantization.new_qrec import AllFloatQRec, QRec
from nntool.utils.numpy_fast_conv import fast_numpy_conv

# pylint: disable=invalid-name

LOG = logging.getLogger(__name__)

@params_type(TransposeConv2DNode)
@qrec_type('float')
class TransposedConv2DFloat32(KernelBase):
    @classmethod
    def prepare_input(cls, in_tensor: np.array, node: TransposeConv2DNode):
        k_h, k_w = node.filter_dim.h, node.filter_dim.w
        s_h, s_w = node.stride.h, node.stride.w
        p_t = k_h - node.padding.t - 1
        p_b = k_h - node.padding.b + node.output_padding.h - 1
        p_l = k_w - node.padding.l - 1
        p_r = k_w - node.padding.r + node.output_padding.w - 1
        in_h, in_w = in_tensor.shape[-3], in_tensor.shape[-2]
        new_in_tensor = np.zeros(
            (
                (in_h - 1) * s_h + 1,
                (in_w - 1) * s_w + 1,
                in_tensor.shape[-1]
            )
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
            constant_values=0.0
        ), p_t+p_b, p_l+p_r

    @classmethod
    def execute(cls, params: TransposeConv2DNode,
                in_tensors,
                qrec: QRec,
                **kwargs):
        details = kwargs.get('details')
        zero_ops_threshold = kwargs.get('zero_ops_threshold')

        if qrec is None:
            qrec = AllFloatQRec(params)
        in_dim, w_dim, out_dim = params.in_dims[0], params.filter_dim, params.out_dims[0]
        prepared_in_tensors = qrec.prepare_inputs(
            params, in_tensors, ktype="float")
        in_tensor = prepared_in_tensors[0]
        weights = prepared_in_tensors[1]
        biases = prepared_in_tensors[2]

        if details is not None:
            details['min_acc'] = float("Infinity")
            details['max_acc'] = float("-Infinity")
            details['min_pre_mul_bias'] = float("Infinity")
            details['max_pre_mul_bias'] = float("-Infinity")
        in_rank = len(in_tensor.shape)
        if in_rank == 3:
            batch = None
            internal_in_order = ['h', 'w', 'c']
            internal_out_order = ['c', 'h', 'w']
        elif in_rank == 4:
            batch = in_tensor.shape[in_dim.get_order_idx('n')]
            internal_in_order = ['n', 'h', 'w', 'c']
            internal_out_order = ['n', 'c', 'h', 'w']
        else:
            raise NotImplementedError(
                f'{params.name} input has input rank of {in_rank} shape {in_tensor.shape} '
                'which is not supported by nntool kernels')

        in_tensor = in_tensor.transpose(
            in_dim.transpose_to_order(internal_in_order))

        in_tensor, pad_h, pad_w = cls.prepare_input(in_tensor, params)

        d_h, d_w = params.dilation.h, params.dilation.w
        filt_w = w_dim.w
        filt_h = w_dim.h
        # Stride of the standard conv inside a transposed conv is always 1
        filt_str_h = 1
        filt_str_w = 1

        in_h = in_dim.h
        in_w = in_dim.w
        in_c = in_dim.c
        out_h = out_dim.h
        out_w = out_dim.w
        out_c = w_dim.out_c

        dilated_filter_w = (d_w - 1) * (filt_w - 1) + filt_w
        dilated_filter_h = (d_h - 1) * (filt_h - 1) + filt_h

        const_h = in_tensor.shape[internal_in_order.index("h")] - dilated_filter_h + 1
        const_w = in_tensor.shape[internal_in_order.index("w")] - dilated_filter_w + 1

        calc_dtype = qrec.out_qs[0].dtype if qrec.ktype.startswith(
            'float') else np.float32

        n_bias = params.groups * (params.filt_out_c_per_group if params.filt_out_c_per_group is not None else out_c)
        if params.has_bias:
            # biases = qrec.prepare_biases(params, params.get_uncompressed_biases(),
            #                              params.get_uncompressed_weights(), ktype="float")
            biases = np.broadcast_to(biases.reshape(n_bias, 1, 1), (n_bias, out_h, out_w)).copy().astype(calc_dtype)
        else:
            biases = np.zeros((n_bias, out_h, out_w), dtype=calc_dtype)

        if details is not None:
            min_acc, max_acc = details['min_acc'], details['max_acc']
        else:
            min_acc, max_acc = qrec.out_qs[0].max, qrec.out_qs[0].min

        weights = weights.transpose(w_dim.transpose_to_order(
            ['h', 'w', 'in_c', 'out_c']))

        cur_batch = 0
        result = None
        zero_ops_count = 0
        while True:
            if batch is None:
                cur_in_tensor = in_tensor
            else:
                cur_in_tensor = in_tensor[cur_batch]
            cur_result, min_acc_tmp, max_acc_tmp, cur_zero_ops_count = fast_numpy_conv(
                cur_in_tensor,
                weights,
                biases,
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
                is_depthwise=params.is_depthwise_conv(),
                calc_dtype=calc_dtype,
                zero_ops_threshold=zero_ops_threshold
            )
            if zero_ops_threshold is not None:
                zero_ops_count += cur_zero_ops_count
            if details is not None:
                min_acc, max_acc = min(min_acc_tmp, max_acc_tmp), max(
                    max_acc_tmp, max_acc)
            if details is not None:
                details['min_acc'], details['max_acc'] = min_acc, max_acc
                details['min_pre_mul_bias'] = min(
                    np.min(cur_result), details['min_pre_mul_bias'])
                details['max_pre_mul_bias'] = max(
                    np.max(cur_result), details['max_pre_mul_bias'])

            cur_result = apply_multiplicative_bias(qrec,
                                                   params, cur_result, axis=0, ktype="float")
            if batch is None:
                result = cur_result
                break
            if result is None:
                result = np.expand_dims(cur_result, 0)
            else:
                result = np.concatenate(
                    [result, np.expand_dims(cur_result, 0)], axis=0)
            cur_batch += 1
            if cur_batch >= batch:
                break

        if zero_ops_threshold is not None and details is not None:
            details['zero_ops_count'] = zero_ops_count
        result = result.transpose(
            out_dim.transpose_from_order(internal_out_order))

        return qrec.get_outputs(params, [result], ktype="float")