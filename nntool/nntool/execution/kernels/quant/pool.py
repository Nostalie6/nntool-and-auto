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

from nntool.graph.types.global_pooling import GlobalAveragePoolNode, GlobalMaxPoolNode, GlobalSumPoolNode
import logging
from functools import reduce

import numpy as np
from nntool.graph.types import (AveragePoolNode, GlobalPoolingNodeBase,
                         MaxPoolNode)
from nntool.execution.kernels.kernel_base import KernelBase, params_type, qrec_type
from nntool.quantization.multiplicative.mulbias import compute_in_out_scale
from nntool.quantization.new_qrec import QRec
from nntool.utils.at_norm import at_norm

LOG = logging.getLogger(__name__)

# pylint: disable=too-many-arguments, too-many-locals


@params_type(AveragePoolNode)
@qrec_type('symmetric', 'scaled')
class AveragePoolingSymmetric(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):
        # Prepare the quantization levels

        in_tensor = qrec.prepare_inputs(
            params, in_tensors, ktype="symmetric")[0]
        in_dims, out_dims = params.in_dims[0], params.out_dims[0]
        filter_sz = params.filter_dim.h * params.filter_dim.w

        pool_factor = (1 << 16)//filter_sz

        if params.padding.h + params.padding.w > 0:
            in_tensor = np.pad(in_tensor,
                               params.padding.numpy_pad_shape(in_dims),
                               mode='constant',
                               constant_values=qrec.in_qs[0].zero_point)
            pad_w = params.padding.w
            pad_h = params.padding.h
        else:
            pad_w = pad_h = 0

        in_tensor = in_tensor.transpose(
            in_dims.transpose_to_order(["h", "w", "c"]))

        filt_h = params.filter_dim.h
        filt_w = params.filter_dim.w
        filt_str_h = params.stride.h
        filt_str_w = params.stride.w
        const_h = pad_h + in_dims.h - filt_h + 1
        const_w = pad_w + in_dims.w - filt_w + 1
        out_tensor = np.zeros((out_dims.h, out_dims.w, out_dims.c), dtype=np.int32)
        for cur_h in range(filt_h):
            for cur_w in range(filt_w):
                # selects all elements that the filter element needs to sum
                out_tensor += in_tensor[cur_h:const_h + cur_h:filt_str_h,
                                        cur_w:const_w + cur_w:filt_str_w,
                                        :]
        out_tensor *= pool_factor
        out_tensor = out_tensor.transpose(
            out_dims.transpose_from_order(["h", "w", "c"]))

        return qrec.get_outputs(params, [qrec.out_qs[0].clip(at_norm(out_tensor, 16),
                                                             qrec.out_qs[0].dtype)],
                                ktype="symmetric")


@params_type(MaxPoolNode)
@qrec_type('symmetric', 'scaled')
class MaxPoolingSymmetric(KernelBase):

    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        # Prepare the quantization levels

        in_tensor = qrec.prepare_inputs(
            params, in_tensors, ktype="symmetric")[0]
        in_dims, out_dims = params.in_dims[0], params.out_dims[0]

        if params.padding.h + params.padding.w > 0:
            in_tensor = np.pad(in_tensor,
                               params.padding.numpy_pad_shape(in_dims),
                               mode='constant',
                               constant_values=np.min(in_tensor))
            pad_w = params.padding.w
            pad_h = params.padding.h
        else:
            pad_w = pad_h = 0

        in_tensor = in_tensor.transpose(
            in_dims.transpose_to_order(["h", "w", "c"]))

        filt_h = params.filter_dim.h
        filt_w = params.filter_dim.w
        filt_str_h = params.stride.h
        filt_str_w = params.stride.w
        out_h = out_dims.h
        out_w = out_dims.w
        out_c = out_dims.c
        const_h = pad_h + in_dims.h - filt_h + 1
        const_w = pad_w + in_dims.w - filt_w + 1
        out_tensor = (np.ones((out_h, out_w, out_c)) * np.min(in_tensor)).astype(qrec.out_qs[0].dtype)
        for cur_h in range(filt_h):
            for cur_w in range(filt_w):
                # selects all elements that the filter element needs to multiply
                out_tensor = np.maximum(
                    in_tensor[cur_h:const_h + cur_h:filt_str_h,
                              cur_w:const_w + cur_w:filt_str_w,
                              :], out_tensor)
        out_tensor = out_tensor.transpose(
            out_dims.transpose_from_order(["h", "w", "c"]))

        return qrec.get_outputs(params, [out_tensor], ktype="symmetric")


def gap_clb(sum_):
    '''Count Leading 0s or 1s'''
    sum_bin = [np.binary_repr(sum_elem, width=32) for sum_elem in sum_]
    return [len(s) - len(s.lstrip(s[0])) - 1 for s in sum_bin]

@params_type(GlobalAveragePoolNode)
@qrec_type('scaled')
class GlobalAveragePoolSymmetricScaled(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        # Prepare the quantization levels
        in_tensor = qrec.prepare_inputs(
            params, in_tensors, ktype="symmetric")[0]
        int_type = np.int32
        in_q = qrec.in_qs[0]

        # in unsigned scale mode convert to signed with offset otherwise average will bias zero point
        if qrec.cache['do_scale'] and not in_q.signed:
            offset = in_q.dtype(1 << (7 if in_q.dtype == np.uint8 else 15))
            cast_type = np.int8 if in_q.dtype == np.uint8 else np.int16
            in_tensor = cast_type(in_tensor + offset)
        out_dims = params.out_dims[0]

        sum_by_chan = np.sum(
            in_tensor.astype(int_type),
            dtype=int_type,
            axis=tuple(params.axis),
            keepdims=params.keep_dims)

        sz = int_type(params.pool_size)
        res = np.floor_divide((sum_by_chan << qrec.cache['shift']), int_type(sz), dtype=int_type)

        if qrec.cache['do_scale']:
            scale_mul_biases_q = qrec.cache['scale_mul_biases_q']
            out_tensor = scale_mul_biases_q.apply_scales(res)
            out_tensor += qrec.cache['zp_adjust']
        else:
            out_tensor = at_norm(res, qrec.cache['shift'])

        return qrec.get_outputs(params,
                                [out_tensor.reshape(out_dims.shape)],
                                ktype="symmetric")


@params_type(GlobalAveragePoolNode)
@qrec_type('symmetric')
class GlobalAveragePoolSymmetricPow2(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        # Prepare the quantization levels
        in_tensor = qrec.prepare_inputs(
            params, in_tensors, ktype="symmetric")[0]
        out_dims = params.out_dims[0]

        sum_by_chan = np.sum(in_tensor, dtype=np.int32, axis=tuple(
            params.axis), keepdims=params.keep_dims)

        norm = (np.array([31], dtype=np.int32) -
                gap_clb(sum_by_chan.flatten())).astype(np.int32)
        sz = reduce(lambda x, y: x * y, [i for idx,
                                         i in enumerate(in_tensor.shape) if idx in params.axis])
        inv_wh = ((1 << norm) // sz).reshape(sum_by_chan.shape)
        out_tensor = at_norm((inv_wh * sum_by_chan),
                             norm.reshape(sum_by_chan.shape))
        return qrec.get_outputs(params,
                                [qrec.out_qs[0].clip(
                                    out_tensor).reshape(out_dims.shape)],
                                ktype="symmetric")


@params_type(GlobalMaxPoolNode)
@qrec_type('symmetric', 'scaled')
class GlobalMaxPoolSymmetric(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        # Prepare the quantization levels
        in_tensor = qrec.prepare_inputs(
            params, in_tensors, ktype="symmetric")[0]
        # if qrec.ktype == 'scaled':
        #     compute_in_out_scale(qrec, in_idx=0, out_idx=0)
        return qrec.get_outputs(params, [np.max(in_tensor,
                                                axis=tuple(params.axis),
                                                keepdims=params.keep_dims)], ktype="symmetric")


@params_type(GlobalSumPoolNode)
@qrec_type('symmetric', 'scaled')
class GlobalSumPoolSymmetric(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        in_tensor = qrec.prepare_inputs(
            params, in_tensors, ktype="symmetric")[0]
        # if qrec.ktype == 'scaled':
        #     compute_in_out_scale(qrec, in_idx=0, out_idx=0)
        res = np.sum(in_tensor,
                     axis=tuple(params.axis),
                     keepdims=params.keep_dims,
                     dtype=np.int32)

        if qrec.ktype.startswith('scaled'):
            res = qrec.cache['scale_mul_biases_q'].apply_scales(res)
        elif qrec.ktype.startswith('symmetric'):
            res = qrec.out_qs[0].reduce_from(res, qrec.in_qs[0])

        return qrec.get_outputs(params, [res], ktype="symmetric")
