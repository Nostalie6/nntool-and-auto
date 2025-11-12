# Copyright (C) 2021  GreenWaves Technologies, SAS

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

from nntool.utils.exception import NNToolInternalError
from nntool.utils.numpy_helpers import np_set_err


def clamp(arr, thres):
    arr = arr.copy()
    arr = np.where(np.abs(arr) >= thres, 1.0, 0.0)
    return arr


def do_conv_im2col(
    in_tensor_padded: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    in_c,
    out_h,
    out_w,
    out_c,
    dilated_filter_h,
    dilated_filter_w,
    filt_h,
    filt_w,
    filt_dil_h,
    filt_dil_w,
    filt_str_h,
    filt_str_w,
    const_h,
    const_w,
    calc_dtype,
    zero_ops_threshold=None
) -> np.ndarray:
    with np_set_err(under="ignore"):

        in_tensor_padded = in_tensor_padded.astype(calc_dtype)
        weights_mat = weights.astype(calc_dtype).reshape(-1, out_c)  # .transpose((1, 0))

        im2col_buff = np.empty((out_h * out_w, filt_h*filt_w*in_c), dtype=calc_dtype)
        for o_h in range(out_h):
            in_h_pointer_i = o_h * filt_str_h
            in_h_pointer_e = o_h * filt_str_h + dilated_filter_h
            for o_w in range(out_w):
                in_w_pointer_i = o_w * filt_str_w
                in_w_pointer_e = o_w * filt_str_w + dilated_filter_w
                im2col_buff[o_h * out_w + o_w, :] = in_tensor_padded[
                    in_h_pointer_i:in_h_pointer_e:filt_dil_h,
                    in_w_pointer_i:in_w_pointer_e:filt_dil_w,
                    :
                ].flatten()

        result = np.matmul(im2col_buff, weights_mat).transpose((1, 0))
        result = result.reshape(out_c, out_h, out_w) + bias

        min_acc = np.min(result)
        max_acc = np.max(result)
        if zero_ops_threshold is not None:
            zero_ops_count = np.sum(np.matmul(
                clamp(im2col_buff, zero_ops_threshold), clamp(weights_mat, zero_ops_threshold)))
        else:
            zero_ops_count = None
        return result.astype(calc_dtype), min_acc, max_acc, zero_ops_count


def do_grouped_conv_im2col(
    in_tensor_padded: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    in_c,
    out_h,
    out_w,
    out_c,
    dilated_filter_h,
    dilated_filter_w,
    filt_h,
    filt_w,
    filt_dil_h,
    filt_dil_w,
    filt_str_h,
    filt_str_w,
    const_h,
    const_w,
    groups,
    filt_in_c_per_group,
    filt_out_c_per_group,
    calc_dtype,
    zero_ops_threshold=None
) -> np.ndarray:
    with np_set_err(under="warn"):

        zero_ops_count = 0.0 if zero_ops_threshold is not None else None

        # groups = in_groups if in_groups > 1 else out_groups
        in_c_per_g = in_c // groups
        out_c_per_g = out_c // groups
        result = np.empty((out_c, out_h, out_w))
        for g in range(groups):

            in_tensor_padded_slice = in_tensor_padded[:, :, (in_c_per_g*g):(in_c_per_g*(g+1))].astype(calc_dtype)

            # if in_groups > 1:
            #     weights_mat = weights[
            #         :,:,
            #         :,
            #         out_c_per_g*g:out_c_per_g*(g+1)
            #     ].astype(calc_dtype).reshape(-1, out_c_per_g)
            # else:
            if filt_in_c_per_group is not None and filt_out_c_per_group is not None:
                raise NNToolInternalError('filt_in_c_per_group and filt_out_c_per_group should never both be set')
                # weights_mat = weights[
                #     :,:,
                #     filt_in_c_per_group*g:filt_in_c_per_group*(g+1),
                #     filt_out_c_per_group*g:filt_out_c_per_group*(g+1)
                # ]
            elif filt_out_c_per_group is not None:
                weights_mat = weights[
                    :,:,:,
                    filt_out_c_per_group*g:filt_out_c_per_group*(g+1)
                ]
            elif filt_in_c_per_group is not None:
                weights_mat = weights[
                    :,:,
                    filt_in_c_per_group*g:filt_in_c_per_group*(g+1),
                    :
                ]
            else:
                raise ValueError()
            weights_mat = weights_mat.astype(calc_dtype).reshape(-1, out_c_per_g)


            # weights_mat = weights[:,:,:,out_c_per_g*group:out_c_per_g*(group+1)].astype(calc_dtype).reshape(-1, out_c_per_g)

            im2col_buff = np.empty((out_h * out_w, filt_h*filt_w*in_c_per_g))
            for o_h in range(out_h):
                in_h_pointer_i = o_h * filt_str_h
                in_h_pointer_e = o_h * filt_str_h + dilated_filter_h
                for o_w in range(out_w):
                    in_w_pointer_i = o_w * filt_str_w
                    in_w_pointer_e = o_w * filt_str_w + dilated_filter_w
                    im2col_buff[o_h * out_w + o_w, :] = in_tensor_padded_slice[
                        in_h_pointer_i:in_h_pointer_e:filt_dil_h,
                        in_w_pointer_i:in_w_pointer_e:filt_dil_w,
                        :
                    ].flatten()

            partial_result = np.matmul(im2col_buff, weights_mat).transpose((1, 0))
            if zero_ops_threshold is not None:
                zero_ops_count += np.sum(
                    np.matmul(clamp(im2col_buff, zero_ops_threshold),
                            clamp(weights_mat, zero_ops_threshold)))
            partial_result = partial_result.reshape(out_c_per_g, out_h, out_w) + bias[(out_c_per_g*g):(out_c_per_g*(g+1)), :, :]
            result[(out_c_per_g*g):(out_c_per_g * (g+1)), :, :] = partial_result

        min_acc = np.min(result)
        max_acc = np.max(result)
        result = result.astype(calc_dtype)
        return result, min_acc, max_acc, zero_ops_count


def do_conv_depthwise(
    in_tensor_padded: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    in_c,
    out_h,
    out_w,
    out_c,
    dilated_filter_h,
    dilated_filter_w,
    filt_h,
    filt_w,
    filt_dil_h,
    filt_dil_w,
    filt_str_h,
    filt_str_w,
    const_h,
    const_w,
    calc_dtype,
    zero_ops_threshold=None
) -> np.ndarray:
    with np_set_err(under="warn"):
        zero_ops_count = 0.0 if zero_ops_threshold is not None else None

        in_tensor_padded = in_tensor_padded.astype(calc_dtype)
        weights_mat = weights.astype(calc_dtype).reshape(filt_h, filt_w, in_c)

        result = bias.transpose((1, 2, 0))
        #pylint: disable=not-an-iterable
        if zero_ops_threshold is not None:
            clamped_in_tensor = clamp(in_tensor_padded, zero_ops_threshold)
            clamped_weights_mat = clamp(weights_mat, zero_ops_threshold)
        for cur_h in range(filt_h):
            for cur_w in range(filt_w):
                # selects all elements that the filter element needs to multiply
                slabhw = np.multiply(in_tensor_padded[cur_h * filt_dil_h:
                                                    const_h + cur_h * filt_dil_h:
                                                    filt_str_h,
                                                    cur_w * filt_dil_w:
                                                    const_w + cur_w * filt_dil_w:
                                                    filt_str_w,
                                                    :],
                                    weights_mat[cur_h, cur_w, :]).astype(calc_dtype)
                # add to the previous filter elements
                if zero_ops_threshold is not None:
                    zero_ops_count += np.sum(np.multiply(clamped_in_tensor[cur_h * filt_dil_h:
                                                                        const_h + cur_h * filt_dil_h:
                                                                        filt_str_h,
                                                                        cur_w * filt_dil_w:
                                                                        const_w + cur_w * filt_dil_w:
                                                                        filt_str_w,
                                                                        :],
                                                        clamped_weights_mat[cur_h, cur_w, :]))
                result += slabhw

        min_acc = np.min(result)
        max_acc = np.max(result)
        return result.transpose((2, 0, 1)).astype(calc_dtype), min_acc, max_acc, zero_ops_threshold


def fast_numpy_conv(
    in_tensor_padded: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    in_c: int,
    out_h: int,
    out_w: int,
    out_c: int,
    dilated_filter_h: int,
    dilated_filter_w: int,
    filt_h: int,
    filt_w: int,
    filt_dil_h: int,
    filt_dil_w: int,
    filt_str_h: int,
    filt_str_w: int,
    const_h: int,
    const_w: int,
    groups: int = 1,
    filt_in_c_per_group: int = 1,
    filt_out_c_per_group: int = 1,
    is_depthwise: bool = False,
    calc_dtype: np.dtype = np.float32,
    zero_ops_threshold = None
) -> np.ndarray:

    if is_depthwise:
        return do_conv_depthwise(in_tensor_padded, weights, bias, in_c, out_h, out_w, out_c, dilated_filter_h, dilated_filter_w, filt_h, filt_w, filt_dil_h, filt_dil_w, filt_str_h, filt_str_w, const_h, const_w, calc_dtype, zero_ops_threshold)
    elif (filt_in_c_per_group is None and filt_out_c_per_group is None) or (filt_in_c_per_group == in_c and filt_out_c_per_group == out_c):
        return do_conv_im2col(in_tensor_padded, weights, bias, in_c, out_h, out_w, out_c, dilated_filter_h, dilated_filter_w, filt_h, filt_w, filt_dil_h, filt_dil_w, filt_str_h, filt_str_w, const_h, const_w, calc_dtype, zero_ops_threshold)
    else:
        return do_grouped_conv_im2col(in_tensor_padded, weights, bias, in_c, out_h, out_w, out_c, dilated_filter_h, dilated_filter_w, filt_h, filt_w, filt_dil_h, filt_dil_w, filt_str_h, filt_str_w, const_h, const_w, groups, filt_in_c_per_group, filt_out_c_per_group, calc_dtype, zero_ops_threshold)
