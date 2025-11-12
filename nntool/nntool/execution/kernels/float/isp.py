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
from nntool.graph.manipulations.eliminate_transposes.transpose_helpers import reverse_transpose
from nntool.graph.types import DemosaicNodeBase, DemosaicAndDownsampleNode, DemosaicNode
from nntool.execution.kernels.kernel_base import KernelBase, params_type, qrec_type
from nntool.graph.types.isp import WhiteBalanceNode
from nntool.quantization.new_qrec import AllFloatQRec, QRec

def get_rggb(input_tensor, pixel_order):
    pix0 = input_tensor[ ::2, ::2]
    pix1 = input_tensor[ ::2,1::2]
    pix2 = input_tensor[1::2, ::2]
    pix3 = input_tensor[1::2,1::2]

    if pixel_order == "GBRG":
        return pix2, pix0, pix3, pix1
    elif pixel_order == "GRBG":
        return pix1, pix0, pix3, pix2
    elif pixel_order == "BGGR":
        return pix3, pix1, pix2, pix0
    elif pixel_order == "RGGB":
        return pix0, pix1, pix2, pix3

def demosaic_and_downsample_fn(input_tensor, pixel_order):
    r, g1, g2, b = get_rggb(input_tensor, pixel_order)
    return np.array([r, g1//2 + g2//2, b]).astype(input_tensor.dtype)

# def demosaic_fn(input_tensor, pixel_order):
#     for h in range(0, input_tensor.shape[0], 2):
#         for w in range(0, input_tensor.shape[1], 2):
#             if h == 0 and w == 0:
#                 # top left
#             elif h == 0 and w == (input_tensor.shape[1] - 1):
#                 # top right
#             elif h == (input_tensor.shape[0] - 1) and w == 0:
#                 # bottom left
#             elif h == (input_tensor.shape[0] - 1) and w == (input_tensor.shape[1] - 1):
#                 # bottom right
#             elif h == 0:
#                 # top
#             elif h == (input_tensor.shape[0] - 1):
#                 # bottom
#             elif w == 0:
#                 # left
#             elif w == (input_tensor.shape[1] - 1):
#                 # right
#             else:
#                 # center


@params_type(DemosaicNodeBase)
@qrec_type('float')
class DemosaicFloat32(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        if qrec is None:
            qrec = AllFloatQRec(params)
        in_tensor = qrec.prepare_inputs(params, in_tensors, ktype="float")[0]

        internal_order = ["h", "w", "c"]
        in_dim, out_dim = params.in_dims[0], params.out_dims[0]
        in_tensor = in_tensor.transpose(
            in_dim.transpose_to_order(internal_order))

        if isinstance(params, DemosaicAndDownsampleNode):
            out_order = ["c", "h", "w"]
            out_tensor = demosaic_and_downsample_fn(in_tensor[:,:,0], params.pixel_order)
            out_tensor = out_tensor.transpose(
                out_dim.transpose_from_order(out_order))

        return qrec.get_outputs(params, [out_tensor], ktype="float")

@params_type(WhiteBalanceNode)
@qrec_type('float')
class WhiteBalanceFloat32(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):
        
        if qrec is None:
            qrec = AllFloatQRec(params)
        in_tensor = qrec.prepare_inputs(params, in_tensors, ktype="float")[0]
        internal_order = ["h", "w", "c"]
        in_dim, out_dim = params.in_dims[0], params.out_dims[0]
        in_tensor = in_tensor.transpose(
            in_dim.transpose_to_order(internal_order))

        casted_inp = in_tensor.astype(np.uint8)

        hist_r = np.zeros([256])
        hist_g = np.zeros([256])
        hist_b = np.zeros([256])
        for h in range(casted_inp.shape[0]):
            for w in range(casted_inp.shape[1]):
                in_r, in_g, in_b = casted_inp[h, w, :]
                hist_r[in_r] += 1
                hist_g[in_g] += 1
                hist_b[in_b] += 1

        px_thr = int(casted_inp.shape[0] * casted_inp.shape[1] * params.percentile // 100)

        r_bin = g_bin = b_bin = 0
        r_count = g_count = b_count = 0
        for a in range(256):
            if r_count <= px_thr:
                r_count += hist_r[a]
                r_bin = a
            if g_count <= px_thr:
                g_count += hist_g[a]
                g_bin = a
            if b_count <= px_thr:
                b_count += hist_b[a]
                b_bin = a

        inv_r_bin = int(((1<<15) / r_bin) * 255)
        inv_g_bin = int(((1<<15) / g_bin) * 255)
        inv_b_bin = int(((1<<15) / b_bin) * 255)
        out_arr = np.zeros_like(casted_inp)
        out_arr[:,:,0] = np.clip((inv_r_bin * casted_inp[:,:,0].astype(np.int32)) >> 15, 0, 255).astype(np.float32)
        out_arr[:,:,1] = np.clip((inv_g_bin * casted_inp[:,:,1].astype(np.int32)) >> 15, 0, 255).astype(np.float32)
        out_arr[:,:,2] = np.clip((inv_b_bin * casted_inp[:,:,2].astype(np.int32)) >> 15, 0, 255).astype(np.float32)

        out_arr = out_arr.transpose(
            out_dim.transpose_from_order(internal_order))
        return qrec.get_outputs(params, [out_arr], ktype="float")
