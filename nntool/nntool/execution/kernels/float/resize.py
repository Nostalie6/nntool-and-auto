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
#pylint: disable=no-name-in-module
from bfloat16 import bfloat16

from nntool.execution.kernels.kernel_base import (KernelBase, params_type,
                                                  qrec_type)
from nntool.graph.manipulations.eliminate_transposes.transpose_helpers import reverse_transpose
from nntool.graph.types import BilinearResizerNode, NearestNeighborResizerNode, DilateResizeNode
from nntool.quantization.new_qrec import AllFloatQRec, QRec

def interpolate_pixels(in_tensor, y_l, y_h, hc, x_l, x_h, wc, out_dtype):
    P1 = in_tensor[y_l, x_l]
    P2 = in_tensor[y_l, x_h]
    P3 = in_tensor[y_h, x_l]
    P4 = in_tensor[y_h, x_h]
    return P1 * (out_dtype(1) - wc) * (out_dtype(1) - hc) \
        + P2 * wc * (out_dtype(1) - hc) \
        + P3 * (out_dtype(1) - wc) * hc \
        + P4 * wc * hc

@params_type(BilinearResizerNode)
@qrec_type('float')
class BilinearResizerFloat32(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        if qrec is None:
            qrec = AllFloatQRec(params)
        in_tensor = qrec.prepare_inputs(params, in_tensors, ktype="float")[0]
        in_dim, out_dim = params.in_dims[0], params.out_dims[0]
        trans = params.transpose_spatial_axes_first(in_dim.shape)
        in_tensor = in_tensor.transpose(trans)
        h_out = out_dim.shape[params.spatial_axes[0]]
        w_out = out_dim.shape[params.spatial_axes[1]]
        h_in = in_dim.shape[params.spatial_axes[0]]
        w_in = in_dim.shape[params.spatial_axes[1]]
        sp_in = np.array([w_in, h_in], dtype=np.float32)
        sp_out = np.array([w_out, h_out], dtype=np.float32)

        out_dtype = qrec.out_qs[0].dtype if qrec.ktype.startswith(
            'float') else np.float32
        out_tensor = np.empty(out_dim.shape, dtype=out_dtype).transpose(trans)

        # print(params.coordinate_transformation_mode)
        if params.coordinate_transformation_mode == "half_pixel":
            hscale, wscale = params.scales
            for i in range(h_out):
                hcoeff = max(0, (i + 0.5) / hscale - 0.5)
                if h_in == 1 and h_out == h_in:
                    y_l = y_h = 0
                    hc = 1
                else:
                    y_l, y_h = int(np.floor(hcoeff)), int(np.ceil(hcoeff))
                    hc = out_dtype(hcoeff - y_l)
                y_l, y_h = min(y_l, h_in-1), min(y_h, h_in-1)

                for j in range(w_out):
                    wcoeff = max(0, (j + 0.5) / wscale - 0.5)
                    x_l, x_h = int(np.floor(wcoeff)), int(np.ceil(wcoeff))
                    x_l, x_h = min(x_l, w_in-1), min(x_h, w_in-1)
                    wc = out_dtype(wcoeff - x_l)
                    out_tensor[i, j] = interpolate_pixels(in_tensor, y_l, y_h, hc, x_l, x_h, wc, out_dtype)

        elif params.coordinate_transformation_mode == "align_corners":
            sav_err = np.geterr()
            np.seterr(invalid='ignore', divide='ignore')
            sp_step = np.where(sp_in == sp_out, 1, np.divide((sp_in - 1), (sp_out - 1), dtype=np.float32))
            np.seterr(**sav_err)
            wstep, hstep = sp_step

            hcoeff = np.float32(0.0)
            for i in range(h_out):
                if h_in == 1 and h_out == h_in:
                    y_l = y_h = 0
                    hc = 1
                else:
                    y_l, y_h = int(np.floor(hcoeff)), int(np.ceil(hcoeff))
                    hc = out_dtype(hcoeff - y_l)
                y_l, y_h = min(y_l, h_in-1), min(y_h, h_in-1)
                wcoeff = np.float32(0.0)
                for j in range(w_out):
                    x_l, x_h = int(np.floor(wcoeff)), int(np.ceil(wcoeff))
                    x_l, x_h = min(x_l, w_in-1), min(x_h, w_in-1)
                    wc = out_dtype(wcoeff - x_l)
                    out_tensor[i, j] = interpolate_pixels(in_tensor, y_l, y_h, hc, x_l, x_h, wc, out_dtype)
                    wcoeff += wstep

                hcoeff += hstep

        else:
            raise NotImplementedError("This resize backend is not implemented, please contact Greenwaves-Technologies")

        out_tensor = out_tensor.transpose(reverse_transpose(trans))
        return qrec.get_outputs(params, [out_tensor], ktype="float")


OLD_LOGIC = True


@params_type(NearestNeighborResizerNode)
@qrec_type('float')
class NearestNeighborResizerFloat32(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        if qrec is None:
            qrec = AllFloatQRec(params)
        in_tensor = qrec.prepare_inputs(params, in_tensors, ktype="float")[0]
        in_dim, out_dim = params.in_dims[0], params.out_dims[0]
        trans = params.transpose_spatial_axes_first(in_dim.shape)
        in_tensor = in_tensor.transpose(trans)
        h_out = out_dim.shape[params.spatial_axes[0]]
        w_out = out_dim.shape[params.spatial_axes[1]]
        h_in = in_dim.shape[params.spatial_axes[0]]
        w_in = in_dim.shape[params.spatial_axes[1]]
        if in_tensor.dtype in [np.float16, bfloat16]:
            dim_in = np.array([h_in, w_in], dtype=np.uint32)
            dim_out = np.array([h_out, w_out], dtype=np.uint32)
            err_settings = np.geterr()
            np.seterr(divide='ignore')
            step = ((dim_in - 1) << 16) // (dim_out - 1)
            np.seterr(**err_settings)
            step[step == 0] = 1
            spatial_indices = [
                (
                    np.arange(
                        0,
                        step[idx] * dim_out[idx],
                        step[idx]
                    ) + np.uint32(1 << 15)
                ) >> 16
                for idx in range(2)
            ]
            out_tensor = np.array(
                [
                    [
                        in_tensor[h, w] for w in spatial_indices[1]
                    ] for h in spatial_indices[0]
                ])
        elif OLD_LOGIC:
            if w_in == 1 and w_out == 1:
                wstep = 1
            else:
                wstep = (w_in - 1) / (w_out - 1)
            if h_in == 1 and h_out == 1:
                hstep = 1
            else:
                hstep = (h_in - 1) / (h_out - 1)
            out_tensor = np.empty(out_dim.shape, dtype=in_tensor.dtype).transpose(trans)
            for i in range(h_out):
                h_rounded = int(round(hstep * i))
                for j in range(w_out):
                    w_rounded = int(round(wstep * j))
                    out_tensor[i, j] = in_tensor[h_rounded, w_rounded]

        else:
            def per_axis(in_sz, out_sz):
                ratio = 0.5 * in_sz / out_sz
                return np.round(np.linspace(ratio - 0.5, in_sz - ratio - 0.5, num=out_sz)).astype(int)

            out_tensor = in_tensor[per_axis(h_in, h_out)[:, None],
                                   per_axis(w_in, w_out), :]

        out_tensor = out_tensor.transpose(reverse_transpose(trans))
        # out_tensor = out_tensor.transpose(
        #     out_dim.transpose_from_order(("h", "w", "c")))
        return qrec.get_outputs(params, [out_tensor], ktype="float")

@params_type(DilateResizeNode)
@qrec_type('any')
class DilateResizeFloat32(KernelBase):
    @classmethod
    def execute(cls, params: DilateResizeNode,
                in_tensors,
                qrec: QRec,
                **kwargs):

        qname = kwargs['qname']
        in_tensor = qrec.prepare_inputs(params,in_tensors , ktype=qname)[0]
        out_shape = params.out_dims[0].shape
        out_tensor = np.zeros(out_shape, dtype=in_tensor.dtype)
        in_shape = params.in_dims[0].shape
        strides = {axis: stride for axis, stride in zip(params.spatial_axes, params.strides)}
        sl = tuple(slice(0, out_shape[axis], strides[axis])
                   if axis in strides else slice(0, dim, 1)
                   for axis, dim in enumerate(in_shape))
        out_tensor[sl] = in_tensor
        return qrec.get_outputs(params, [out_tensor], ktype=qname)
