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
from nntool.graph.types import (BilinearResizerNode,
                         NearestNeighborResizerNode)
from nntool.execution.kernels.kernel_base import KernelBase, params_type, qrec_type
from nntool.quantization.new_qrec import QRec

QFORMAT = 16

def interpolate_fixed_point(in_tensor, y_l, y_h, hc1, hc2, x_l, x_h, wc1, wc2):
    P1 = in_tensor[y_l, x_l].astype(np.int32)
    P2 = in_tensor[y_h, x_l].astype(np.int32)
    P3 = in_tensor[y_l, x_h].astype(np.int32)
    P4 = in_tensor[y_h, x_h].astype(np.int32)
    return (P1 * wc1 * hc1
            + P2 * wc1 * hc2
            + P3 * wc2 * hc1
            + P4 * wc2 * hc2).astype(np.int32) >> 14

@params_type(BilinearResizerNode)
@qrec_type('symmetric', 'scaled')
class BilinearResizerSymmetric(KernelBase):
    @classmethod
    def execute(cls, params: BilinearResizerNode,
                in_tensors,
                qrec: QRec,
                **kwargs):
        in_tensor = qrec.prepare_inputs(
            params, in_tensors, ktype="symmetric")[0]
        in_dim, out_dim = params.in_dims[0], params.out_dims[0]
        trans = params.transpose_spatial_axes_first(in_dim.shape)
        in_tensor = in_tensor.transpose(trans)
        h_out = out_dim.shape[params.spatial_axes[0]]
        w_out = out_dim.shape[params.spatial_axes[1]]
        h_in = in_dim.shape[params.spatial_axes[0]]
        w_in = in_dim.shape[params.spatial_axes[1]]
        out_tensor = np.zeros(out_dim.shape, dtype=np.int32).transpose(trans)

        if params.coordinate_transformation_mode == "half_pixel":
            # Q16
            h_invscale = int((1 << 16) / params.scales[0])
            h_invscale_half = h_invscale >> 1
            w_invscale = int((1 << 16) / params.scales[1])
            w_invscale_half = w_invscale >> 1
            ZERO_FIVE = 1 << 15
            for i in range(h_out):
                hcoeff = max(0, (i * h_invscale + h_invscale_half - ZERO_FIVE))
                offsetYfloor = hcoeff >> 16
                offsetYceil = min(offsetYfloor + 1 if (hcoeff & 0xffff) else offsetYfloor, h_in - 1)
                hc2 = (hcoeff >> 9) & 127
                hc1 = 128 - hc2
                for j in range(w_out):
                    wcoeff = max(0, (j * w_invscale + w_invscale_half - ZERO_FIVE))
                    offsetXfloor = wcoeff >> 16
                    offsetXceil = min(offsetXfloor + 1 if (wcoeff & 0xffff) else offsetXfloor, w_in - 1)
                    wc2 = (wcoeff >> 9) & 127
                    wc1 = 128 - wc2
                    out_tensor[i, j] = interpolate_fixed_point(in_tensor, offsetYfloor, offsetYceil, hc1, hc2, offsetXfloor, offsetXceil, wc1, wc2)

        elif params.coordinate_transformation_mode == "align_corners":
            wstep = 1 << QFORMAT if w_in == w_out else ((w_in - 1) << QFORMAT) // (w_out - 1)
            hstep = 1 << QFORMAT if h_in == h_out else ((h_in - 1) << QFORMAT) // (h_out - 1)
            hcoeff = wcoeff = 0

            for i in range(h_out):
                offsetYfloor = hcoeff >> QFORMAT
                offsetYceil = min(offsetYfloor + 1 if (hcoeff & ((1 << QFORMAT) - 1)) else offsetYfloor, h_in - 1)
                hc2 = (hcoeff >> (QFORMAT - 7)) & 127
                hc1 = 128 - hc2
                wcoeff = 0
                for j in range(w_out):
                    offsetXfloor = wcoeff >> QFORMAT
                    offsetXceil = min(offsetXfloor + 1 if (wcoeff & ((1 << QFORMAT) - 1)) else offsetXfloor, w_in - 1)
                    wc2 = (wcoeff >> (QFORMAT - 7)) & 127
                    wc1 = 128 - wc2
                    out_tensor[i, j] = interpolate_fixed_point(in_tensor, offsetYfloor, offsetYceil, hc1, hc2, offsetXfloor, offsetXceil, wc1, wc2)
                    wcoeff += wstep
                hcoeff += hstep

        else:
            raise NotImplementedError("This resize backend is not implemented, please contact Greenwaves-Technologies")

        out_tensor = out_tensor.transpose(reverse_transpose(trans))
        return qrec.get_outputs(params, [out_tensor], ktype="symmetric")


@params_type(NearestNeighborResizerNode)
@qrec_type('symmetric', 'scaled')
class NearestNeighbourResizerSymmetric(KernelBase):
    @classmethod
    def execute(cls, params: NearestNeighborResizerNode,
                in_tensors,
                qrec: QRec,
                **kwargs):
        in_tensor = qrec.prepare_inputs(
            params, in_tensors, ktype="symmetric")[0]
        in_dim, out_dim = params.in_dims[0], params.out_dims[0]
        trans = params.transpose_spatial_axes_first(in_dim.shape)
        in_tensor = in_tensor.transpose(trans)
        h_out = out_dim.shape[params.spatial_axes[0]]
        w_out = out_dim.shape[params.spatial_axes[1]]
        h_in = in_dim.shape[params.spatial_axes[0]]
        w_in = in_dim.shape[params.spatial_axes[1]]
        wstep = 1 if w_out == 1 else ((w_in - 1) << 16) // (w_out - 1)
        hstep = 1 if h_out == 1 else ((h_in - 1) << 16) // (h_out - 1)
        out_tensor = np.zeros(out_dim.shape, dtype=np.int32).transpose(trans)
        for i in range(h_out):
            h_rounded = ((hstep * i) + (1 << (16 - 1))) >> 16
            for j in range(w_out):
                w_rounded = ((wstep * j) + (1 << (16 - 1))) >> 16
                out_tensor[i, j] = in_tensor[h_rounded, w_rounded]

        out_tensor = out_tensor.transpose(reverse_transpose(trans))
        return qrec.get_outputs(params, [out_tensor], ktype="symmetric")
