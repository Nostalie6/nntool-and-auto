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
from nntool.graph.types import SoftMaxNode
from nntool.execution.kernels.kernel_base import KernelBase, params_type, qrec_type
from nntool.quantization.new_qrec import AllFloatQRec, QRec
from nntool.utils.fast_float import np_fastexp

LIMITS = {
    'float16': -10,
    'float32': -89,
    'bfloat16': -88,
    'float64': -709,
}


def softmax_func(x, axis=None):
    dtype = x.dtype
    float_type = x.dtype.__name__ if isinstance(
        x.dtype, type) else x.dtype.name
    # Max norm done in quantized type
    x_max = np.amax(x, axis=axis, keepdims=True)
    x_shifted = x - x_max
    old_err = np.seterr(under='ignore')
    # quantized exp in float32
    if float_type in ['bfloat16', 'float16']:
        exp_x_shifted = np_fastexp(x_shifted.astype(np.float32))
    else:
        exp_x_shifted = np.exp(x_shifted)

    if float_type in ['bfloat16', 'float16']:
        # values are cast back to quantized type after exp
        # recip divisor calculated in float but cast to quantized type for mul
        res = np.multiply(
            exp_x_shifted.astype(dtype),
            np.divide(
                np.float32(1.0),
                np.sum(exp_x_shifted, axis=axis, keepdims=True, dtype=np.float32),
                dtype=np.float32).astype(dtype),
            dtype = dtype
        )
    else:
        res=exp_x_shifted / np.sum(exp_x_shifted, axis=axis, keepdims=True)
    np.seterr(**old_err)
    return res


@ params_type(SoftMaxNode)
@ qrec_type('float')
class SoftMaxFloat32(KernelBase):
    @ classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):
        if qrec is None:
            qrec=AllFloatQRec(params)
        in_tensor=qrec.prepare_inputs(params, in_tensors, ktype="float")[0]
        out_dtype=qrec.out_qs[0].dtype if qrec.ktype.startswith(
            'float') else np.float32
        in_tensor=softmax_func(in_tensor, axis=params.axis).astype(out_dtype)
        return qrec.get_outputs(params, [in_tensor], ktype="float")
