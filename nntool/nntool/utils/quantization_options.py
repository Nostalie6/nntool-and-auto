# Copyright (C) 2022  GreenWaves Technologies, SAS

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

import typing
import numpy
from nntool.quantization.qtype import QType

from nntool.quantization.quantizer_options import SCHEME_NAME_MAPPINGS

def correct_scheme(scheme_name):
    if scheme_name is None:
        return None
    if scheme_name.upper() in SCHEME_NAME_MAPPINGS.values():
        return scheme_name.upper()
    if scheme_name.lower() in SCHEME_NAME_MAPPINGS:
        return SCHEME_NAME_MAPPINGS[scheme_name.lower()]
    raise ValueError(f"invalid quantization scheme name {scheme_name}")


def quantization_options(
    scheme: str=None,
    clip_type: str=None,
    clip_type_args: typing.Union[typing.Sequence[typing.Union[int, float]], numpy.ndarray]=None,
    float_type: str=None,
    kernel_type: str=None,
    hwc: bool=None,
    dyn_quantization: bool=None,
    const_clip_type: str=None,
    quantized_dimension: str=None,
    narrow_weights: bool=None,
    force_internal_dtype: str=None,
    qtype_ind: QType=None,
    dtypes_out: str=None,
    sq_bits: int=None,
    force_output_size: int=None,
    force_input_size: int=None,
    allow_asymmetric_out: bool=None,
    force_same_in_q: bool=None,
    force_matadd_quantized_index: int=None,
    weight_bits: int=None,
    force_external_size: int=None,
    use_ne16: bool=None,
    narrow_state: bool=None,
    max_precision_limit: int=None,
    force_rnn_1_minus_1_out: bool=None,
    rnn_sameinstate_scale: bool=None,
    ne16_rnn_kernels_v2: bool=None,
    quant_ne16_rnn_per_channel: bool=None,
    force_wqtype: QType=None,
    w_qtype_from_import: bool=None,
    use_ne16_im2col: bool=None,
    use_ne16_im2col_seq: bool=None,
    ne16_mode16_prebias: bool=None,
    force_ne16_1d_composition: bool=None,
    force_ne16: bool=None,
    ne16_cores_sequential: bool=None,
    quant_c_state_with_stats: bool=None,
    softmax_out_8bits: bool=None,
    bits: int=None,
    pow2_biases: int=None
):
    """ Create quantization options

    Utility method to create quantization options dictionary.

    Args:
        scheme (str):
            Override scheme for this node. One of "scaled", "pow2" or "float".

            Default is None
        clip_type (str):
            Clipping method for any node that modifies its input:
            none - the minimum and maximum observed values are used.
            laplace, gaus - Values chosen based on laplace or gaussian distribution
            mix - MSE is used to estimate if distribution is laplace or gaussian
            std3, std5 - 3 or 5 times standard deviation from mean
            range - clip to min/max in tuple in clip_type_args

            Default is 'none'.
        clip_type_args (None):
            Arguments for clipping options

            Default is None.
        float_type (str):
            float type to use for quantization

            Default is 'float32'.
        kernel_type (str):
            Kernel to use for activation function

            Default is 'fastfloat'.
        hwc (bool):
            Use HWC kernel

            Default is False.
        dyn_quantization (bool):
            Dynamic quantization

            Default is False.
        const_clip_type (str):
            Clipping method for constant nodes like weights

            Default is 'none'.
        quantized_dimension (str):
            scales filter weights by channel or tensor

            Default is 'channel'.
        narrow_weights (bool):
            scales filter weights with a representation of both 1 and -1 (i.e. -127 - 127 in 8 bits)

            Default is True.
        force_internal_dtype (str):
            force dtype inside float expressions. If this option is provided to GRU/LSTM nodes it will select the internal datatype for the activation functions inside the RNN node (sigmoid/tanh).

            Default is None.
        qtype_ind (None):
            Force QType to specific input/output nodes, e.g. G.quantize(..., node_options={"input_1": {"qtype_ind": QType.from_min_max_sq(0, 1, dtype=np.uint8)}})

            Default is None.
        dtypes_out (str):
            force dtype on some nodes (currently constant inputs)

            Default is None.
        sq_bits (int):
            bits for inputs and outputs of scaled kernels

            Default is 8.
        force_output_size (int):
            number of bits to use for output features

            Default is None.
        force_input_size (int):
            number of bits to use for input features

            Default is None.
        allow_asymmetric_out (bool):
            Allow soft kernels to use asymmetric quantization where possible. This option defaults to False on inputs and outputs except for inputs if their minimum value in the statistics is 0 in which case it is always True.

            Default is True.
        force_same_in_q (bool):
            If possible for the expressions or matadd nodes it forces the in qtype of all the inputs. In this way you can have less operations inside the kernel.

            Default is False.
        force_matadd_quantized_index (int):
            Force the input to scale for matadd/sub (default: None -> let the quantizer decide)

            Default is None.
        weight_bits (int):
            how many bits to use in weights

            Default is 8.
        force_external_size (int):
            bits to use for features and state

            Default is 8.
        use_ne16 (bool):
            enable use of NE16 kernels on this layer (if supported)

            Default is False.
        narrow_state (bool):
            scales state in Q14 so that 1 <-> -1 can be represented

            Default is True.
        max_precision_limit (int):
            maximum number of bits to degrade input scale precision by to stop overflow of accumulator.

            Default is 2.
        force_rnn_1_minus_1_out (bool):
            forces RNNs to have narrow, symmetric 1 - -1 output

            Default is False.
        rnn_sameinstate_scale (bool):
            Force same scale in input and state scale

            Default is True.
        ne16_rnn_kernels_v2 (bool):
            Use new NE16 kernels for RNNs

            Default is True.
        quant_ne16_rnn_per_channel (bool):
            Quantize NE16 RNN per channel

            Default is True.
        force_wqtype (None):
            Force QType to specific weights nodes)

            Default is None.
        w_qtype_from_import (bool):
            for filter weights use the qtype imported if any (tflite quantized or NNCF) instead of recalculating it from the dequantized values

            Default is False.
        use_ne16_im2col (bool):
            enable use of NE16 kernels with special backend using im2col (done by the SW cores) + NE16 1x1 mode (fully pipelined Im2Col+NE16 - max utilization/compute efficiency and power consumption) (if supported)

            Default is False.
        use_ne16_im2col_seq (bool):
            enable use of NE16 kernels with special backend using im2col (done by the SW cores) + NE16 1x1 mode (sequentialized Im2Col -> NE16 - lower compute efficiency and power consumption) (if supported)

            Default is False.
        ne16_mode16_prebias (bool):
            apply preset of bias in the accumulator before starting the convolution (otherwise add in the end but risk overflow)

            Default is True.
        force_ne16_1d_composition (bool):
            even if possible (no padding and kernel 1D) use kernel composition with NE16

            Default is False.
        force_ne16 (bool):
            force use of NE16 kernels on this layer - may not be supported for model generation

            Default is False.
        ne16_cores_sequential (bool):
            When there is a coordination between cores and NE16 (i.e. im2col or fused activation), always force sequential

            Default is False.
        quant_c_state_with_stats (bool):

            Default is False.
        softmax_out_8bits (bool):
            make the output scale8 8 bits

            Default is False.
        bits (int):
            bits for inputs and outputs

            Default is 16.
        pow2_biases (int):
            bits for filter biases - if set to 0 the same size as the output type will be used

            Default is 0.
    """
    res = {}
    if scheme is not None:
        res["scheme"] = correct_scheme(scheme)
    if clip_type is not None:
        res["clip_type"] = clip_type
    if clip_type_args is not None:
        res["clip_type_args"] = clip_type_args
    if float_type is not None:
        res["float_type"] = float_type
    if kernel_type is not None:
        res["kernel_type"] = kernel_type
    if hwc is not None:
        res["hwc"] = hwc
    if dyn_quantization is not None:
        res["dyn_quantization"] = dyn_quantization
    if const_clip_type is not None:
        res["const_clip_type"] = const_clip_type
    if quantized_dimension is not None:
        res["quantized_dimension"] = quantized_dimension
    if narrow_weights is not None:
        res["narrow_weights"] = narrow_weights
    if force_internal_dtype is not None:
        res["force_internal_dtype"] = force_internal_dtype
    if qtype_ind is not None:
        res["qtype_ind"] = qtype_ind
    if dtypes_out is not None:
        res["dtypes_out"] = dtypes_out
    if sq_bits is not None:
        res["sq_bits"] = sq_bits
    if force_output_size is not None:
        res["force_output_size"] = force_output_size
    if force_input_size is not None:
        res["force_input_size"] = force_input_size
    if allow_asymmetric_out is not None:
        res["allow_asymmetric_out"] = allow_asymmetric_out
    if force_same_in_q is not None:
        res["force_same_in_q"] = force_same_in_q
    if force_matadd_quantized_index is not None:
        res["force_matadd_quantized_index"] = force_matadd_quantized_index
    if weight_bits is not None:
        res["weight_bits"] = weight_bits
    if force_external_size is not None:
        res["force_external_size"] = force_external_size
    if use_ne16 is not None:
        res["use_ne16"] = use_ne16
    if narrow_state is not None:
        res["narrow_state"] = narrow_state
    if max_precision_limit is not None:
        res["max_precision_limit"] = max_precision_limit
    if force_rnn_1_minus_1_out is not None:
        res["force_rnn_1_minus_1_out"] = force_rnn_1_minus_1_out
    if rnn_sameinstate_scale is not None:
        res["rnn_sameinstate_scale"] = rnn_sameinstate_scale
    if ne16_rnn_kernels_v2 is not None:
        res["ne16_rnn_kernels_v2"] = ne16_rnn_kernels_v2
    if quant_ne16_rnn_per_channel is not None:
        res["quant_ne16_rnn_per_channel"] = quant_ne16_rnn_per_channel
    if force_wqtype is not None:
        res["force_wqtype"] = force_wqtype
    if w_qtype_from_import is not None:
        res["w_qtype_from_import"] = w_qtype_from_import
    if use_ne16_im2col is not None:
        res["use_ne16_im2col"] = use_ne16_im2col
    if use_ne16_im2col_seq is not None:
        res["use_ne16_im2col_seq"] = use_ne16_im2col_seq
    if ne16_mode16_prebias is not None:
        res["ne16_mode16_prebias"] = ne16_mode16_prebias
    if force_ne16_1d_composition is not None:
        res["force_ne16_1d_composition"] = force_ne16_1d_composition
    if force_ne16 is not None:
        res["force_ne16"] = force_ne16
    if ne16_cores_sequential is not None:
        res["ne16_cores_sequential"] = ne16_cores_sequential
    if quant_c_state_with_stats is not None:
        res["quant_c_state_with_stats"] = quant_c_state_with_stats
    if softmax_out_8bits is not None:
        res["softmax_out_8bits"] = softmax_out_8bits
    if bits is not None:
        res["bits"] = bits
    if pow2_biases is not None:
        res["pow2_biases"] = pow2_biases
    return res
