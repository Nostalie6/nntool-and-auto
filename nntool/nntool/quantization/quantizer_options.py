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

from nntool.quantization.qtype import QType

SCHEME_OPTIONS = {
    'choices': ['scaled', 'float', 'pow2']
}

SCHEME_NAME_MAPPINGS = {
    'scaled': 'SQ8',
    'pow2': 'POW2',
    'float': 'FLOAT',
    'sq8': 'SQ8'
}

QUANTIZED_DIMENSION_OPTION = {
    'name': 'quantized_dimension',
    'shortcut': 'd',
    'type': str,
    'choices': ['tensor', 'channel'],
    'help': 'scales filter weights by channel or tensor',
    'default': 'channel'
}

NARROW_WEIGHTS_OPTION = {
    'name': 'narrow_weights',
    'shortcut': 'n',
    'type': bool,
    'help': 'scales filter weights with a representation of both 1 and -1 (i.e. -127 - 127 in 8 bits)',
    'default': True
}

W_QTYPE_FROM_IMPORT_OPTION = {
    'name': 'w_qtype_from_import',
    'type': bool,
    'help': 'for filter weights use the qtype imported if any (tflite quantized or NNCF) instead of recalculating it from the dequantized values',
    'default': False
}

MAX_PRECISION_LIMIT_OPTION = {
    'name': 'max_precision_limit',
    'type': int,
    'help': 'maximum number of bits to degrade input scale precision by to stop overflow of accumulator.',
    'default': 2
}

NARROW_STATE_OPTION = {
    'name': 'narrow_state',
    'type': bool,
    'help': 'scales state in Q14 so that 1 <-> -1 can be represented',
    'default': True
}

NE16_WEIGHT_BITS_OPTION = {
    'name': 'weight_bits',
    'type': int,
    'help': 'how many bits to use in weights',
    'choices': list(range(2, 9)),
    'default': 8
}

USE_NE16_OPTION = {
    'name': 'use_ne16',
    'type': bool,
    'help': 'enable use of NE16 kernels on this layer (if supported)',
    'default': False
}

USE_NE16_IM2COL_OPTION = {
    'name': 'use_ne16_im2col',
    'type': bool,
    'help': 'enable use of NE16 kernels with special backend using im2col (done by the SW cores) + NE16 1x1 mode (fully pipelined Im2Col+NE16 - max utilization/compute efficiency and power consumption) (if supported)',
    'default': False
}

USE_NE16_IM2COL_SEQ_OPTION = {
    'name': 'use_ne16_im2col_seq',
    'type': bool,
    'help': 'enable use of NE16 kernels with special backend using im2col (done by the SW cores) + NE16 1x1 mode (sequentialized Im2Col -> NE16 - lower compute efficiency and power consumption) (if supported)',
    'default': False
}

NE16_CORES_SEQUENTIAL = {
    'name': 'ne16_cores_sequential',
    'type': bool,
    'help': 'When there is a coordination between cores and NE16 (i.e. im2col or fused activation), always force sequential',
    'default': False
}

NE16_MODE16_PREBIAS_OPTION = {
    'name': 'ne16_mode16_prebias',
    'type': bool,
    'help': 'apply preset of bias in the accumulator before starting the convolution (otherwise add in the end but risk overflow)',
    'default': True
}

NE16_FORCE_1D_COMPOSITION = {
    'name': 'force_ne16_1d_composition',
    'type': bool,
    'help': 'even if possible (no padding and kernel 1D) use kernel composition with NE16',
    'default': False
}

FORCE_NE16_OPTION = {
    'name': 'force_ne16',
    'type': bool,
    'help': 'force use of NE16 kernels on this layer - may not be supported for model generation',
    'default': False
}

ALLOW_ASYMMETRIC_OUT_OPTION = {
    'name': 'allow_asymmetric_out',
    'type': bool,
    'help': 'Allow soft kernels to use asymmetric quantization where possible. '
    'This option defaults to False on inputs and outputs except for inputs if their minimum '
    'value in the statistics is 0 in which case it is always True.',
    'default': True
}

ALLOW_ASYMMETRIC_OUT_OPTION_DEFAULT_FALSE = ALLOW_ASYMMETRIC_OUT_OPTION.copy()
ALLOW_ASYMMETRIC_OUT_OPTION_DEFAULT_FALSE['default'] = False

FORCE_INPUT_SIZE_OPTION = {
    'name': 'force_input_size',
    'type': int,
    'help': 'number of bits to use for input features',
    'choices': [8, 16],
    'default': None
}

FORCE_OUTPUT_SIZE_OPTION = {
    'name': 'force_output_size',
    'type': int,
    'help': 'number of bits to use for output features',
    'choices': [8, 16],
    'default': None
}

OUTPUT_SIZE_OPTION = {
    'name': 'output_size',
    'type': None,
    'default': None
}

FORCE_RNN_SAMEINSTATE_SCALE = {
    'name': 'force_rnn_sameinstate_scale',
    'type': None,
    'default': None
}

DTYPES_OUT_OPTION = {
    'name': 'dtypes_out',
    'type': str,
    'help': 'force dtype on some nodes (currently constant inputs)',
    'choices': ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'float16', 'float32', 'ieee16', 'bfloat16', 'ieee32'],
    'default': None
}

FORCE_EXTERNAL_SIZE_OPTION = {
    'name': 'force_external_size',
    'type': int,
    'help': 'bits to use for features and state',
    'choices': [8, 16],
    'default': 8
}

FORCE_RNN_1_MINUS_1_OUT = {
    'name': 'force_rnn_1_minus_1_out',
    'type': bool,
    'help': 'forces RNNs to have narrow, symmetric 1 - -1 output',
    'default': False
}

SQBITS_OPTION_DEFAULT_8 = {
    'name': 'sq_bits',
    'type': int,
    'choices': [8, 16],
    'help': 'bits for inputs and outputs of scaled kernels',
    'default': 8
}

BITS_OPTION_DEFAULT_16 = {
    'name': 'bits',
    'shortcut': 'b',
    'type': int,
    'choices': [8, 16],
    'help': 'bits for inputs and outputs',
    'default': 16
}

HWC_OPTION = {
    'name': 'hwc',
    'type': bool,
    'help': 'Use HWC kernel',
    'default': False
}

SOFTMAX_OUT_8BITS_OPTION = {
    'name': 'softmax_out_8bits',
    'type': bool,
    'help': 'make the output scale8 8 bits',
    'default': False
}

FLOAT_MATH_KERNEL_TYPE_OPTION = {
    'name': 'kernel_type',
    'type': str,
    'choices': ['lut', 'fastfloat'],
    'help': 'Kernel to use for activation function',
    'default': 'fastfloat'
}

BIAS_SIZE_OPTION = {
    'name': 'pow2_biases',
    'type': int,
    'choices': [0, 8, 16, 32],
    'help': 'bits for filter biases - if set to 0 the same size as the output type will be used',
    'default': 0
}

QTYPE_IND_OPTION = {
    'name': 'qtype_ind',
    'type': QType,
    'default': None,
    'help': 'Force QType to specific input/output nodes, e.g. G.quantize(..., node_options={"input_1": {"qtype_ind": QType.from_min_max_sq(0, 1, dtype=np.uint8)}})'
}

QUANT_RNN_PER_LAYER_WEIGHTS = {
    'name': 'quant_rnn_per_layer_weights',
    'type': bool,
    'default': False
}

QUANT_LSTM_CSTATE_WITH_STATS = {
    'name': 'quant_c_state_with_stats',
    'type': bool,
    'default': False
}

FORCE_INTERNAL_DTYPE = {
    'name': 'force_internal_dtype',
    'type': str,
    'help': 'force dtype inside float expressions. If this option is provided to GRU/LSTM nodes it will select the internal datatype for the activation functions inside the RNN node (sigmoid/tanh).',
    'choices': ['float16', 'float32', 'bfloat16'],
    'default': None
}

FORCE_SAME_IN_Q = {
    'name': 'force_same_in_q',
    'type': bool,
    'default': False,
    'help': 'If possible for the expressions or matadd nodes it forces the in qtype of all the inputs. In this way you can have less operations inside the kernel.'
}

FORCE_MATADD_QUANTIZED_INDEX = {
    'name': 'force_matadd_quantized_index',
    'type': int,
    'default': None,
    'help': 'Force the input to scale for matadd/sub (default: None -> let the quantizer decide)'
}

FORCE_AVERAGEPOOL_POW2 = {
    'name': 'force_averagepool_pow2',
    'type': bool,
    'default': False,
    'help': 'Force the use of potentially less accurate but faster POW2 scaling on average pool kernel'
}

FAST_LUT_SIGTANH = {
    'name': 'fast_lut_sigtanh',
    'type': bool,
    'help': 'use fast sigmoid/tanh function',
    'default': True,
    'internal_opt': True
}

RNN_SAMEINSTATE_SCALE = {
    'name': 'rnn_sameinstate_scale',
    'type': bool,
    'help': 'Force same scale in input and state scale',
    'default': True
}

NE16_RNN_KERNELS_V2 = {
    'name': 'ne16_rnn_kernels_v2',
    'type': bool,
    'help': 'Use new NE16 kernels for RNNs',
    'default': True
}

QUANT_NE16_RNN_PER_CHANNEL = {
    'name': 'quant_ne16_rnn_per_channel',
    'type': bool,
    'help': 'Quantize NE16 RNN per channel',
    'default': True
}

CONST_CLIP_TYPE_OPTION = {
    'name': 'const_clip_type',
    'type': str,
    'choices': ['std3', 'std5', 'none'],
    'help': """Clipping method for constant nodes like weights""",
    'default': 'none'
}

FORCE_WQTYPE = {
    'name': 'force_wqtype',
    'type': QType,
    'default': None,
    'help': 'Force QType to specific weights nodes)'
}

DYN_QUANT = {
    'name': 'dyn_quantization',
    'type': bool,
    'help': 'Dynamic quantization',
    'default': False
}
