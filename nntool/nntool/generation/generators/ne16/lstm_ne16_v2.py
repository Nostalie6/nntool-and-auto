# Copyright (C) 2021, 2022  GreenWaves Technologies, SAS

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

from nntool.execution.kernels.quant.rnn import internal_qtype
from nntool.expressions.symbolic.symbol import ConstantBufferBase
from nntool.generation.at_types.constant_info import ConstantInfo
from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.at_types.tc_arg_info import (GlobalArgInfo,
                                                    GlobalResetArgInfo,
                                                    LocalArgInfo)
from nntool.generation.bindings import (CommentBindingList, GArgName,
                                        GNodeArgEdge, GNodeArgNamed,
                                        GNodeArgNode, Imm, NoArg,
                                        NodeBindingList)
from nntool.generation.generators.compression_mixin import CompressionMixin
from nntool.generation.generators.general.autotiler_kernel import \
    NewAutoTilerKernel
from nntool.generation.generators.generator_base import (GeneratorBase, ktype,
                                                         paramstype,
                                                         qrec_options)
from nntool.generation.generators.helpers.global_names import INFOS, MULSCALE, MULSHIFT
from nntool.generation.generators.helpers.rnn import num_sequences
from nntool.generation.helpers.gen_constant import gen_constant
from nntool.graph.types import GRUNode, LSTMNode, RNNNode
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.quantization.qtype import QType

LOG = logging.getLogger(__name__)


@paramstype(GRUNode, LSTMNode)
@qrec_options(rnn_ne16_v2=True)
@ktype('scaled')
class RNN_NE16v2_Generator(GeneratorBase, CompressionMixin):

    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        del pnode
        if fnode is not None:
            return False
        if isinstance(node, LSTMNode):
            gen_lstm_scales(gen, node, qrec)
            lstm_infos(gen, node, qrec)
        elif isinstance(node, GRUNode):
            gen_gru_scales(gen, node, qrec)
            gru_infos(gen, node, qrec)
        else:
            raise ValueError()
        if node.rnn_states_as_inputs:
            gen.globals.append(GlobalResetArgInfo(
                f"{node.name}_Reset", 'AT_MEM_L2', 'AT_MEM_UNDEF'))
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        step_idx = node.step_idx
        extra_inputs = [const.name for const in qrec.extra_bindings if isinstance(const, ConstantBufferBase)]
        if isinstance(node, LSTMNode):
            bind = cls.set_lstm_bindings
        elif isinstance(node, GRUNode):
            bind = cls.set_gru_bindings
        bind(
            gen, step_idx, in_eparams,
            out_eparams, cname, node, qrec,
            compressed=cls.check_compressed_in(gen.G, node),
            extra_inputs=extra_inputs
        )

        return True

    @classmethod
    def set_lstm_bindings(cls, gen, step_idx, in_eparams, out_eparams, cname,
                          rnn_params, rnn_q, compressed=None, extra_inputs=None):

        names = rnn_params.get_name_indexes()

        gen.bindings.append(
            CommentBindingList("Node {} inq {} outq {}", cname,
                               rnn_q.in_qs[0],
                               rnn_q.out_qs[0])
        )
        c_state_eparams = in_eparams[names['c_state']]
        i_state_eparams = in_eparams[names['i_state']]

        num_seq = num_sequences(rnn_params)
        if num_seq > 1:
            gen.locals.append(LocalArgInfo(
                "int8", f"S{step_idx}_CellInternal01"))
            gen.locals.append(LocalArgInfo(
                "int8", f"S{step_idx}_StateInternal01"))

        if num_seq > 2:
            gen.locals.append(LocalArgInfo(
                "int8", f"S{step_idx}_CellInternal02"))
            gen.locals.append(LocalArgInfo(
                "int8", f"S{step_idx}_StateInternal02"))

        if isinstance(i_state_eparams.creating_node, ConstantInputNode):
            reset_name = (i_state_eparams.creating_node.reset_name
                        if not rnn_params.rnn_states_as_inputs else
                        f"{rnn_params.name}_Reset")
        else:
            reset_name = None
        args = [
            GNodeArgEdge(c_state_eparams, direction="GNA_INOUT"),
            GNodeArgEdge(i_state_eparams, direction="GNA_INOUT"),
            GNodeArgEdge(f"S{step_idx}_CellInternal01", alias=c_state_eparams, direction="GNA_INOUT") if num_seq > 1 else NoArg(),
            GNodeArgEdge(f"S{step_idx}_StateInternal01", alias=i_state_eparams, direction="GNA_INOUT") if num_seq > 1 else NoArg(),
            GNodeArgEdge(f"S{step_idx}_CellInternal02", alias=f"S{step_idx}_CellInternal01", direction="GNA_INOUT") if num_seq > 2 else NoArg(),
            GNodeArgEdge(f"S{step_idx}_StateInternal02", alias=f"S{step_idx}_CellInternal01", direction="GNA_INOUT") if num_seq > 2 else NoArg(),
            GNodeArgEdge(in_eparams[0]),
        ]

        for gate in ['f', 'i', 'c', 'o']:
            i_name = f'i_2_{gate}_w'
            r_name = f'r_2_{gate}_w'
            if not rnn_q.in_qs[names[i_name]].attr.dont_generate_value:
                args.append(GNodeArgEdge(in_eparams[names[i_name]]))
            if not rnn_q.in_qs[names[r_name]].attr.dont_generate_value:
                args.append(GNodeArgEdge(in_eparams[names[r_name]]))
            if rnn_q.cache.get("preset_bias"):
                args.append(GNodeArgNode(rnn_params, f"i_{gate}_b"))
            args.append(GNodeArgEdge(in_eparams[names[f'{gate}_b']]))

        args += [
            GNodeArgNode(rnn_params, MULSCALE),
            GNodeArgNode(rnn_params, MULSHIFT),
            GNodeArgEdge(out_eparams[0], direction="GNA_OUT"),
            GNodeArgNode(rnn_params, INFOS),
            GArgName(reset_name) if reset_name else Imm(0)
        ]

        if extra_inputs:
            for input_name in extra_inputs:
                args.append(GNodeArgNamed(input_name))
        if compressed:
            raise ValueError("Cannot be compress NE16 weights. You should never reach this error: Please contact Greenwaves technologies")
        gen.bindings.append(NodeBindingList(cname, *args, node_weight=rnn_params.at_options.sort_node_weight))

    @classmethod
    def set_gru_bindings(cls, gen, step_idx, in_eparams, out_eparams, cname,
                         rnn_params, rnn_q, compressed=None, extra_inputs=None):
        names = rnn_params.get_name_indexes()

        gen.bindings.append(
            CommentBindingList("Node {} inq {} outq {}", cname,
                               rnn_q.in_qs[0],
                               rnn_q.out_qs[0])
        )
        num_seq = num_sequences(rnn_params)
        if num_seq > 1:
            gen.locals.append(LocalArgInfo(
                "int8", f"S{step_idx}_StateInternal01"))

        if num_seq > 2:
            gen.locals.append(LocalArgInfo(
                "int8", f"S{step_idx}_StateInternal02"))

        i_state_eparams = in_eparams[names['h_state']]
        if isinstance(i_state_eparams.creating_node, ConstantInputNode):
            reset_name = (i_state_eparams.creating_node.reset_name
                        if not rnn_params.rnn_states_as_inputs else
                        f"{rnn_params.name}_Reset")
        else:
            reset_name = None
        args = [
            GNodeArgEdge(i_state_eparams, direction="GNA_INOUT"),
            GNodeArgEdge(f"S{step_idx}_StateInternal01", alias=i_state_eparams, direction="GNA_INOUT") if num_seq > 1 else NoArg(),
            GNodeArgEdge(f"S{step_idx}_StateInternal02", alias=f"S{step_idx}_CellInternal01", direction="GNA_INOUT") if num_seq > 2 else NoArg(),
            GNodeArgEdge(in_eparams[0])
        ]

        for gate in ['z', 'r', 'h']:
            i_name = f'w_2_{gate}_w'
            r_name = f'r_2_{gate}_w'
            if not rnn_q.in_qs[names[i_name]].attr.dont_generate_value:
                args.append(GNodeArgEdge(in_eparams[names[i_name]]))
            if not rnn_q.in_qs[names[r_name]].attr.dont_generate_value:
                args.append(GNodeArgEdge(in_eparams[names[r_name]]))

            if gate == 'h':
                args.append(GNodeArgEdge(in_eparams[names[f'w_{gate}_b']]))
                args.append(GNodeArgEdge(in_eparams[names[f'r_{gate}_b']]))
            else:
                if rnn_q.cache.get("preset_bias"):
                    args.append(GNodeArgNode(rnn_params, f"i_{gate}_b"))
                args.append(GNodeArgEdge(in_eparams[names[f'{gate}_b']]))

        args += [
            GNodeArgNode(rnn_params, MULSCALE),
            GNodeArgNode(rnn_params, MULSHIFT),
            GNodeArgEdge(out_eparams[0], direction="GNA_OUT"),
            GNodeArgNode(rnn_params, INFOS),
            GArgName(reset_name) if reset_name else Imm(0)
        ]
        if extra_inputs:
            for input_name in extra_inputs:
                args.append(GNodeArgNamed(input_name))
        if compressed:
            raise ValueError("Cannot be compress NE16 weights. You should never reach this error: Please contact Greenwaves technologies")
        gen.bindings.append(NodeBindingList(cname, *args, node_weight=rnn_params.at_options.sort_node_weight))


    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        del in_eparams, out_eparams

        if isinstance(node, LSTMNode):
            kernel = LSTM_NE16v2_Kernel
        elif isinstance(node, GRUNode):
            kernel = GRU_NE16v2_Kernel
            if not node.linear_before_reset:
                # gen_ctrl.linear_before_reset = 0
                raise ValueError(
                    "In {} linear_before_reset == 0 not supported by the Autotiler kernels")
        else:
            raise ValueError("unknown RNN parameter type")

        gen.kernels.append(
            kernel(
                node.name, cname, node, qrec,
            )
        )
        return True


class RNNKernel_NE16v2_Base(NewAutoTilerKernel):
    def __init__(self, node_name, cname, params, qrec, gen_ctrl=None):
        if gen_ctrl is None:
            gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname

        gen_ctrl.rnn_same_inout_scale = 1 if qrec.cache.get("sameinstate_scale") else 0

        in_q = qrec.in_qs[0]
        filter_q = qrec.in_qs[1]
        # attributes affecting generation
        attrs = {
            'in_datasize': in_q.dtype_bits//8 if in_q.signed else -in_q.dtype_bits//8,
            'filter_bits': filter_q.bits,
            'n_cells': params.n_cells,
            'n_states': params.n_states,
            'n_inputs': params.n_inputs,
            'k0': params.n_input_cells,
            'k1': params.n_output_cells,
            'revert': 1 if params.revert else 0,
            'per_channel_quant': 1 if qrec.cache["per_channel_quant"] else 0
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)


class GRU_NE16v2_Kernel(RNNKernel_NE16v2_Base):
    CALL_TEMPLATE = '''// generator for {node_name}
GRU_Stack_NE16_v2(
    "{cname}", {gen_ctrl}, 4, {in_datasize}, {filter_bits},
    {n_cells:3}, {k0:3}, {k1:3}, /* NCells, K0, K1 */
    {n_states:3}, {n_inputs:3},      /* NStates, NInputs */
    0,           /* Always reset */
    {revert},          /* Revert */
    {per_channel_quant}           /* PerChannelQuant */
);
'''

class LSTM_NE16v2_Kernel(RNNKernel_NE16v2_Base):
    CALL_TEMPLATE = '''// generator for {node_name}
LSTM_Stack_NE16_v2(
    "{cname}", {gen_ctrl}, 4, {in_datasize}, {filter_bits},
    {n_cells:3}, {k0:3}, {k1:3}, /* NCells, K0, K1 */
    {n_states:3}, {n_inputs:3},      /* NStates, NInputs */
    0,           /* Always reset */
    {revert},          /* Revert */
    {per_channel_quant}           /* PerChannelQuant */
);
'''

# /* LSTM V2 Basic Kernels */
# define LSTM_NE16V2_C_F_2_Q12        0
# define LSTM_NE16V2_C_F_2_Q12N       1
# define LSTM_NE16V2_OUT_C_SCALE      2
# define LSTM_NE16V2_OUT_C_SCALEN     3
# define LSTM_NE16V2_OUT_H_SCALE      4
# define LSTM_NE16V2_OUT_H_SCALEN     5
# define LSTM_NE16V2_WOFFS_F          6
# define LSTM_NE16V2_WOFFS_I          7
# define LSTM_NE16V2_WOFFS_G          8
# define LSTM_NE16V2_WOFFS_O          9
# define LSTM_NE16V2_PRENORM_I_F     10
# define LSTM_NE16V2_PRENORM_I_I     11
# define LSTM_NE16V2_PRENORM_I_G     12
# define LSTM_NE16V2_PRENORM_I_O     13
# define LSTM_NE16V2_PRENORM_R_F     14
# define LSTM_NE16V2_PRENORM_R_I     15
# define LSTM_NE16V2_PRENORM_R_G     16
# define LSTM_NE16V2_PRENORM_R_O     17

# define LSTM_NE16V2_CELL_INFOS      18

LSTM_INFOS_ORDER = ['f', 'i', 'c', 'o']

def gen_lstm_scales(gen, node, qrec):
    cname_mul_scale, file_name_mul_scale = gen_constant(
        gen, node, node, MULSCALE)
    cname_mul_shift, file_name_mul_shift = gen_constant(
        gen, node, node, MULSHIFT)

    scale = []
    scalen = []
    if qrec.cache["sameinstate_scale"]:
        for gate in LSTM_INFOS_ORDER:
            scale.append(qrec.cache[f'r_{gate}_mulbias'].qbiases)
            scalen.append(qrec.cache[f'r_{gate}_mulbias'].qnorms)
    else:
        for port in ['i', 'r']:
            for gate in LSTM_INFOS_ORDER:
                scale.append(qrec.cache[f'{port}_{gate}_mulbias'].qbiases)
                scalen.append(qrec.cache[f'{port}_{gate}_mulbias'].qnorms)

    const_info_mul_scale = ConstantInfo(
        file_name_mul_scale, qrec.cache['i_f_mulbias'], contents=np.array(scale).T.flatten())
    const_info_mul_shift = ConstantInfo(
        file_name_mul_shift, qrec.cache['i_f_mulbias'].shift_qtype, contents=np.array(scalen).T.flatten())

    gen.globals.append(GlobalArgInfo(qrec.cache['i_f_mulbias'].ctype, cname_mul_scale,
                                     gen.opts['default_global_home_location'],
                                     gen.opts['default_global_exec_location'],
                                     const_info=const_info_mul_scale))

    gen.globals.append(GlobalArgInfo(qrec.cache['i_f_mulbias'].shift_ctype, cname_mul_shift,
                                     gen.opts['default_global_home_location'],
                                     gen.opts['default_global_exec_location'],
                                     const_info=const_info_mul_shift))

    if qrec.cache.get("preset_bias"):
        for k, v in qrec.cache["preset_bias"].items():
            input_bias, file_name_input_bias = gen_constant(gen, node, node, f"i_{k}_b")
            # Same Qtype of Recursive Bias from gen pov
            const_info_input_bias = ConstantInfo(
                file_name_input_bias, qrec.in_qs[node.INPUT_NAMES.index("i_b")], contents=v)
            gen.globals.append(
                GlobalArgInfo(
                    "int32", input_bias,
                    gen.opts['default_global_home_location'],
                    gen.opts['default_global_exec_location'],
                    const_info=const_info_input_bias
                )
            )

def lstm_infos(gen, node, qrec):
    c_times_f_2_q12_scale = qrec.cache["c_times_f_2_q12"].qbiases[0]
    c_times_f_2_q12_scalen = qrec.cache["c_times_f_2_q12"].qnorms[0]
    out_c_state_scale = qrec.cache["out_c_state"].qbiases[0]
    out_c_state_scalen = qrec.cache["out_c_state"].qnorms[0]
    state_out_scale_scale = qrec.cache["state_out_scale"].qbiases[0]
    state_out_scale_scalen = qrec.cache["state_out_scale"].qnorms[0]

    contents = []
    comments = []
    comments.append(str.format("c_times_f_2_q12_scale: {} c_times_f_2_q12_scale_n: {} out_c_state_scale: {} out_c_state_scale_n: {}",
                               c_times_f_2_q12_scale, c_times_f_2_q12_scalen, out_c_state_scale, out_c_state_scalen,))

    comments.append(str.format("state_out_scale_scale: {} state_out_scale_scale_n: {}",
                               state_out_scale_scale, state_out_scale_scalen))
    contents.append(np.array([c_times_f_2_q12_scale, c_times_f_2_q12_scalen, out_c_state_scale, out_c_state_scalen,
                              state_out_scale_scale, state_out_scale_scalen], dtype=np.int8))

    comments.append("ZeroPoints: ")
    for gate in LSTM_INFOS_ORDER:
        comments.append(f"{gate}: {qrec.in_qs[node.INPUT_NAMES.index(f'i_2_{gate}_w')].zero_point[0]}")
        contents.append(
            qrec.in_qs[node.INPUT_NAMES.index(f'i_2_{gate}_w')].zero_point
        )

    comments.append(f"Prenorm mulbias: ")
    for port in ['i', 'r']:
        for gate in LSTM_INFOS_ORDER:
            comments.append(f"{port}_{gate}={qrec.cache[f'{port}_{gate}_mulbias'].pre_normalization}")
            contents.append(qrec.cache[f'{port}_{gate}_mulbias'].pre_normalization)

    cname, file_name = gen_constant(gen, node, node, INFOS)
    const_info = ConstantInfo(file_name, QType.Pow2(bits=8, q=0, signed=True),
                              contents=np.hstack(tuple(contents)))

    gen.globals.append(GlobalArgInfo("int8", cname,
                                     gen.opts['default_global_home_location'],
                                     gen.opts['default_global_exec_location'],
                                     const_info=const_info,
                                     comment=" ".join(comments)))


# /* GRU V2 Basic Kernels */
# define GRU_NE16V2_STATE_OUT_SCALE    0
# define GRU_NE16V2_STATE_OUT_SCALEN   1
# define GRU_NE16V2_WOFFS_Z            2
# define GRU_NE16V2_WOFFS_R            3
# define GRU_NE16V2_WOFFS_H            4
# define GRU_NE16V2_PRENORM_W_Z        5
# define GRU_NE16V2_PRENORM_W_R        6
# define GRU_NE16V2_PRENORM_W_H        7
# define GRU_NE16V2_PRENORM_R_Z        8
# define GRU_NE16V2_PRENORM_R_R        9
# define GRU_NE16V2_PRENORM_R_H       10

# define GRU_NE16V2_CELL_INFOS        11

GRU_INFOS_ORDER = ['z', 'r', 'h']

def gen_gru_scales(gen, node, qrec):
    cname_mul_scale, file_name_mul_scale = gen_constant(
        gen, node, node, MULSCALE)
    cname_mul_shift, file_name_mul_shift = gen_constant(
        gen, node, node, MULSHIFT)

    scale = []
    scalen = []
    for port in ['w', 'r']:
        for gate in GRU_INFOS_ORDER:
            if qrec.cache["sameinstate_scale"] and port == "w" and gate != "h":
                continue
            scale.append(qrec.cache[f'{port}_{gate}_mulbias'].qbiases)
            scalen.append(qrec.cache[f'{port}_{gate}_mulbias'].qnorms)

    const_info_mul_scale = ConstantInfo(
        file_name_mul_scale, qrec.cache['w_z_mulbias'], contents=np.array(scale).T.flatten())
    const_info_mul_shift = ConstantInfo(
        file_name_mul_shift, qrec.cache['w_z_mulbias'].shift_qtype, contents=np.array(scalen).T.flatten())

    gen.globals.append(GlobalArgInfo(qrec.cache['w_z_mulbias'].ctype, cname_mul_scale,
                                     gen.opts['default_global_home_location'],
                                     gen.opts['default_global_exec_location'],
                                     const_info=const_info_mul_scale))

    gen.globals.append(GlobalArgInfo(qrec.cache['w_z_mulbias'].shift_ctype, cname_mul_shift,
                                     gen.opts['default_global_home_location'],
                                     gen.opts['default_global_exec_location'],
                                     const_info=const_info_mul_shift))

    if qrec.cache.get("preset_bias"):
        for k, v in qrec.cache["preset_bias"].items():
            input_bias, file_name_input_bias = gen_constant(gen, node, node, f"i_{k}_b")
            # Same Qtype of Recursive Bias from gen pov
            const_info_input_bias = ConstantInfo(
                file_name_input_bias, qrec.in_qs[node.INPUT_NAMES.index(f"{k}_b")], contents=v)
            gen.globals.append(
                GlobalArgInfo(
                    "int32", input_bias,
                    gen.opts['default_global_home_location'],
                    gen.opts['default_global_exec_location'],
                    const_info=const_info_input_bias
                )
            )

def gru_infos(gen, node, qrec):
    state_out_scale_scale = qrec.cache["state_out_scale"].qbiases[0]
    state_out_scale_scalen = qrec.cache["state_out_scale"].qnorms[0]

    contents = []
    comments = []
    comments.append(str.format("state_out_scale_scale: {} state_out_scale_scale_n: {}",
                               state_out_scale_scale, state_out_scale_scalen))
    contents.append(np.array([state_out_scale_scale, state_out_scale_scalen], dtype=np.int8))

    comments.append("ZeroPoints: ")
    for gate in GRU_INFOS_ORDER:
        comments.append(f"{gate}: {qrec.in_qs[node.INPUT_NAMES.index(f'w_2_{gate}_w')].zero_point[0]}")
        contents.append(
            qrec.in_qs[node.INPUT_NAMES.index(f'w_2_{gate}_w')].zero_point
        )

    comments.append(f"Prenorm mulbias: ")
    for port in ['w', 'r']:
        for gate in GRU_INFOS_ORDER:
            comments.append(f"{port}_{gate}={qrec.cache[f'{port}_{gate}_mulbias'].pre_normalization}")
            contents.append(qrec.cache[f'{port}_{gate}_mulbias'].pre_normalization)

    cname, file_name = gen_constant(gen, node, node, INFOS)
    const_info = ConstantInfo(file_name, QType.Pow2(bits=8, q=0, signed=True),
                              contents=np.hstack(tuple(contents)))

    gen.globals.append(GlobalArgInfo("int8", cname,
                                     gen.opts['default_global_home_location'],
                                     gen.opts['default_global_exec_location'],
                                     const_info=const_info,
                                     comment=" ".join(comments)))
