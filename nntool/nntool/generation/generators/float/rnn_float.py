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
from bfloat16 import bfloat16
from nntool.generation.at_types.constant_info import ConstantInfo
from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.at_types.tc_arg_info import GlobalArgInfo, GlobalResetArgInfo, LocalArgInfo
from nntool.generation.bindings import (CommentBindingList, GArgName, GNodeArgEdge, GNodeArgNamed, GNodeArgNode, Imm, NoArg,
                                 NodeBindingList)
from nntool.generation.generators.compression_mixin import CompressionMixin
from nntool.generation.generators.general.autotiler_kernel import NewAutoTilerKernel
from nntool.generation.generators.general.gen_ctrl_utils import get_gen_ctrl_argtype
from nntool.generation.generators.generator_base import (GeneratorBase, ktype,
                                                  paramstype)
from nntool.generation.generators.helpers.global_names import WSCALES
from nntool.generation.generators.helpers.rnn import num_sequences
from nntool.generation.helpers.gen_constant import gen_constant
from nntool.graph.types import (GRUNode, LSTMNode, RNNNodeBase,
                         RNNNode)
from nntool.graph.types.constant_input import ConstantInputNode

LOG = logging.getLogger(__name__)

def gen_wscales_rnn(code_gen, node, mul_biases_q):
    cname_mul_scale, file_name_mul_scale = gen_constant(
        code_gen, node, node, WSCALES)

    values = []
    if isinstance(node, LSTMNode):
        for gate in ['i', 'f', 'c', 'o']:
            values.append(mul_biases_q[f'i_2_{gate}_w'].scale)
            # in the autotiler the lstm has only one mul_bias per gate
            # values.append(mul_biases_q[f'r_2_{gate}_w'].scale)
        name = "i_2_f_w"
    elif isinstance(node, GRUNode):
        for gate in ['z', 'r', 'h']:
            values.append(mul_biases_q[f'w_2_{gate}_w'].scale)
            values.append(mul_biases_q[f'r_2_{gate}_w'].scale)
        name = "w_2_z_w"
    else:
        raise NotImplementedError(f"Don't know how to generate {node.name}")

    const_info_mul_scale = ConstantInfo(
        file_name_mul_scale, mul_biases_q[name], contents=np.array(values).flatten())

    code_gen.globals.append(GlobalArgInfo(mul_biases_q[name].ctype, cname_mul_scale,
                                     code_gen.opts['default_global_home_location'],
                                     code_gen.opts['default_global_exec_location'],
                                     const_info=const_info_mul_scale))


@paramstype(GRUNode, RNNNode, LSTMNode)
@ktype('float')
class RNNFP16Generator(GeneratorBase, CompressionMixin):

    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        if qrec.cache.get("dyn_quant"):
            if qrec.in_qs[0].dtype not in [np.float32]:
                raise NotImplementedError(f"Error in generating autotiler code for node {node.name}: dynamic quantization is only supported in float32 dtype. Please contact Greenwaves-Technologies to get more info")
            gen_wscales_rnn(gen, node, qrec.cache.get("mul_biases_q"))

        if node.rnn_states_as_inputs:
            gen.globals.append(GlobalResetArgInfo(
                f"{node.name}_Reset", 'AT_MEM_L2', 'AT_MEM_UNDEF'))
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        step_idx = node.step_idx
        if isinstance(node, RNNNode):
            bind = set_rnn_bindings
        elif isinstance(node, LSTMNode):
            bind = set_lstm_bindings
        elif isinstance(node, GRUNode):
            bind = set_gru_bindings

        bind(
            gen, step_idx, in_eparams,
            out_eparams, cname, node, qrec,
            compressed=cls.check_compressed_in(gen.G, node),
            dyn_quant=qrec.cache.get("dyn_quant")
        )
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        if qrec.in_qs[0].dtype not in [bfloat16, np.float16, np.float32]:
            return False
        gen.kernels.append(
            RNNFP16Kernel(
                node.name, cname, node, qrec, gen_ctrl=node.get_gen_ctrl(),
                compress=cls.check_compressed_in(gen.G, node),
                dyn_quant=qrec.cache.get("dyn_quant")
            )
        )
        return True


def set_lstm_bindings(
        gen, step_idx, in_eparams, out_eparams, cname,
        rnn_params, rnn_q, compressed=None, dyn_quant=False,
    ):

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
            "int8", "S%s_CellInternal01" % step_idx))
        gen.locals.append(LocalArgInfo(
            "int8", "S%s_StateInternal01" % step_idx))

    if num_seq > 2:
        gen.locals.append(LocalArgInfo(
            "int8", "S%s_CellInternal02" % step_idx))
        gen.locals.append(LocalArgInfo(
            "int8", "S%s_StateInternal02" % step_idx))

    if isinstance(i_state_eparams.creating_node, ConstantInputNode):
        reset_name = (i_state_eparams.creating_node.reset_name
                      if not rnn_params.rnn_states_as_inputs else
                      f"{rnn_params.name}_Reset")
    else:
        reset_name = None
    args = [
        GNodeArgEdge(c_state_eparams, direction="GNA_INOUT"),
        GNodeArgEdge(i_state_eparams, direction="GNA_INOUT"),
        GNodeArgEdge("S%s_CellInternal01" % step_idx, alias=c_state_eparams,
                     direction="GNA_INOUT") if num_seq > 1 else NoArg(),
        GNodeArgEdge("S%s_StateInternal01" % step_idx, alias=i_state_eparams,
                     direction="GNA_INOUT") if num_seq > 1 else NoArg(),
        GNodeArgEdge("S%s_CellInternal02" % step_idx, alias="S%s_CellInternal01" %
                     step_idx, direction="GNA_INOUT") if num_seq > 2 else NoArg(),
        GNodeArgEdge("S%s_StateInternal02" % step_idx, alias="S%s_CellInternal01" %
                     step_idx, direction="GNA_INOUT") if num_seq > 2 else NoArg(),
        GNodeArgEdge(in_eparams[0]),
        GNodeArgEdge(in_eparams[names['r_2_f_w']]),
        GNodeArgEdge(in_eparams[names['f_b']]),
        GNodeArgEdge(in_eparams[names['r_2_i_w']]),
        GNodeArgEdge(in_eparams[names['i_b']]),
        GNodeArgEdge(in_eparams[names['r_2_c_w']]),
        GNodeArgEdge(in_eparams[names['c_b']]),
        GNodeArgEdge(in_eparams[names['r_2_o_w']]),
        GNodeArgEdge(in_eparams[names['o_b']]),
        GNodeArgEdge(out_eparams[0], direction="GNA_OUT"),
        GArgName(reset_name) if reset_name else Imm(0)
    ]
    if dyn_quant:
        args.append(GNodeArgNode(rnn_params, WSCALES))
    if compressed:
        weight_node = in_eparams[names['r_2_f_w']].creating_node
        args.append(GNodeArgNamed(gen.luts[weight_node.compressed_value.name]))
    gen.bindings.append(NodeBindingList(cname, *args, node_weight=rnn_params.at_options.sort_node_weight))


def set_rnn_bindings(
        gen, step_idx, in_eparams, out_eparams, cname,
        rnn_params, rnn_q, compressed=None, dyn_quant=False,
    ):
    if dyn_quant:
        raise NotImplementedError("Not supported dyn quant")
    names = rnn_params.get_name_indexes()

    gen.bindings.append(
        CommentBindingList("Node {} inq {} weightsq {} outq {} biasesq {}", cname,
                           rnn_q.in_qs[0], rnn_q.in_qs[names['r_2_i_w']],
                           rnn_q.out_qs[0], rnn_q.in_qs[names['i_b']])
    )
    num_seq = num_sequences(rnn_params)
    if num_seq > 1:
        gen.locals.append(LocalArgInfo(
            "int8", "S%s_StateInternal01" % step_idx))

    if num_seq > 2:
        gen.locals.append(LocalArgInfo(
            "int8", "S%s_StateInternal02" % step_idx))

    i_state_eparams = in_eparams[names['i_state']]
    if isinstance(i_state_eparams.creating_node, ConstantInputNode):
        reset_name = (i_state_eparams.creating_node.reset_name
                      if not rnn_params.rnn_states_as_inputs else
                      f"{rnn_params.name}_Reset")
    else:
        reset_name = None
    args = [
        GNodeArgEdge(i_state_eparams, direction="GNA_INOUT"),
        GNodeArgEdge("S%s_StateInternal01" % step_idx, alias=i_state_eparams,
                     direction="GNA_INOUT") if num_seq > 1 else NoArg(),
        GNodeArgEdge("S%s_StateInternal02" % step_idx, alias="S%s_CellInternal01" %
                     step_idx, direction="GNA_INOUT") if num_seq > 2 else NoArg(),
        GNodeArgEdge(in_eparams[0]),
        GNodeArgEdge(in_eparams[names['r_2_i_w']]),
        GNodeArgEdge(in_eparams[names['i_b']]),
        GNodeArgEdge(out_eparams[0], direction="GNA_OUT"),
        GArgName(reset_name) if reset_name else Imm(0)
    ]
    if compressed:
        weight_node = in_eparams[names['r_2_i_w']].creating_node
        args.append(GNodeArgNamed(gen.luts[weight_node.compressed_value.name]))
    gen.bindings.append(NodeBindingList(cname, *args, node_weight=rnn_params.at_options.sort_node_weight))

def set_gru_bindings(
        gen, step_idx, in_eparams, out_eparams, cname,
        rnn_params, rnn_q, compressed=None, dyn_quant=False,
    ):
    names = rnn_params.get_name_indexes()

    gen.bindings.append(
        CommentBindingList("Node {} inq {} outq {}", cname,
                           rnn_q.in_qs[0],
                           rnn_q.out_qs[0])
    )
    num_seq = num_sequences(rnn_params)
    if num_seq > 1:
        gen.locals.append(LocalArgInfo(
            "int8", "S%s_StateInternal01" % step_idx))

    if num_seq > 2:
        gen.locals.append(LocalArgInfo(
            "int8", "S%s_StateInternal02" % step_idx))

    i_state_eparams = in_eparams[names['h_state']]
    if isinstance(i_state_eparams.creating_node, ConstantInputNode):
        reset_name = (i_state_eparams.creating_node.reset_name
                      if not rnn_params.rnn_states_as_inputs else
                      f"{rnn_params.name}_Reset")
    else:
        reset_name = None
    args = [
        GNodeArgEdge(i_state_eparams, direction="GNA_INOUT"),
        GNodeArgEdge("S%s_StateInternal01" % step_idx, alias=i_state_eparams,
                        direction="GNA_INOUT") if num_seq > 1 else NoArg(),
        GNodeArgEdge("S%s_StateInternal02" % step_idx, alias="S%s_CellInternal01" %
                        step_idx, direction="GNA_INOUT") if num_seq > 2 else NoArg(),
        GNodeArgEdge(in_eparams[0]),
        GNodeArgEdge(in_eparams[names['r_2_r_w']]),
        GNodeArgEdge(in_eparams[names['r_b']]),
        GNodeArgEdge(in_eparams[names['r_2_z_w']]),
        GNodeArgEdge(in_eparams[names['z_b']]),
        GNodeArgEdge(in_eparams[names['r_2_h_w']]),
        GNodeArgEdge(in_eparams[names['w_h_b']]),
        GNodeArgEdge(in_eparams[names['r_h_b']]),
        GNodeArgEdge(out_eparams[0], direction="GNA_OUT"),
        GArgName(reset_name) if reset_name else Imm(0)
    ]
    if dyn_quant:
        args.append(GNodeArgNode(rnn_params, WSCALES))
    if compressed:
        weight_node = in_eparams[names['r_2_r_w']].creating_node
        args.append(GNodeArgNamed(gen.luts[weight_node.compressed_value.name]))
    gen.bindings.append(NodeBindingList(cname, *args, node_weight=rnn_params.at_options.sort_node_weight))


class RNNFP16Kernel(NewAutoTilerKernel):
    CALL_TEMPLATE = """// generator for {node_name}
{kname}("{cname}", {gen_ctrl},
                       {n_cells}, {k0}, {k1}, {n_states},
                       {n_inputs}, 0, {revert});
"""
    CALL_TEMPLATE_BATCHED = """// generator for {node_name}
{kname}("{cname}", {gen_ctrl},
                       {n_batches}, {n_cells}, {k0}, {k1}, {n_states},
                       {n_inputs}, 0, {revert});
"""

    def __init__(self, node_name, cname, rnn_params, rnn_qrec, gen_ctrl=None, compress=None, dyn_quant=False):
        gen_ctrl = get_gen_ctrl_argtype(
            gen_ctrl, cname, rnn_qrec.in_qs[0].dtype)

        if compress:
            gen_ctrl.compressed_input_bits = compress

        if not rnn_params.hard_act:
            gen_ctrl.rnn_use_hardact = 0
        if not rnn_params.rnn_same_inout_scale:
            gen_ctrl.rnn_same_inout_scale = 0

        if rnn_qrec.cache.get("internal_dtype") == np.float32:
            gen_ctrl.internal_datasize = 4

        dyn_quant_str = "DynQ" if dyn_quant else ""
        self.batched = "Batched" if rnn_params.n_batches > 1 else ""
        if isinstance(rnn_params, RNNNode):
            if self.batched:
                raise NotImplementedError("batched RNN not implemented")
            kname = f"RNN_Stack{dyn_quant_str}_fp16"
        elif isinstance(rnn_params, LSTMNode):
            kname = f"LSTM_Stack{self.batched}{dyn_quant_str}_fp16"
        elif isinstance(rnn_params, GRUNode):
            if self.batched:
                raise NotImplementedError("batched GRU not implemented")
            kname = f"GRU_Stack{dyn_quant_str}_fp16"
            if not rnn_params.linear_before_reset:
                # gen_ctrl.linear_before_reset = 0
                raise ValueError(
                    f"In {rnn_params.name} linear_before_reset == 0 not supported by the Autotiler kernels")
        else:
            raise ValueError("unknown RNN parameter type")

        attrs = {
            'kname': kname,
            'n_batches': rnn_params.n_batches,
            'n_cells': rnn_params.n_cells,
            'n_states': rnn_params.n_states,
            'n_inputs': rnn_params.n_inputs,
            'k0': rnn_params.n_input_cells,
            'k1': rnn_params.n_output_cells,
            'revert': 1 if rnn_params.revert else 0,
        }

        extra_attrs = {
            'cname': cname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)

    def get_template(self):
        if self.batched:
            return self.CALL_TEMPLATE_BATCHED
        else:
            return self.CALL_TEMPLATE