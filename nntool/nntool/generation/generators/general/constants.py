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

from functools import partial
from itertools import chain
import logging
import os

import numpy as np
from bitstring import BitArray
from nntool.generation.at_types.constant_info import ConstantInfo
from nntool.generation.at_types.tc_arg_info import (GlobalArgInfo,
                                                    GlobalResetArgInfo,
                                                    InputArgInfo)
from nntool.generation.gen_utils import ModelGenerationInternalError
from nntool.generation.generators.generator_base import (GeneratorBase,
                                                         paramstype)
from nntool.graph.types import ConstantInputNode
from nntool.graph.types.fusions import (ConvFusionNode, LinearFusionNode,
                                        MatMulOpFusionNode)
from nntool.utils.numpy_helpers import interleave, packbits

LOG = logging.getLogger(__name__)

def reverse_bits(length, x):
    res = 0
    for i in range(length):
        if x & (1<<i):
            res |= (1<<(length-i-1))
    return res

class CodePacker():
    def __init__(self, bits, sparse) -> None:
        self._buf = []
        self._bit = 0
        self._byte = 0
        self._bits = bits
        self._sparse = sparse

    def reset(self):
        self._buf = []
        self._bit = 0
        self._byte = 0

    def write_bit(self, val):
        if val:
            self._byte |= (1<<self._bit)
        self._bit += 1
        if self._bit > 7:
            self._buf.append(self._byte)
            self._byte = self._bit = 0

    def write_index(self, val):
        for i in range(self._bits):
            self.write_bit(val&(1<<i))

    def write_codes(self, codes):
        self.reset()
        for code in codes:
            if self._sparse:
                if code == 0:
                    self.write_bit(0)
                    continue
                self.write_bit(1)
            self.write_index(code)
        if self._bit:
            self._buf.append(self._byte)
        return np.array(self._buf, dtype=np.uint8)

@paramstype(ConstantInputNode)
class GenConstantInputParameters(GeneratorBase):
    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        qtype = qrec.out_qs[0]
        if qtype.attr.dont_generate_value:
            return True
        # the name cache will be updated when all the edges are analysed by local_generator
        # the name of the constant is attached to the output edge so find it
        out_edge = gen.hidden_graph.out_edges(pnode.name)[0]
        eparams = out_edge.params
        cname = gen.naming_convension.get_edge_name(eparams.creating_node,
                                                    eparams.creating_step,
                                                    eparams.edge_type,
                                                    eparams.edge_order)
        if not pnode.is_constant:
            # This is an initializer which may have a reset
            if pnode.reset_name and not next((tc for tc in gen.globals
                                              if tc.arg_name == pnode.reset_name), None):
                gen.globals.append(GlobalResetArgInfo(
                    pnode.reset_name, 'AT_MEM_L2', 'AT_MEM_UNDEF'))
            if pnode.is_global:
                home_location = gen.opts['default_input_home_location']
                exec_location = gen.opts['default_input_exec_location']
                gen.globals.append(InputArgInfo(qtype.ctype, cname,
                                                home_location=home_location,
                                                exec_location=exec_location,
                                                allocate=pnode.at_options.allocate,
                                                is_inout=pnode.is_mutated))
        elif pnode.is_global:
            # file_name = os.path.join(gen.opts['tensor_directory'],
            #                          cname+".tensor")
            file_name = f"{cname}.tensor"
            if pnode.is_compressed and pnode.use_compressed:
                if (qtype.attr.interleaved_values or
                    qtype.attr.resize or
                    qtype.attr.bit_pack or
                        qtype.attr.ne16_biases):
                    raise ValueError('Internal error for compressed value')
                codes = [pnode.compressed_value.codes]
                if qtype.attr.concatenated_nodes:
                    codes += [gen.G[conc_node].compressed_value.codes
                              for conc_node in qtype.attr.concatenated_nodes]
                codes = np.hstack(tuple(codes))
                codebook = pnode.compressed_value.codebook.flatten()
                lut_bits = pnode.compressed_value.bits
                codebook = np.array(codebook, dtype=qtype.dtype)
                packed_values = CodePacker(lut_bits, pnode.compressed_value.sparse).write_codes(codes.flatten())
                lut_filename = f'{file_name}_Codebook'
                const_info = ConstantInfo(
                    file_name,
                    qtype,
                    contents=packed_values,
                    numeric_format="fixed",
                    lut_filename=f'{file_name}_Codebook',
                    lut_contents=codebook,
                    lut_bits=lut_bits,
                    lut_sparse_idx=1 << lut_bits if pnode.compressed_value.sparse else None)
                if pnode.compressed_value.name not in gen.luts:
                    lut_cname = f'{cname}_Codebook'
                    gen.luts[pnode.compressed_value.name] = lut_cname
                    lut_const_info = ConstantInfo(
                        lut_filename,
                        qtype,
                        contents=codebook,
                        numeric_format="fixed")
                    gen.globals.append(GlobalArgInfo(qtype.ctype, lut_cname,
                                                     gen.opts['default_global_home_location'],
                                                     gen.opts['default_global_exec_location'],
                                                     const_info=lut_const_info))

            else:
                explicit_filesize = None
                value = pnode.value_as(qtype, generation=True)

                if qtype.attr.concatenated_nodes:
                    values = [value]
                    concatenated_nodes = [gen.G[node_name]
                                          for node_name in qtype.attr.concatenated_nodes]
                    concated_qrecs = [gen.G.quantization.get(pn.name)
                                      for pn in concatenated_nodes]
                    for other_node, concated_qrec in zip(concatenated_nodes, concated_qrecs):
                        values += [other_node.value_as(
                            concated_qrec.out_qs[0], generation=True)]
                    value = np.hstack(tuple(values))
                elif qtype.attr.interleaved_values:
                    value = interleave(value, *qtype.attr.interleaved_values)

                if qtype.attr.resize:
                    padding = tuple((0, new-orig)
                                    for orig, new in zip(*qtype.attr.resize))
                    value = np.pad(value, padding)
                elif qtype.attr.ne16_conv_im2col:
                    explicit_filesize = value.size
                    # value = value.reshape(value.shape[0], -1)
                    # pad = ((value.shape[-1] + qtype.attr.ne16_conv_im2col - 1) // qtype.attr.ne16_conv_im2col) * qtype.attr.ne16_conv_im2col
                    # value = np.pad(value, ((0, 0), (0, pad-value.shape[-1])), constant_values=qtype.zero_point)

                if qtype.attr.bit_pack and qtype.attr.bit_pack != 8:
                    # pack value into qtype.attr.bit_pack bit items. Requires uint8 input
                    assert value.dtype == np.uint8, "bit pack only works on uint8 datatypes"
                    value = packbits(value, qtype.attr.bit_pack)

                if qtype.attr.ne16_biases:
                    to_node = gen.hidden_graph.out_edges(pnode.name)[0].to_node
                    if isinstance(to_node, (ConvFusionNode, LinearFusionNode, MatMulOpFusionNode)):
                        cnodes = to_node.contained_nodes()
                        quants = [gen.G.quantization[(
                            to_node.name, fnode.name)] for fnode in cnodes]
                        filter_qrec = quants[0]
                    else:
                        filter_qrec = gen.G.quantization[to_node.name]
                    if 'mul_biases_q' not in filter_qrec.cache:
                        raise ModelGenerationInternalError(
                            f"mul_biases_q not found in qrec for {to_node.name}")
                    mul_qbiases = filter_qrec.cache['mul_biases_q'].qbiases
                    mul_qnorms = filter_qrec.cache['mul_biases_q'].qnorms
                    value = np.where(mul_qnorms > 0,
                                     value * mul_qbiases +
                                     (1 << (mul_qnorms-1).astype(np.int32)),
                                     value * mul_qbiases)

                const_info = ConstantInfo(file_name, qtype, contents=value,
                                          numeric_format="fixed",
                                          explicit_filesize=explicit_filesize)
            gen.globals.append(GlobalArgInfo(qtype.ctype, cname,
                                             gen.opts['default_global_home_location'],
                                             gen.opts['default_global_exec_location'],
                                             const_info=const_info,
                                             force_stop_l1_promotion=node.at_options.force_stop_l1_promotion))
        return True
