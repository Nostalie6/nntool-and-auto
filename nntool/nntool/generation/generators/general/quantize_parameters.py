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

import logging

import numpy as np
#pylint: disable=no-name-in-module
from bfloat16 import bfloat16

from nntool.generation.at_types.constant_info import ConstantInfo
from nntool.generation.at_types.tc_arg_info import GlobalArgInfo
from nntool.generation.bindings import (CommentBindingList, GNodeArgEdge,
                                        GNodeArgNode, NodeBindingList)
from nntool.generation.gen_utils import at_bits
from nntool.generation.generators.general.autotiler_kernel import \
    NewAutoTilerKernel
from nntool.generation.generators.generator_base import (GeneratorBase,
                                                         paramstype)
from nntool.generation.generators.helpers.global_names import INFOS
from nntool.generation.helpers.gen_constant import gen_constant
from nntool.graph.types.misc import QuantizeNode
from nntool.quantization.qtype import QType

LOG = logging.getLogger(__name__)

def to_unsigned(dtype):
    if dtype == np.int8:
        return np.uint8
    if dtype == np.int16:
        return np.uint16
    return dtype

def float_dtype_names(dtype):
    if dtype == bfloat16:
        return "BFL"
    if dtype == np.float16:
        return "IFL"
    return "FL"

@paramstype(QuantizeNode)
class GenQuantizeNode(GeneratorBase):

    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        in_q = qrec.in_qs[0]
        out_q = qrec.out_qs[0]
        comment = f'in q: {in_q} out_q: {out_q}'
        kop = node.kernel_type
        if kop == 'KOP_CONVERT_FP_FP_ZEROPOINT':
            contents = np.array(list(node.zero_adjust.tobytes()) + ([0] * 7), dtype=np.uint8)
        elif kop == 'KOP_CONVERT_FP_FP' or kop == 'KOP_CONVERT_FL_FL':
            # no infos needed
            return True
        elif kop == 'KOP_CONVERT_FP_FP_SCALE':
            qbias = list(node.scale_adjust.qbiases.tobytes())
            qbias = qbias + [0] * (2 - len(qbias))
            qnorm = list(node.scale_adjust.qnorms.tobytes())
            zero_adjust = list(node.zero_adjust.tobytes())
            contents = np.array(zero_adjust + qbias + qnorm + [0], dtype=np.int8)
        elif kop == 'KOP_CONVERT_FL_FP':
            if (out_q.dtype in [np.uint16, np.int16]) and (in_q.dtype in [np.float16, bfloat16]):
                qbias = list((1.0/out_q.scale).astype(in_q.dtype).tobytes()) + [0, 0]
                zero_adjust = list(out_q.zero_point.astype(out_q.dtype).tobytes()) + [0, 0]
            else:
                qbias = list(node.scale_adjust.astype(np.float32).tobytes())
                zero_adjust = list(node.zero_adjust.astype(np.float32).tobytes())
            contents = np.array(zero_adjust + qbias, dtype=np.int8)
        elif kop == 'KOP_CONVERT_FP_FL':
            if (in_q.dtype in [np.uint16, np.int16]) and (out_q.dtype in [np.float16, bfloat16]):
                qbias = list(in_q.scale.astype(out_q.dtype).tobytes()) + [0, 0]
                zero_adjust = list(in_q.zero_point.astype(in_q.dtype).tobytes()) + [0, 0]
            else:
                qbias = list(node.scale_adjust.astype(np.float32).tobytes())
                zero_adjust = list(node.zero_adjust.astype(np.float32).tobytes())
            contents = np.array(zero_adjust + qbias, dtype=np.int8)
        else:
            raise ValueError(f"strange dtype change in {pnode.name}")
        cname, file_name = gen_constant(gen, pnode, pnode, INFOS)
        const_info = ConstantInfo(file_name, QType.Pow2(
            bits=8, q=0, signed=True), contents=contents)

        gen.globals.append(GlobalArgInfo("int8", cname,
                                         gen.opts['default_global_home_location'],
                                         gen.opts['default_global_exec_location'],
                                         const_info=const_info,
                                         comment=comment))

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        gen.bindings.append(
            CommentBindingList(
                f"Node {node.name} inq {qrec.in_qs[0]} outq {qrec.out_qs[0]}")
        )
        bindings = [
            GNodeArgEdge(in_eparams[0]),
            GNodeArgEdge(out_eparams[0], "GNA_OUT")]
        if node.kernel_type not in ['KOP_CONVERT_FP_FP', 'KOP_CONVERT_FL_FL']:
            bindings.append(GNodeArgNode(node, "infos"))
        gen.bindings.append(
            NodeBindingList(cname, *bindings, node_weight=node.at_options.sort_node_weight))
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        del in_eparams, out_eparams
        kop = node.kernel_type
        in_q = qrec.in_qs[0]
        out_q = qrec.out_qs[0]
        if kop == 'KOP_CONVERT_FL_FP':
            if in_q.dtype in [np.float16, bfloat16]:
                kop = f'KOP_CONVERT_{float_dtype_names(in_q.dtype)}_FP'
                if out_q.symmetric and out_q.dtype in [np.uint16, np.int16]:
                    kop = f'{kop}_SYM'
        elif kop == 'KOP_CONVERT_FP_FL':
            if out_q.dtype in [np.float16, bfloat16]:
                kop = f'KOP_CONVERT_FP_{float_dtype_names(out_q.dtype)}'
                if in_q.symmetric and in_q.dtype in [np.uint16, np.int16]:
                    kop = f'{kop}_SYM'
        elif kop == 'KOP_CONVERT_FL_FL':
            kop = f'KOP_CONVERT_{float_dtype_names(in_q.dtype)}_{float_dtype_names(out_q.dtype)}'
        gen.kernels.append(
            ConversionKernel(
                node.name, cname, at_bits(qrec.in_qs[0]), at_bits(qrec.out_qs[0]),
                node.in_dims[0].size(), kop)
        )
        return True


class ConversionKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = """
// generator for {node_name}
CNN_Convert("{cname}", {in_type}, {out_type}, {size}, {kop});
"""

    def __init__(self, node_name, cname, in_type, out_type, size, kop):
        attrs = {
            'in_type': in_type,
            'out_type': out_type,
            'size': size,
            'kop': kop,
        }

        extra_attrs = {
            'cname': cname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs)
