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
from functools import reduce

import numpy as np
from bfloat16 import bfloat16
from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.bindings import (CommentBindingList, GNodeArgEdge, GNodeArgNamed,
                                        NodeBindingList)
from nntool.generation.generators.general.gen_ctrl_utils import get_gen_ctrl_argtype
from nntool.generation.generators.general.autotiler_kernel import \
    NewAutoTilerKernel
from nntool.generation.generators.generator_base import (GeneratorBase, ktype,
                                                         paramstype)
from nntool.generation.generators.compression_mixin import CompressionMixin
from nntool.generation.generators.helpers.fusions import gen_activation_attrs
from nntool.graph.types import (ActivationFusionNode, BroadcastableActivationFusionNode,
                                MatrixAddNode)

LOG = logging.getLogger(__name__)


@paramstype(MatrixAddNode, ActivationFusionNode, BroadcastableActivationFusionNode)
@ktype("float")
class MatAddSQ8Generator(GeneratorBase, CompressionMixin):

    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        if isinstance(node, (ActivationFusionNode, BroadcastableActivationFusionNode)):
            cnodes = node.contained_nodes()
            quants = [gen.G.quantization[(node.name, fnode.name)]
                      for fnode in cnodes]
            if isinstance(cnodes[0], MatrixAddNode):
                qrec = quants[0]
                out_q = quants[1]
            else:
                return False
        else:
            out_q = qrec

        gen.bindings.append(
            CommentBindingList("Node {} in1q {} in2q {} outq {}", cname,
                               qrec.in_qs[0], qrec.in_qs[1], out_q.out_qs[0])
        )
        args = [
            GNodeArgEdge(in_eparams[0]),
            GNodeArgEdge(in_eparams[1]),
            GNodeArgEdge(out_eparams[0], "GNA_OUT")
        ]
        if cls.check_compressed_in(gen.G, node):
            compressed_inputs = cls.which_compressed_int(gen.G, node)
            for compressed_input in compressed_inputs:
                args.append(GNodeArgNamed(gen.luts[compressed_input.compressed_value.name]))

        gen.bindings.append(
            NodeBindingList(cname, *args, node_weight=node.at_options.sort_node_weight)
        )
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        if isinstance(node, (ActivationFusionNode, BroadcastableActivationFusionNode)):
            cnodes = node.contained_nodes()
            cqrecs = [gen.G.quantization[(node.name, cn.name)] for cn in cnodes]
            if isinstance(cnodes[0], MatrixAddNode):
                if qrec.in_qs[0].dtype not in [bfloat16, np.float16]:
                    return False
                gen.kernels.append(
                    MatAddKernel(
                        node.name, cname, cnodes[0], cqrecs[0],
                        act_params=cnodes[1], act_qrec=cqrecs[1],
                        force_relu=gen.force_relu,
                        compress=cls.check_compressed_in(gen.G, node)
                    ))
                return True
            return False
        gen.kernels.append(
            MatAddKernel(
                node.name, cname, node, qrec,
                force_relu=gen.force_relu,
                compress=cls.check_compressed_in(gen.G, node)
            ))
        return True


def balanced_factors(num):
    factors = [(x, num//x) for x in range(2, int(num/2)+1) if num % x == 0]
    differences = [abs(x[0] - x[1]) for x in factors]
    min_idx = differences.index(min(differences))
    return factors[min_idx]


def make_three_dims(dims):
    if len(dims) == 1:
        factors = balanced_factors(dims[0])
        return (1, factors[0], factors[1])
    if len(dims) == 2:
        return (1, dims[0], dims[1])
    if len(dims) == 3:
        return dims
    prod = reduce(lambda x, y: x * y, dims[1:])
    factors = balanced_factors(prod)
    return (dims[0], factors[0], factors[1])


class MatAddKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = """
// generator for {node_name}
CNN_MatAddAct_fp16("{cname}", {gen_ctrl}, {feat}, {feat}, {width}, {height}, KOP_MATADD, {kop_act});
"""

    def __init__(self, node_name, cname, matadd_params, matadd_qrec, act_params=None, act_qrec=None, force_relu=True, compress=0, gen_ctrl=None):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, matadd_qrec.in_qs[0].dtype)

        if compress:
            gen_ctrl.compressed_input_bits = compress

        dimensions = make_three_dims(matadd_params.in_dims[0])

        attrs = {
            'feat': dimensions[0],
            'width': dimensions[1],
            'height': dimensions[2],
        }

        attrs.update(gen_activation_attrs(
            act_params,
            act_qrec,
            gen_ctrl,
            force_relu=force_relu))

        extra_attrs = {
            'cname': cname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
