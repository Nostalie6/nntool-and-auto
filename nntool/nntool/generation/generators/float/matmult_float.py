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
from bfloat16 import bfloat16

from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.bindings import (CommentBindingList, GNodeArgEdge, GNodeArgNamed, GNodeArgNode,
                                 NodeBindingList)
from nntool.generation.generators.compression_mixin import CompressionMixin
from nntool.generation.generators.general.gen_ctrl_utils import get_gen_ctrl_argtype
from nntool.generation.generators.helpers.global_names import CUSTOM_INFOS
from nntool.generation.generators.general.autotiler_kernel import NewAutoTilerKernel
from nntool.generation.generators.generator_base import (GeneratorBase, NotImplementedAtGeneratorError, ktype,
                                                      paramstype)
from nntool.generation.generators.helpers.fusions import custom_activation_infos, decompose_fusions, gen_activation_attrs
from nntool.generation.generators.mult8.matmul_mult8 import calculate_dimensions
from nntool.graph.types import MatMulOpFusionNode, MatMulOpNode, MatMulTransposedNode
from nntool.graph.types.activations import (ActivationNodeBase,
                                     ReluNode)
from nntool.graph.types.expression_fusion import ExpressionFusionNode

LOG = logging.getLogger(__name__)

SUPPORTED_FLOAT_QTYPES = [bfloat16, np.float16, np.float32]

@paramstype(MatMulOpFusionNode, MatMulOpNode)
@ktype("float")
class MatMulFloatGenerator(GeneratorBase, CompressionMixin):

    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        if isinstance(pnode, MatMulOpFusionNode) and isinstance(fnode, MatMulOpNode):
            cnodes, quants = decompose_fusions(
                gen.G, pnode, MatMulOpNode, (ExpressionFusionNode, ActivationNodeBase))
            if not cnodes:
                return False
            (linear_node, act_node), (_, act_qrec) = cnodes, quants
            custom_activation_infos(
                gen, pnode, linear_node, act_node, act_qrec)
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        if isinstance(node, MatMulOpFusionNode):
            cnodes, quants = decompose_fusions(
                gen.G, node, MatMulOpNode, (ExpressionFusionNode, ActivationNodeBase))
            if not cnodes:
                return False
            (_, act_node), (_, act_qrec) = cnodes, quants
            if isinstance(act_node, ExpressionFusionNode):
                qfunc_col = act_qrec.cache['qfunc_col']
                infos = qfunc_col.infos
                custom_infos = infos and infos[0].values
                extra_inputs = qfunc_col.constant_buffer_names if qfunc_col.constant_buffer_names else None
            else:
                custom_infos = None
                extra_inputs = None
        else:
            custom_infos = None
            extra_inputs = None

        if len(node.in_dims) == 3:
            gen.bindings.append(
                CommentBindingList("Node {} inq1 {} inq2 {} outq {} biasesq {}", cname,
                                   qrec.in_qs[0], qrec.in_qs[1], qrec.out_qs[0], qrec.in_qs[2])
            )
            bindings = [
                GNodeArgEdge(in_eparams[1]),
                GNodeArgEdge(in_eparams[0]),
                GNodeArgEdge(in_eparams[2]),
                GNodeArgEdge(out_eparams[0], direction="GNA_OUT")
            ]
        else:
            gen.bindings.append(
                CommentBindingList("Node {} inq1 {} inq2 {} outq {}", cname,
                                   qrec.in_qs[0], qrec.in_qs[1], qrec.out_qs[0])
            )
            bindings = [
                GNodeArgEdge(in_eparams[1]),
                GNodeArgEdge(in_eparams[0]),
                GNodeArgEdge(out_eparams[0], direction="GNA_OUT")
            ]
        if custom_infos:
            bindings.append(GNodeArgNode(node, CUSTOM_INFOS))
        if extra_inputs:
            for input_name in extra_inputs:
                bindings.append(GNodeArgNamed(input_name))

        if cls.check_compressed_in(gen.G, node):
            compressed_inputs = cls.which_compressed_int(gen.G, node)
            for compressed_input in compressed_inputs:
                bindings.append(GNodeArgNamed(gen.luts[compressed_input.compressed_value.name]))

        gen.bindings.append(
            NodeBindingList(cname, *bindings, node_weight=node.at_options.sort_node_weight)
        )
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        if isinstance(node, MatMulOpNode):
            gen.kernels.append(
                MatMulFloatKernel(
                    node.name, cname, node, qrec, None, None,
                    gen_ctrl=node.get_gen_ctrl(),
                    compress=cls.check_compressed_in(gen.G, node))
            )
        elif isinstance(node, MatMulOpFusionNode):
            cnodes, quants = decompose_fusions(
                gen.G, node, MatMulOpNode, (ExpressionFusionNode, ActivationNodeBase))
            if not cnodes:
                return False
            (matmul_node, act_node), (matmul_qrec, act_qrec) = cnodes, quants
            gen.kernels.append(
                MatMulFloatKernel(
                    node.name, cname, matmul_node, matmul_qrec, act_node, act_qrec,
                    gen_ctrl=node.get_gen_ctrl(),
                    compress=cls.check_compressed_in(gen.G, node))
            )
        else:
            return False
        return True

def reduce2d(shape):
    while len(shape) > 2 and shape[0] == 1:
        shape = shape[1:]
    return shape


class MatMulFloatKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = """
// generator for {node_name}
CNN_BatchedMatMulAct_fp16("{cname}", {gen_ctrl}, 
                          {batch_size}, /* NBatches */
                          {ColM1}, {LineM1}, /* W1, H1 */
                          {ColM2}, {LineM2}, /* W2, H2 */
                          {Width}, {Height}, {Scx}, {Scy}, /* w, h, strides (used only for im2col convs) */
                          {kop_matmul}, {kop_act});
"""

    def __init__(self, node_name, cname, params, params_qrec, act_params, act_qrec, gen_ctrl=None, compress=None):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, params_qrec.in_qs[0].dtype)

        if compress:
            gen_ctrl.compressed_input_bits = compress

        if isinstance(act_params, ReluNode) and act_params.upper_bound:
            gen_ctrl.ReluN = act_params.upper_bound

        if params_qrec.cache.get("dyn_quant"):
            raise NotImplementedAtGeneratorError("dynamic quantization is only supported for linear layers not matmuls", node=params)

        height_1, width_1, height_2, width_2, batch_size = calculate_dimensions(
            node_name, params)

        in_dims = params.in_dims
        matop = "KOP_MATMUL" if len(in_dims) > 2 else "KOP_MATMUL_NOBIAS"
        if isinstance(params, MatMulTransposedNode):
            matop += '_TRANSPOSED'
            height_2, width_2 = width_2, height_2

        attrs = {
            'ColM1': width_1,
            'LineM1': height_1,
            'ColM2': width_2,
            'LineM2': height_2,
            'batch_size': batch_size,
            'Width': 0,
            'Height': 0,
            'Scx': 1,
            'Scy': 1,
            'kop_matmul': matop,
        }

        attrs.update(gen_activation_attrs(
            act_params,
            act_qrec,
            gen_ctrl))

        extra_attrs = {
            'cname': cname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
