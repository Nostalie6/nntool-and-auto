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
from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.bindings import (CommentBindingList, GNodeArgEdge, GNodeArgNamed,
                                 GNodeArgNode, NodeBindingList)
from nntool.generation.generators.compression_mixin import CompressionMixin
from nntool.generation.generators.general.gen_ctrl_utils import get_gen_ctrl_argtype
from nntool.generation.generators.helpers.global_names import CUSTOM_INFOS, WSCALES
from nntool.generation.generators.general.autotiler_kernel import NewAutoTilerKernel
from nntool.generation.generators.generator_base import (GeneratorBase, NotImplementedAtGeneratorError, ktype,
                                                      paramstype)
from nntool.generation.generators.helpers.fusions import (custom_activation_infos,
                                                       decompose_fusions,
                                                       gen_activation_attrs)
from nntool.generation.helpers.gen_scales import gen_wscales
from nntool.graph.types import LinearNode, LinearFusionNode
from nntool.graph.types.activations import ActivationNodeBase
from nntool.graph.types.expression_fusion import ExpressionFusionNode

LOG = logging.getLogger(__name__)


@paramstype(LinearFusionNode, LinearNode)
@ktype('float')
class LinearActFloatGenerator(GeneratorBase, CompressionMixin):

    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        fqrec = qrec
        if isinstance(pnode, LinearFusionNode) and isinstance(fnode, LinearNode) and pnode.fusion_type == "linear_active":
            cnodes, quants = decompose_fusions(
                gen.G, pnode, LinearNode, (ExpressionFusionNode, ActivationNodeBase))
            if not cnodes:
                return False
            (linear_node, act_node), (_, act_qrec) = cnodes, quants
            custom_activation_infos(gen, pnode, linear_node, act_node, act_qrec)
            fqrec = quants[0]
        else:
            fnode = pnode
        if fqrec.cache.get("dyn_quant"):
            gen_wscales(gen, pnode, fnode, fqrec.cache.get("mul_biases_q"))
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        step_idx = node.step_idx
        node_weight = node.at_options.sort_node_weight
        if isinstance(node, LinearNode):
            set_fc_bindings(
                gen, step_idx, in_eparams,
                out_eparams, cname, node,
                compressed=cls.check_compressed_in(gen.G, node),
                dyn_quant=qrec.cache.get("dyn_quant"),
                node_weight=node_weight
            )
        elif isinstance(node, LinearFusionNode):
            cnodes, quants = decompose_fusions(
                gen.G, node, LinearNode, (ExpressionFusionNode, ActivationNodeBase))
            if not cnodes:
                return False
            (linear_node, act_node), (_, act_qrec) = cnodes, quants
            if isinstance(act_node, ExpressionFusionNode):
                qfunc_col = act_qrec.cache['qfunc_col']
                infos = qfunc_col.infos
                custom_infos = infos and infos[0].values
                extra_inputs = qfunc_col.constant_buffer_names if qfunc_col.constant_buffer_names else None
            else:
                custom_infos = None
                extra_inputs = None
            set_fc_bindings(
                gen, step_idx, in_eparams, out_eparams,
                cname, linear_node, has_custom=custom_infos,
                compressed=cls.check_compressed_in(gen.G, node),
                extra_inputs=extra_inputs,
                dyn_quant=quants[0].cache.get("dyn_quant"),
                node_weight=node_weight
            )
        else:
            return False
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        if isinstance(node, LinearNode):
            if qrec.in_qs[0].dtype not in [bfloat16, np.float16, np.float32]:
                return False
            gen.kernels.append(
                LinearActFP16Kernel(
                    node.name, cname, node, qrec, None, None, gen_ctrl=node.get_gen_ctrl(),
                    compress=cls.check_compressed_in(gen.G, node))
            )
        elif isinstance(node, LinearFusionNode) and node.fusion_type == "linear_active":
            cnodes, quants = decompose_fusions(
                gen.G, node, LinearNode, (ExpressionFusionNode, ActivationNodeBase))
            if not cnodes:
                return False
            (linear_node, act_node), (linear_qrec, act_qrec) = cnodes, quants
            if linear_qrec.in_qs[0].dtype not in [bfloat16, np.float16, np.float32]:
                return False
            gen.kernels.append(
                LinearActFP16Kernel(
                    node.name, cname, linear_node, linear_qrec, act_node, act_qrec, gen_ctrl=node.get_gen_ctrl(),
                    compress=cls.check_compressed_in(gen.G, node))
            )
        else:
            return False
        return True


def set_fc_bindings(gen, step_idx, in_eparams, out_eparams, cname,
                    params, has_custom=False, compressed=None,
                    extra_inputs=None, dyn_quant=False,
                    node_weight=0):
    del step_idx
    gen.bindings.append(
        CommentBindingList(f"Node {params.name}")
    )
    args = [GNodeArgEdge(in_eparams[0]),
            GNodeArgEdge(in_eparams[1]),
            GNodeArgEdge(in_eparams[2]),
            GNodeArgEdge(out_eparams[0], "GNA_OUT")]
    if has_custom:
        args.append(GNodeArgNode(params, CUSTOM_INFOS))
    if dyn_quant:
        args.append(GNodeArgNode(params, WSCALES))

    if extra_inputs:
        for input_name in extra_inputs:
            args.append(GNodeArgNamed(input_name))
    if compressed:
        weight_node = in_eparams[1].creating_node
        args.append(GNodeArgNamed(gen.luts[weight_node.compressed_value.name]))

    gen.bindings.append(
        NodeBindingList(cname, *args, node_weight=node_weight))


class LinearActFP16Kernel(NewAutoTilerKernel):
    CALL_TEMPLATE = """// generator for {node_name}
CNN_LinearAct{dyn_q_str}_fp16("{cname}", {gen_ctrl},
                  {in_feat}, {out_feat},
                  KOP_LINEAR, {kop_act});
"""
    def __init__(self, node_name, cname, linear_params, linear_qrec, act_params, act_qrec, gen_ctrl=None, compress=0):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, linear_qrec.in_qs[0].dtype)

        if compress:
            gen_ctrl.compressed_input_bits = compress

        if linear_qrec.cache.get("dyn_quant"):
            if linear_qrec.in_qs[0].dtype not in [np.float32]:
                raise NotImplementedAtGeneratorError("dynamic quantization is only supported in float32 dtype", node=linear_params)

        in_dim = linear_params.in_dims[0]
        out_dim = linear_params.out_dims[0]

        attrs = gen_activation_attrs(
            act_params,
            act_qrec,
            gen_ctrl)

        attrs.update({
            'in_feat': in_dim.size(),
            'out_feat': out_dim.size(),
            'dyn_q_str': "DynQ" if linear_qrec.cache.get("dyn_quant") else "",
        })

        extra_attrs = {
            'cname': cname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
