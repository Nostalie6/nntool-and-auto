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

import logging
import os

import numpy as np
from nntool.expressions.symbolic.symbol import ConstantBufferBase
from nntool.generation.at_types.constant_info import ConstantInfo
from nntool.generation.at_types.gen_ctrl import GenActivationExtraArgs, GenCtrl
from nntool.generation.at_types.tc_arg_info import GlobalArgInfo
from nntool.generation.bindings import (CommentBindingList,
                                        GNodeArgEdge, GNodeArgNamed,
                                        GNodeArgNode, NodeBindingList)
from nntool.generation.generators.compression_mixin import CompressionMixin
from nntool.generation.generators.general.autotiler_kernel import \
    NewAutoTilerKernel
from nntool.generation.generators.generator_base import (GeneratorBase, NotImplementedAtGeneratorError, ktype,
                                                         paramstype)
from nntool.generation.generators.helpers.act_infos import gen_act_infos
from nntool.generation.generators.helpers.fusions import (
    SQ8ActInfos, custom_activation_infos, gen_activation_attrs, gen_conv_attrs,
    gen_pool_attrs)
from nntool.generation.generators.helpers.global_names import (CUSTOM_INFOS,
                                                               INFOS,
                                                               MULSCALE,
                                                               MULSHIFT)
from nntool.generation.helpers.gen_constant import gen_constant
from nntool.generation.helpers.gen_scales import gen_scales
from nntool.graph.dim import PadDim
from nntool.graph.types import Conv2DNode, Conv2DBase, ConvFusionNode, TransposeConv2DNode
from nntool.graph.types.expression_fusion import ExpressionFusionNode
from nntool.quantization.multiplicative.scaling_qtypes import \
    MultMulBiasScaleQType
from nntool.quantization.qtype import QType

LOG = logging.getLogger(__name__)


def verify_scalar(arr):
    return [item.item() if isinstance(item, np.ndarray) else item for item in arr]



@paramstype(Conv2DBase, ConvFusionNode)
@ktype('scaled')
class ConvActGenerator(GeneratorBase, CompressionMixin):

    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        act_node, act_qrec = None, None
        if isinstance(pnode, Conv2DBase):
            if pnode.input_dilation:
                raise ValueError('input dilation is not supported in scaled kernels')
            gen_scales(gen, pnode, pnode, qrec)
            infos, infos_comment = {}, "no activation"
            filt_q = qrec
            fnode = pnode
        elif isinstance(pnode, ConvFusionNode) and isinstance(fnode, Conv2DBase):
            if fnode.input_dilation:
                raise ValueError('input dilation is not supported in scaled kernels')
            cnodes = pnode.contained_nodes()
            quants = [gen.G.quantization[(
                pnode.name, fnode.name)] for fnode in cnodes]
            filt_q = quants[0]
            gen_scales(gen, pnode, cnodes[0], quants[0])
            if pnode.fusion_type in ("conv_active_pool", "conv_active", "transconv_active"):
                act_node, act_qrec = cnodes[1], quants[1]
                infos, infos_comment = gen_act_infos(act_node, act_qrec)
            elif pnode.fusion_type == "conv_pool_active":
                act_node, act_qrec = cnodes[2], quants[2]
                infos, infos_comment = gen_act_infos(act_node, act_qrec)
            elif pnode.fusion_type == "conv_pool":
                infos, infos_comment = {}, "no activation"
        else:
            return False

        infos['BIASN'] = np.int8(0)  # BiasQ
        conv_mul_bias = filt_q.cache.get('mul_biases_q')
        infos['PRENORM'] = np.uint8(conv_mul_bias.pre_normalization if isinstance(
            conv_mul_bias, MultMulBiasScaleQType) else 0)

        if filt_q.cache.get('ne16'):
            infos['NE16_PADVAL'] = np.atleast_1d(
                filt_q.in_qs[0].zero_point).astype(filt_q.in_qs[0].dtype)
            infos['NE16_WOFFSET'] = - \
                np.array(filt_q.in_qs[1].zero_point).astype(np.int32)
            infos_len = 'NE16_DIM'
        else:
            infos_len = 'DIM'

        infos_encoder = SQ8ActInfos()
        contents, new_comment = infos_encoder.gen_infos_array(
            infos_len, **infos)
        comment = infos_comment + new_comment

        cname, file_name = gen_constant(gen, pnode, fnode, INFOS)
        const_info = ConstantInfo(file_name, QType.Pow2(
            bits=8, q=0, signed=True), contents=contents)
        gen.globals.append(GlobalArgInfo("int8", cname,
                                         gen.opts['default_global_home_location'],
                                         gen.opts['default_global_exec_location'],
                                         const_info=const_info,
                                         comment=comment))
        custom_activation_infos(gen, pnode, fnode, act_node, act_qrec)
        return True



    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        step_idx = node.step_idx
        node_weight = node.at_options.sort_node_weight
        if isinstance(node, Conv2DBase):
            set_conv_bindings(gen, step_idx, in_eparams,
                              out_eparams, cname, node, qrec,
                              compressed=cls.check_compressed_in(gen.G, node),
                              node_weight=node_weight)
        elif isinstance(node, ConvFusionNode):
            cnodes = node.contained_nodes()
            quants = [gen.G.quantization[(
                node.name, fnode.name)] for fnode in cnodes]
            if node.fusion_type in ("conv_active_pool", "conv_active", "transconv_active"):
                if isinstance(cnodes[1], ExpressionFusionNode):
                    qfunc_col = quants[1].cache['qfunc_col']
                    infos = qfunc_col.infos
                    custom_infos = infos and infos[0].values
                else:
                    custom_infos = None
                extra_inputs = [const.name for const in quants[1].extra_bindings if isinstance(const, ConstantBufferBase)]
                set_conv_bindings(gen, step_idx, in_eparams, out_eparams,
                                  cname, cnodes[0], quants[0], out_q=quants[1], has_custom=custom_infos,
                                  compressed=cls.check_compressed_in(gen.G, node),
                                  extra_inputs=extra_inputs,
                                  node_weight=node_weight)
            elif node.fusion_type == "conv_pool":
                set_conv_bindings(gen, step_idx, in_eparams, out_eparams,
                                  cname, cnodes[0], quants[0], out_q=quants[1],
                                  compressed=cls.check_compressed_in(gen.G, node),
                                  node_weight=node_weight)
            elif node.fusion_type == "conv_pool_active":
                if isinstance(cnodes[2], ExpressionFusionNode):
                    qfunc_col = quants[2].cache['qfunc_col']
                    infos = qfunc_col.infos
                    custom_infos = infos and infos[0].values
                else:
                    custom_infos = None
                extra_inputs = [const.name for const in quants[2].extra_bindings if isinstance(const, ConstantBufferBase)]
                set_conv_bindings(gen, step_idx, in_eparams, out_eparams,
                                  cname, cnodes[0], quants[0], out_q=quants[2], has_custom=custom_infos,
                                  compressed=cls.check_compressed_in(gen.G, node),
                                  extra_inputs=extra_inputs,
                                  node_weight=node_weight)
            else:
                return False
        else:
            return False
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        if isinstance(node, Conv2DBase):
            conv_kernel = cls.get_kernel(node, qrec)
            gen.kernels.append(conv_kernel(node.name, cname, node, qrec, None, None, None, None,
                                           force_relu=gen.force_relu, gen_ctrl=node.get_gen_ctrl(),
                                           compress=cls.check_compressed_in(gen.G, node)))
        elif isinstance(node, ConvFusionNode):
            cnodes = node.contained_nodes()
            quants = [gen.G.quantization[(
                node.name, fnode.name)] for fnode in cnodes]
            conv_kernel = cls.get_kernel(cnodes[0], quants[0])
            if node.fusion_type == "conv_active_pool":
                gen.kernels.append(conv_kernel(node.name, cname, cnodes[0], quants[0],
                                               cnodes[2], quants[2], cnodes[1], quants[1],
                                               force_relu=gen.force_relu, gen_ctrl=node.get_gen_ctrl(),
                                               compress=cls.check_compressed_in(gen.G, node)))
            elif node.fusion_type == "conv_pool_active":
                gen.kernels.append(conv_kernel(node.name, cname, cnodes[0], quants[0],
                                               cnodes[1], quants[1], cnodes[2], quants[2],
                                               force_relu=gen.force_relu, gen_ctrl=node.get_gen_ctrl(),
                                               compress=cls.check_compressed_in(gen.G, node)))
            elif node.fusion_type in ["conv_active", "transconv_active"]:
                gen.kernels.append(conv_kernel(node.name, cname, cnodes[0], quants[0],
                                               None, None, cnodes[1], quants[1],
                                               force_relu=gen.force_relu, gen_ctrl=node.get_gen_ctrl(),
                                               compress=cls.check_compressed_in(gen.G, node)))
            elif node.fusion_type == "conv_pool":
                gen.kernels.append(conv_kernel(node.name, cname, cnodes[0], quants[0],
                                               cnodes[1], quants[1], None, None,
                                               force_relu=gen.force_relu, gen_ctrl=node.get_gen_ctrl(),
                                               compress=cls.check_compressed_in(gen.G, node)))
            else:
                return False
        return True

    @classmethod
    def get_kernel(cls, conv_params, conv_qrec):
        is_grouped = not conv_params.is_depthwise_conv() and conv_params.is_grouped_conv()
        if conv_qrec.cache.get("ne16"):
            if is_grouped:
                raise NotImplementedError(
                        'No grouped kernel for NE16 is available')
            if isinstance(conv_params, TransposeConv2DNode):
                return TransposedConvKernelNE16
            return ConvPoolReluKernelNE16
        else:
            if isinstance(conv_params, TransposeConv2DNode):
                raise NotImplementedError('TransposedConv is only supported in NE16 and FP16, set use_ne16=True in the quantization pass')
            return ConvPoolReluKernelGroupedSQ8 if is_grouped else ConvPoolReluKernelSQ8


def set_conv_bindings(gen, step_idx, in_eparams, out_eparams, cname,
                      conv_params, conv_q, out_q=None, has_custom=False,
                      compressed=None, extra_inputs=None, node_weight=0):
    del step_idx
    if out_q is None:
        out_q = conv_q
    gen.bindings.append(
        CommentBindingList("Node {} inq {} weightsq {} outq {} biasesq {}", cname,
                           conv_q.in_qs[0], conv_q.in_qs[1], out_q.out_qs[0], conv_q.in_qs[2])
    )
    args = [GNodeArgEdge(in_eparams[0]),
            GNodeArgEdge(in_eparams[1]),
            GNodeArgEdge(in_eparams[2]),
            GNodeArgEdge(out_eparams[0], "GNA_OUT"),
            GNodeArgNode(conv_params, MULSCALE),
            GNodeArgNode(conv_params, MULSHIFT),
            GNodeArgNode(conv_params, INFOS)]
    if has_custom:
        args.append(GNodeArgNode(conv_params, CUSTOM_INFOS))
    if extra_inputs:
        for input_name in extra_inputs:
            args.append(GNodeArgNamed(input_name))
    if compressed:
        weight_node = in_eparams[1].creating_node
        args.append(GNodeArgNamed(gen.luts[weight_node.compressed_value.name]))

    gen.bindings.append(
        NodeBindingList(cname, *args, node_weight=node_weight))


class ConvPoolReluKernel(NewAutoTilerKernel):

    def __init__(self, node_name, cname, conv_params, conv_q, pool_params,
                 pool_q, act_params, act_q, force_relu, gen_ctrl=None, compress=0):
        if gen_ctrl is None:
            gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname

        if compress:
            gen_ctrl.compressed_input_bits = compress

        is_ne16 = conv_q.cache.get('ne16')
        ne16_im2col = conv_q.cache.get('ne16_im2col')
        ne16_preset_bias = conv_q.cache.get('ne16_preset_bias')
        hwc = False
        if not is_ne16 and conv_params.ker_in_order and conv_params.ker_in_order[0] == ["h", "w", "c"]:
            hwc = True
            gen_ctrl.hwc = 1
            if not conv_params.is_depthwise_conv() and conv_params.is_grouped_conv():
                raise NotImplementedAtGeneratorError("Grouped convolution are only supported in CHW, use fusions('separate_grouped_conv') to separate them into multiple convs")
        if ne16_im2col or \
            (not is_ne16 and not hwc and conv_params.filter_dim.h == 1 and
                conv_params.filter_dim.w == 1 and gen_ctrl.enableim2col is None):
            gen_ctrl.enableim2col = 1
        if conv_q.cache.get('ne16_cores_seq'):
            gen_ctrl.hwc = 1
        if ne16_preset_bias is not None:
            gen_ctrl.ne16_set_bias = int(ne16_preset_bias)

        in_q = filter_q = out_q = bias_q = None
        in_dim = out_dim = None
        pad_compatibilities = []

        in_dim = conv_params.in_dims[0]
        out_dim = conv_params.out_dims[0]

        attrs = {
            'in_feat': in_dim.c,
            'out_feat': out_dim.c,
            'in_width': in_dim.w,
            'in_height': in_dim.h,
        }

        attrs.update(gen_conv_attrs(conv_params, pad_compatibilities))

        filter_q = conv_q.in_qs[1]
        in_q = conv_q.in_qs[0]

        out_q = conv_q.out_qs[0]
        bias_q = conv_q.in_qs[2]
        pad_val = in_q.zero_point[0]

        attrs.update(gen_pool_attrs(pool_params, pad_compatibilities))
        if pool_params is not None:
            out_q = pool_q.out_qs[0]

        attrs.update(
            gen_activation_attrs(
                act_params,
                act_q,
                gen_ctrl,
                force_relu=force_relu))
        if act_params is not None:
            out_q = act_q.out_qs[0]

        if pad_compatibilities:
            reduction = PadDim.pad_compatibility_reduce(*pad_compatibilities,
                                                        "convolution padding is not compatible with pool padding")
            if not reduction[2]:  # default is balanced pad left
                at_pad_ctrl = next(i for i, v in enumerate(reduction) if v)
                LOG.debug("%s: generating pad control block", node_name)
                gen_ctrl.PadType = at_pad_ctrl

        # if conv_params is not None and conv_params.padding != 0:
        #     self.gen_ctrl.explicit_pad_conv = (conv_params.padding.l) | (conv_params.padding.r << 8) | (conv_params.padding.t << 16) | (conv_params.padding.b << 24)
        # if pool_params is not None and pool_params.padding != 0:
        #     self.gen_ctrl.explicit_pad_pool = (pool_params.padding.l) | (pool_params.padding.r << 8) | (pool_params.padding.t << 16) | (pool_params.padding.b << 24)

        in_size = in_q.dtype_bits//8 if in_q.signed else -in_q.dtype_bits//8
        out_size = out_q.dtype_bits//8 if out_q.signed else -out_q.dtype_bits//8

        gen_ctrl.input_datasize = in_size
        gen_ctrl.output_datasize = out_size

        attrs.update({
            'in_size': in_size,
            'out_size': out_size,
            'bias_size': bias_q.dtype_bits//8,
            'filter_bits': filter_q.bits,
            'pad_value': pad_val,
        })

        extra_attrs = {
            'cname': cname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)


class ConvPoolReluKernelNE16(ConvPoolReluKernel):
    CALL_TEMPLATE = """// generator for {node_name}
CNN_ConvolutionNE16("{cname}", {gen_ctrl},
                    {in_size}, {out_size}, {bias_size}, 1, {filter_bits},
                    {in_feat}, {out_feat}, {in_width}, {in_height},
                    {kop_conv}, {fcx}, {fcy}, {dcx}, {dcy}, {scx}, {scy}, {conv_pad}, {pad_value},
                    {kop_pool}, {fpx}, {fpy}, {dpx}, {dpy}, {spx}, {spy}, {pool_pad},
                    {kop_act});
"""


class ConvPoolReluKernelGroupedSQ8(ConvPoolReluKernel):
    CALL_TEMPLATE = """// generator for {node_name}
CNN_GroupedConvolutionPoolAct_SQ8("{cname}", {gen_ctrl},
                                    {group_in}, {group_out},
                                    {bias_size}, 1,
                                    {in_feat}, {out_feat}, {in_width}, {in_height},
                                    {kop_conv}, {fcx}, {fcy}, {dcx}, {dcy}, {scx}, {scy}, {conv_pad},
                                    {kop_pool}, {fpx}, {fpy}, {dpx}, {dpy}, {spx}, {spy}, {pool_pad},
                                    {kop_act});
"""
    def __init__(self, node_name, cname, conv_params, conv_q, pool_params,
                 pool_q, act_params, act_q, force_relu, gen_ctrl=None, compress=0):
        if gen_ctrl is None:
            gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname

        if act_params is not None:
            act_qtype = act_q.out_qs[0]
            if act_qtype.signed:
                gen_ctrl.output_datasize = act_qtype.length
            else:
                gen_ctrl.output_datasize = act_qtype.length * -1

        super().__init__(node_name, cname, conv_params, conv_q, pool_params,
                 pool_q, act_params, act_q, force_relu, gen_ctrl=gen_ctrl, compress=compress)


class ConvPoolReluKernelSQ8(ConvPoolReluKernel):
    CALL_TEMPLATE = """// generator for {node_name}
CNN_ConvolutionPoolAct_SQ8("{cname}", {gen_ctrl},
                           {bias_size}, 1,
                           {in_feat}, {out_feat}, {in_width}, {in_height},
                           {kop_conv}, {fcx}, {fcy}, {dcx}, {dcy}, {scx}, {scy}, {conv_pad},
                           {kop_pool}, {fpx}, {fpy}, {dpx}, {dpy}, {spx}, {spy}, {pool_pad},
                           {kop_act});
"""
    def __init__(self, node_name, cname, conv_params, conv_q, pool_params,
                 pool_q, act_params, act_q, force_relu, gen_ctrl=None, compress=0):
        if gen_ctrl is None:
            gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname

        if act_params is not None:
            act_qtype = act_q.out_qs[0]
            if act_qtype.signed:
                gen_ctrl.output_datasize = act_qtype.length
            else:
                gen_ctrl.output_datasize = act_qtype.length * -1

        super().__init__(node_name, cname, conv_params, conv_q, pool_params,
                 pool_q, act_params, act_q, force_relu, gen_ctrl=gen_ctrl, compress=compress)

class TransposedConvKernelNE16(NewAutoTilerKernel):
    CALL_TEMPLATE = """// generator for {node_name}
CNN_ConvTransposedAct_NE16("{cname}", {gen_ctrl},
                            /* Data Sizes: In, Out, Bias, Scale, Filter (Bits) */
                            {in_size}, {out_size}, {bias_size}, 1, {filter_bits},
                            /* InFeat, OutFeat, InW, InH */
                             {in_feat}, {out_feat}, {in_width}, {in_height},
                            /* Conv, Fcx, Fcy, Dcx, Dcy, Scx, Scy, */
                             {kop_conv}, {fcx}, {fcy}, {dcx}, {dcy}, {scx}, {scy}, {pad_value},
                            /* OutPadW, OutPadH, PadL, PadR, PadT, PadB, */
                             {out_pad_w}, {out_pad_h}, {pad_l}, {pad_r}, {pad_t}, {pad_b},
                             {kop_act});
"""
    def __init__(self, node_name, cname, conv_params, conv_q, pool_params, pool_q,
                 act_params, act_q, force_relu, gen_ctrl=None, compress=0):
        if gen_ctrl is None:
            gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname

        if compress:
            gen_ctrl.compressed_input_bits = compress

        if conv_params.groups != 1:
            raise NotImplementedError("Only ConvTranspose with Groups == 1 are supported use fusions('separate_grouped_conv') to separate them into multiple convs")
        if not (conv_params.ker_in_order and conv_params.ker_in_order[0] == ["h", "w", "c"]):
            raise NotImplementedError("The Autotiler back-end only supports TransposedConv in HWC order")

        if conv_q.cache.get('ne16_cores_seq'):
            gen_ctrl.hwc = 1

        pad_compatibilities = []

        in_dim = out_dim = None

        attrs = {}

        attrs.update(gen_conv_attrs(conv_params, pad_compatibilities))
        if conv_params:
            in_dim = conv_params.in_dims[0]
            out_dim = conv_params.out_dims[0]

        attrs.update(
            gen_activation_attrs(
                act_params,
                act_q,
                gen_ctrl,
                force_relu=force_relu))
        if act_params is not None:
            out_q = act_q.out_qs[0]

        filter_q = conv_q.in_qs[1]
        in_q = conv_q.in_qs[0]

        out_q = conv_q.out_qs[0]
        bias_q = conv_q.in_qs[2]
        pad_val = in_q.zero_point[0]

        in_size = in_q.dtype_bits//8 if in_q.signed else -in_q.dtype_bits//8
        out_size = out_q.dtype_bits//8 if out_q.signed else -out_q.dtype_bits//8

        gen_ctrl.input_datasize = in_size
        gen_ctrl.output_datasize = out_size

        if conv_params.output_padding:
            out_pad_h = conv_params.output_padding.h
            out_pad_w = conv_params.output_padding.w
        else:
            out_pad_h = 0
            out_pad_w = 0

        attrs.update({
            'in_feat': in_dim.c,
            'out_feat': out_dim.c,
            'in_width': in_dim.w,
            'in_height': in_dim.h,
            'in_size': in_size,
            'out_size': out_size,
            'bias_size': bias_q.dtype_bits//8,
            'filter_bits': filter_q.bits,
            'pad_value': pad_val,

            'out_pad_h': out_pad_h,
            'out_pad_w': out_pad_w,
            'pad_t': conv_params.padding.t,
            'pad_b': conv_params.padding.b,
            'pad_l': conv_params.padding.l,
            'pad_r': conv_params.padding.r,
        })

        extra_attrs = {
            'cname': cname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
