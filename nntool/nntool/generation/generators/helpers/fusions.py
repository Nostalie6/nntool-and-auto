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

import os
import typing
from typing import Tuple

import numpy as np

from nntool.generation.at_types.constant_info import ConstantInfo
from nntool.generation.at_types.gen_ctrl import GenActivationExtraArgs, GenCtrl
from nntool.generation.at_types.tc_arg_info import GlobalArgInfo
from nntool.generation.generators.helpers.global_names import CUSTOM_INFOS
from nntool.generation.helpers.gen_constant import gen_constant
from nntool.graph.types.activations import ActivationNodeBase
from nntool.graph.types.conv2d import Conv2DNode, TransposeConv2DNode
from nntool.graph.types.expression_fusion import ExpressionFusionNode
from nntool.graph.types.fusions import FusionNodeBase
from nntool.graph.types.pooling import PoolingNodeBase
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.utils.diag_collector import thread_singleton
from nntool.utils.process_header import InfosBase

if typing.TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph


def decompose_fusions(G: 'NNGraph', fusion: FusionNodeBase, *clses) -> Tuple:
    """Decompose fusion into internal nodes matching clses sequence and extract qrecs from nntool.quantization

    Args:
        G (NNGraph): Graph containing nodes
        fusion (FusionBase): Fusion to decompose
        clses (Sequence[Union[Class, Sequence[Class]]]): classes to check. Sequence can include None to skip.

    Returns:
        (Tuple): Sequence of nodes and sequence of qrecs
    """
    nodes = fusion.contained_nodes()
    skips = [isinstance(cls, (tuple, list)) and None in cls for cls in clses]
    stripped = [tuple(set(cls) - {None}) if skips[idx]
                else cls for idx, cls in enumerate(clses)]
    qrecs = []
    cls_idx = 0
    for fnode in nodes:
        while not isinstance(fnode, stripped[cls_idx]):
            if skips[cls_idx]:
                cls_idx += 1
            else:
                return None, None
        cls_idx += 1
        qrecs.append(G.quantization[(fusion.name, fnode.name)])
    return nodes, qrecs


def need_padding_in_at(params):
    same_h, same_w = params.padding.calculate_same_h_w(
        params.in_dims[0], params.filter_dim, params.stride, dilation=getattr(params.padding, "dilation", None))
    if params.padding.h != same_h or params.padding.w != same_w:
        # raise ValueError(
        print(f"Warning: PADDING for node {params.name} not of type SAME/VALID ({params.padding}, same would be: H={same_h} W={same_w}). Only partially supported in the Autotiler Back-end")
        return - (((params.padding.b) << 24) | ((params.padding.t) << 16) | ((params.padding.r) << 8) | (params.padding.l))
    if params.padding.h >= same_h and params.padding.w >= same_w:
        # both padded
        return 1
    if params.padding.h >= same_h:
        # only h padded
        return 2
    if params.padding.w >= same_w:
        # only w padded
        return 3
    # no padding
    return 0


def gen_conv_attrs(
        params: Conv2DNode,
        pad_compatibilities,
        pow2_dp=False):
    if params is None:
        return {
            'kop_conv': 'KOP_NONE',
            'fcx': 0,
            'fcy': 0,
            'dcx': 0,
            'dcy': 0,
            'scx': 0,
            'scy': 0,
            'conv_pad': 0
        }

    pad_compatibilities.append(params.padding.pad_compatibility)
    attrs = {
        'fcx': params.filter_dim.w,
        'fcy': params.filter_dim.h,
        'dcx': params.dilation.w,
        'dcy': params.dilation.h,
        'scx': params.stride.w,
        'scy': params.stride.h,
        'conv_pad': need_padding_in_at(params) if params.has_zero_pad() else 0
    }
    if params.is_depthwise_conv():
        if params.multiplier != 1:
            raise ValueError("Multiplier not supported")
        if params.input_dilation:
            raise ValueError("Input dilation not supported on DW convolution")
        attrs['kop_conv'] = "KOP_CONV_DWDP" if pow2_dp else "KOP_CONV_DW"
    else:
        attrs['kop_conv'] = "KOP_CONV_DP" if pow2_dp else (
            "KOP_DILCONV" if params.input_dilation else \
            "KOP_TRANSPOSED_CONV" if isinstance(params, TransposeConv2DNode) else \
            "KOP_CONV")
        if params.is_grouped_conv():
            attrs.update({
                'group_in': params.in_dims[0].c // params.groups,
                'group_out': params.out_dims[0].c // params.groups,
            })
    return attrs


def gen_pool_attrs(
        params: PoolingNodeBase,
        pad_compatibilities):
    if params is None:
        return {
            'kop_pool': 'KOP_NONE',
            'fpx': 0,
            'fpy': 0,
            'dpx': 0,
            'dpy': 0,
            'spx': 0,
            'spy': 0,
            'pool_pad': 0
        }
    pad_compatibilities.append(params.padding.pad_compatibility)
    attrs = {
        'fpx': params.filter_dim.w,
        'fpy': params.filter_dim.h,
        'dpx': 1,
        'dpy': 1,
        'spx': params.stride.w,
        'spy': params.stride.h,
        'pool_pad': need_padding_in_at(params) if params.has_zero_pad() else 0
    }

    if params.pool_type == "average":
        attrs['kop_pool'] = "KOP_AVGPOOL"
    elif params.pool_type == "max":
        attrs['kop_pool'] = "KOP_MAXPOOL"
    else:
        raise NotImplementedError()
    return attrs

def check_int_bound(bound):
    if int(bound) != bound:
        raise NotImplementedError(f'non who relu bound is not implemented {int(bound)} != {bound}')
    return int(bound)

def gen_activation_attrs(
        params: ActivationNodeBase,
        act_q: QRec,
        gen_ctrl: GenCtrl,
        force_relu=False,
        use_act_none=False):
    if params is None or params.activation == "none":
        aop = "KOP_ACT_NONE" if use_act_none else "KOP_NONE"
    else:
        args = []
        activation = params.activation

        in_q = act_q and act_q.in_qs[0]

        zeropoint_not_zero = False
        can_eliminate_activation = False
        upper_equal_scale_max = lower_equal_scale_min = False
        if in_q:
            if in_q.is_floating:
                upper_equal_scale_max = activation == "relu"
            else:
                zeropoint_not_zero = in_q.zero_point != 0
                if activation in ["relu", "relun", "relunm", "relu6"]:
                    lower_bound = params.lower_bound if params.lower_bound is not None else 0
                    upper_bound = 6 if activation == "relu6" else params.upper_bound
                    iinfo = np.iinfo(in_q.dtype)
                    pos_quantized_range = np.atleast_1d(iinfo.max - in_q.zero_point).astype(np.float32)
                    neg_quantized_range = np.atleast_1d(in_q.zero_point - iinfo.min).astype(np.float32)
                    pos_range = np.atleast_1d(in_q.scale*pos_quantized_range).astype(np.float32)
                    neg_range = np.atleast_1d(in_q.scale*neg_quantized_range).astype(np.float32)
                    accuracy = (pos_range-neg_range)/(pos_quantized_range-neg_quantized_range)
                    lower_equal_scale_min = np.allclose(in_q.scale*neg_quantized_range, lower_bound, atol=accuracy)
                    if upper_bound is None:
                        upper_equal_scale_max = True
                    else:
                        upper_equal_scale_max = np.allclose(in_q.scale*pos_quantized_range, upper_bound, atol=accuracy)
                    can_eliminate_activation = lower_equal_scale_min and upper_equal_scale_max

        if activation is None or activation == "none" or can_eliminate_activation:
            aop = "KOP_ACT_NONE" if use_act_none else "KOP_NONE"
        elif activation == "relu":
            aop = "KOP_RELUM" if zeropoint_not_zero else "KOP_RELU"
        elif activation == "relu6" and act_q.ktype == "float":
            aop = "KOP_RELUN"
            gen_ctrl.relun = 6
        elif activation == "relu6":
            if zeropoint_not_zero:
                aop = "KOP_RELUMN" if not force_relu else "KOP_RELUM"
            else:
                aop = "KOP_RELUN" if not force_relu else "KOP_RELU"
        elif activation == "relun" and act_q.ktype == "float":
            aop = "KOP_RELUN"
            gen_ctrl.relun = check_int_bound(params.upper_bound)
        elif activation == "relun":
            if zeropoint_not_zero:
                aop = "KOP_RELUMN" if not force_relu else "KOP_RELUM"
            else:
                aop = "KOP_RELUN" if not force_relu else "KOP_RELU"
        elif activation == "relunm" and act_q.ktype == "float":
            aop = "KOP_RELUN"
            gen_ctrl.relun = check_int_bound(params.upper_bound)
            gen_ctrl.relum = check_int_bound(params.lower_bound)
        elif activation == "hsigmoid":
            aop = "KOP_HSIGMOID"
        elif activation == "htanh":
            aop = "KOP_HTANH"
        elif activation == "swish" or activation == "hswish":
            aop = "KOP_HSWISH"
        elif activation == "leaky":
            aop = "KOP_LEAKYRELU"
            if act_q.in_qs[0].is_floating:
                int_leak = int(params.leak_factor * 1000)
                if not np.allclose(int_leak/1000, params.leak_factor, atol=1e-3):
                    raise NotImplementedError(f'leaky factor is not representable {params.leak_factor}')
                gen_ctrl.relum = int(params.leak_factor * 1000)
        elif activation == "sigmoid":
            aop = "KOP_SIGMOID"
        elif activation == "tanh":
            aop = "KOP_TANH"
        elif activation == "custom" and act_q:
            aop = "KOP_CUSTOM"
            qfunc_col = act_q.cache['qfunc_col']
            infos = qfunc_col.infos
            if infos:
                gen_ctrl.custom_activation_name = infos[0].name
                if infos[0].get_padded_len():
                    args.append(("CustomInfos", infos[0].get_padded_len(), 1))
            else:
                gen_ctrl.custom_activation_name = params.name
        else:
            raise NotImplementedError(
                f"Cannot generate model for activation {activation}")
        if act_q:
            for sym in act_q.extra_bindings:
                args.append((sym.name, np.prod(sym.shape), sym.dtype_bytes * (1 if sym.dtype_signed else -1)))
        if args:
            gen_ctrl.extra_activation_args = GenActivationExtraArgs(args)

    return {
        'kop_act': aop
    }


@thread_singleton
class SQ8ActInfos(InfosBase):
    def __init__(self) -> None:
        super().__init__('CNN_Infos_SQ8.h', [
            os.path.join(os.environ.get('AT_HOME'), "CNN_Libraries_SQ8")])


def custom_activation_infos(gen, pnode, fnode, act_node, act_qrec):
    if isinstance(act_node, ExpressionFusionNode):
        infos = act_qrec.cache['qfunc_col'].infos
        if infos and infos[0].values:
            cname, file_name = gen_constant(
                gen, pnode, fnode, CUSTOM_INFOS)
            infos, idx = infos
            contents, comment = infos.get_padded_vals(idx)
            const_info = ConstantInfo(file_name, QType.Pow2(
                bits=8, q=0, signed=True), contents=contents)
            gen.globals.append(
                GlobalArgInfo(
                    "int8", cname,
                    gen.opts['default_global_home_location'],
                    gen.opts['default_global_exec_location'],
                    const_info=const_info,
                    comment=comment))
