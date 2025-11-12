# Copyright (C) 2023  GreenWaves Technologies, SAS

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

from nntool.generation.at_types.constant_info import ConstantInfo
from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.at_types.tc_arg_info import GlobalArgInfo
from nntool.generation.generators.general.autotiler_kernel import \
    NewAutoTilerKernel
from nntool.generation.generators.generator_base import (GeneratorBase, ktype,
                                                         paramstype)
from nntool.generation.generators.helpers.global_names import INFOS
from nntool.generation.generators.helpers.in_out_bindings_mixin import \
    InOutBindingsMixin
from nntool.generation.helpers.gen_constant import gen_constant
from nntool.graph.types import AttentionNormNode
from nntool.quantization.qtype import QType
from nntool.utils.diag_collector import thread_singleton
from nntool.utils.process_header import InfosBase

LOG = logging.getLogger(__name__)

@thread_singleton
class SQ8AttnNormInfos(InfosBase):
    def __init__(self) -> None:
        super().__init__('CNN_BasicKernels_SQ8.h', [
            os.path.join(os.environ.get('AT_HOME'), "CNN_Libraries_SQ8")])

@paramstype(AttentionNormNode)
@ktype('scaled')
class AttnNormGenerator(GeneratorBase, InOutBindingsMixin):

    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        in_q = qrec.in_qs[0]
        out_q = qrec.out_qs[0]
        in_shape = [dim for dim in node.in_dims[0].shape if dim > 1]
        axes=node.axes
        if len(axes) > 2 or len(in_shape) > 2:
            raise NotImplementedError("Attn norm is only implemented with norm over "
                                      "both dimensions of 1 or 2 (real) D tensors")
        if len(axes) == 2 and axes[0] <= axes[1]:
            raise NotImplementedError("Attn norm is only implemented with internal dimension normed first")
        in_scale = qrec.cache['in_scale']
        out_scale = qrec.cache['out_scale']
        if qrec.cache.get('float_int_qtype'):
            if qrec.cache['float_int_qtype'].dtype != np.float16:
                raise NotImplementedError("Attn norm in internal float mode only float16 is implemented")
            in_zero_point = qrec.cache['in_zero_point']
            out_zero_point = qrec.cache['out_zero_point']
            facs = qrec.cache['facs']
            infos = {
                'ATTN_NORM_FP_SCALE_IN': in_scale,
                'ATTN_NORM_FP_SCALE_OUT': out_scale,
                'ATTN_NORM_FP_ZP_IN': in_zero_point,
                'ATTN_NORM_FP_ZP_OUT': out_zero_point,
                'ATTN_NORM_FP_WFAC': np.float16(1.0) if len(facs) == 1 else facs[0],
                'ATTN_NORM_FP_HFAC': facs[0] if len(facs) == 1 else facs[1],
            }
        else:
            shift_bits = qrec.cache['shift_bits']
            one = qrec.cache['one']
            onen = qrec.cache['onen']

            infos = {
                'ATTN_NORM_SCALE_IN': in_scale.qbiases,
                'ATTN_NORM_NORM_IN': in_scale.qnorms,
                'ATTN_NORM_SCALE_OUT': out_scale.qbiases,
                'ATTN_NORM_NORM_OUT': out_scale.qnorms,
                'ATTN_NORM_WBITS': np.atleast_1d(np.uint8(shift_bits[0])),
                'ATTN_NORM_HBITS': np.atleast_1d(np.uint8(shift_bits[1]) if len(shift_bits) > 1 else shift_bits[0]),
                'ATTN_NORM_N1': onen,
                'ATTN_NORM_1': one,
                'ATTN_NORM_ZP_IN': in_q.dtype(in_q.zero_point),
                'ATTN_NORM_ZP_OUT': out_q.dtype(out_q.zero_point),
            }
        comment = f"in: {qrec.in_qs[0].scale[0]:.5f} out: {qrec.out_qs[0].scale[0]:.5f} "

        infos_encoder = SQ8AttnNormInfos()
        contents, new_comment = infos_encoder.gen_infos_array('ATTN_NORM_LEN', **infos)
        comment += new_comment

        cname, file_name = gen_constant(gen, pnode, pnode, INFOS)
        const_info = ConstantInfo(file_name, QType.Pow2(bits=8, q=0, signed=True), contents=contents)
        gen.globals.append(GlobalArgInfo("int8", cname,
                           gen.opts['default_global_home_location'],
                           gen.opts['default_global_exec_location'],
                           const_info=const_info,
                           comment=comment))
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        cls.set_in_out_infos_bindings(gen, in_eparams, out_eparams, cname, node, qrec)
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        del in_eparams, out_eparams

        kernel = AttnNormKernel(node.name, cname, node, qrec)
        gen.kernels.append(kernel)
        return True

class AttnNormKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = '''// generator for {node_name}
CNN_AttnNorm_SQ8("{cname}", {gen_ctrl}, {height}, {width}, {kop});
'''
    def __init__(self, node_name, cname, params, qrec, gen_ctrl=None):
        if gen_ctrl is None:
            self.gen_ctrl = gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname
            self.gen_ctrl = gen_ctrl

        self.gen_ctrl.input_datasize = (qrec.in_qs[0].dtype_bits//8 if qrec.in_qs[0].signed
                                        else -qrec.in_qs[0].dtype_bits//8)
        self.gen_ctrl.output_datasize = (qrec.out_qs[0].dtype_bits//8 if qrec.out_qs[0].signed
                                         else -qrec.out_qs[0].dtype_bits//8)
        self.gen_ctrl.internal_datasize = 2 if qrec.cache.get('float_int_qtype') else 4
        in_dim = [dim for dim in params.in_dims[0].shape if dim != 1]

        # attributes affecting generation
        attrs = {
            'height': in_dim[0],
            'width': in_dim[1],
            'kop': "KOP_ATTN_NORM_ROWCOLSUM" if len(params.axes) == 2 else 'KOP_ATTN_NORM_COLSUM'
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
