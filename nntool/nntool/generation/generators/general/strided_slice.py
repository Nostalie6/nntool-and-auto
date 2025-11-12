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

from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.code_block import CodeBlock
from nntool.generation.gen_utils import at_bits
from nntool.generation.generators.general.autotiler_kernel import NewAutoTilerKernel
from nntool.generation.generators.general.gen_ctrl_utils import get_gen_ctrl_argtype
from nntool.generation.generators.generator_base import paramstype
from nntool.generation.generators.general.copy_parameters import GenCopyNode
from nntool.graph.types import StridedSliceNode

LOG = logging.getLogger(__name__)

TEMPLATE_KER_STRIDEDSLICE = """
void [[[KNAME]]](void *In, void *L1Buff, void *Out) {
    // InShape: [[[INSHAPE]]] ActSlice: [[[ACTSLICE]]] OutShape: [[[OUTSHAPE]]]
    int InputInL1  = (((int) In)  >= CL_L1_ADDR) && (((int) In)  < (CL_L1_ADDR + CHIP_L1_SIZE));
    int OutputInL1 = (((int) Out) >= CL_L1_ADDR) && (((int) Out) < (CL_L1_ADDR + CHIP_L1_SIZE));
    int DSize = [[[DATASIZE]]];

"""

TEMPLATE_FUNC_L1L1 = """
KerCopy2D_void_T Arg = (KerCopy2D_void_T) {
    .In = (void *) pIn,
    .Out = (void *) pOut,
    .Size = [[[copy_size]]],
    .Length = [[[copy_length]]],
    .Stride = [[[copy_stride]]],
};
AT_FORK(gap_ncore(), (void *) CNN_Copy2D_void, (void *) &Arg);
"""

TEMPLATE_FUNC_L2L2 = """
AT_L2_EVENT _DmaEvtR, *DmaEvtR = &_DmaEvtR;
AT_L2_EVENT _DmaEvtW, *DmaEvtW = &_DmaEvtW;
AT_L2_COPY2D(0, ((AT_L2_EXT_ADDR_TYPE) pIn),  ((AT_L2_INT_ADDR_TYPE) L1Buff), [[[copy_size]]], [[[copy_stride]]], [[[copy_length]]], 0, DmaEvtR);
AT_L2_WAIT(0, DmaEvtR);
AT_L2_COPY  (0, ((AT_L2_EXT_ADDR_TYPE) pOut), ((AT_L2_INT_ADDR_TYPE) L1Buff), [[[copy_size]]], 1, DmaEvtW);
AT_L2_WAIT(0, DmaEvtW);
"""

STRIDEDSLICE_FUNC_TEMPLATES = {
    "L1L1": TEMPLATE_FUNC_L1L1,
    "!InputInL1 && !OutputInL1": TEMPLATE_FUNC_L2L2,
}

@paramstype(StridedSliceNode)
class GenStridedSliceNode(GenCopyNode):

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:

        if all([act_slice[2] == 1 for act_slice in node.act_slice]) and \
                all([act_slice[0] == 0 for act_slice in node.act_slice]):
            return super().kernel_generator(gen, node, qrec, in_eparams, out_eparams, cname)

        if not node.act_slice[-1][2] == 1:
            raise ValueError(f"{node.name}: Do not know how to generate stridedslice with a non-1 last stride")

        gen.kernels.append(StridedSliceKernel(cname, node, qrec))
        return True

    @classmethod
    def basic_kernel_header_types_generator(cls, gen: "CodeGenerator", node: StridedSliceNode, qrec, cname, code=None) -> bool:
        cache = gen.generator_cache.setdefault(cls, {})
        code.write('#include "CNN_Copy.h"')
        code.write(f'extern void {cname}BasicKernel(void *In, void *L1Buff, void *Out);')

    @classmethod
    def basic_kernel_source_generator(cls, gen, node, qrec, cname, code=None) -> bool:

        in_dim = node.in_dims[0]
        out_dim = node.out_dims[0]
        act_slice = node.act_slice
        subs = {
            'KNAME': f"{cname}BasicKernel",
            'INSHAPE': in_dim.shape,
            'ACTSLICE': act_slice,
            'OUTSHAPE': out_dim.shape,
            'DATASIZE': qrec.out_qs[0].dtype_bits // 8,

        }
        code.substitute(TEMPLATE_KER_STRIDEDSLICE, subs)
        code.indent()

        # code.write(f"void {cname}BasicKernel(void *In, void *L1Buff, void *Out) {{")
        # code.indent()

        # code.write(f"// InShape: {in_dim.shape} ActSlice: {act_slice} OutShape: {out_dim.shape}")
        # code.write(f"int InputInL1  = (In  >= CL_L1_ADDR) && (In  < (CL_L1_ADDR + CHIP_L1_SIZE));")
        # code.write(f"int OutputInL1 = (Out >= CL_L1_ADDR) && (Out < (CL_L1_ADDR + CHIP_L1_SIZE));")
        # code.write(f"int DSize = {qrec.out_qs[0].dtype_bits // 8};")
        code.write("")
        cases = ["!InputInL1 && !OutputInL1", "L1L1"]
        for icase, case in enumerate(cases):
            if case != "L1L1":
                code.append(f"if ({case}) {{")
            else:
                code.append(f"{{")
            code.indent()
                
            for i, sl in enumerate(act_slice[:-2]):
                code.write(f"for (int i{i}={sl[0]}, o{i}=0; i{i}<{sl[1]}; i{i}+={sl[2]}, o{i}++) {{")
                code.indent()

            in_idx = [f"i{i} * {np.prod(in_dim.shape[i+1:])}" for i, sl in enumerate(act_slice[:-2])]
            out_idx = [f"o{i} * {np.prod(out_dim.shape[i+1:])}" for i, sl in enumerate(act_slice[:-2])]
            in_idx = " + ".join(in_idx) if len(in_idx) > 0 else "0"
            in_idx += f" + {act_slice[-2][0]} * {in_dim.shape[-1]} + {act_slice[-1][0]}"
            out_idx = " + ".join(out_idx) if len(out_idx) > 0 else "0"
            code.write(f"signed char *pIn  = ((signed char *) In) + ({in_idx}) * DSize;")
            code.write(f"signed char *pOut = ((signed char *) Out) + ({out_idx}) * DSize;")
            inner_dim_length = act_slice[-1][1] - act_slice[-1][0]
            copy_length = f"{inner_dim_length}*DSize"
            copy_stride = f"{act_slice[-2][2]}*{in_dim.shape[-1]}*DSize"
            copy_size = f"{out_dim.shape[-2]}*{out_dim.shape[-1]}*DSize"
            subs = {
                'copy_length': copy_length,
                'copy_stride': copy_stride,
                'copy_size': copy_size,
            }
            code.substitute(STRIDEDSLICE_FUNC_TEMPLATES[case], subs)

            for i, sl in enumerate(act_slice[:-2]):
                code.deindent()
                code.write("}")

            if icase != (len(cases) - 1):
                code.deindent()
                code.write("} else ")
        code.deindent()
        code.write("}")

        code.deindent()
        code.write("}")

class StridedSliceKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = '''
// generator for {node_name}
LibKernel(
    "{basic_kernel_name}", CALL_SEQUENTIAL,
    CArgs(3,
        TCArg("void * __restrict__", "In"),
        TCArg("void * __restrict__", "L1Buff"),
        TCArg("void * __restrict__", "Out")
    ),
    "StridedSliceArg_T",NULL
);
CNN_StridedSlice("{cname}", {gen_ctrl}, "{basic_kernel_name}", {feature_size}, {in_size}, {out_size});
'''

    def __init__(self, cname, params, qrec, gen_ctrl=None):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, qrec.in_qs[0].dtype)

        if qrec.out_qs[0].is_floating:
            gen_ctrl.float_dump = 1

        attrs = {
            'in_size': params.in_dims[0].size(),
            'out_size': params.out_dims[0].size(),
            'act_slice': params.act_slice,
            'feature_size': (qrec.out_qs[0].dtype_bits//8) * (1 if qrec.out_qs[0].signed else -1),
            'basic_kernel_name': f"{cname}BasicKernel",
        }
        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
