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

from nntool.generation.bindings import (CommentBindingList, GNodeArgEdge,
                                        NodeBindingList)
from nntool.generation.generators.general.autotiler_kernel import \
    NewAutoTilerKernel
from nntool.generation.generators.general.gen_ctrl_utils import \
    get_gen_ctrl_argtype
from nntool.generation.generators.generator_base import (GeneratorBase,
                                                         paramstype)
from nntool.generation.generators.helpers.in_out_bindings_mixin import \
    InOutBindingsMixin
from nntool.graph.types import StridedSliceNode
from nntool.graph.types.input_output import OutputNode
from nntool.graph.types.tensor_shape import SplitNode

COPY_KERNEL = """
#ifndef B_CLR
#define B_CLR(x, bits) ((x) & (~((1 << (bits)) - 1)))
#endif

static inline void __attribute__((always_inline)) Copy(char *__restrict__ To, char *__restrict__ From, unsigned int Size)
{
	int *pFrom = (int *)(From), *pTo = (int *)(To);
	for (int i = 0; i < Size / 8; i++)
	{
		int V0 = pFrom[2 * i], V1 = pFrom[2 * i + 1];
		pTo[2 * i] = V0;
		pTo[2 * i + 1] = V1;
	}
	if (Size & 0x4)
		*((int *)(To + B_CLR(Size, 3))) = *((int *)(From + B_CLR(Size, 3)));
	if (Size & 0x2)
		*((short int *)(To + B_CLR(Size, 2))) = *((short int *)(From + B_CLR(Size, 2)));
	if (Size & 0x1)
		*((signed char *)(To + Size - 1)) = *((signed char *)(From + Size - 1));
}
"""

LOG = logging.getLogger(__name__)


@paramstype(SplitNode)
class GenSplitLastAxisParameters(GeneratorBase, InOutBindingsMixin):
    @staticmethod
    def get_unused(G, node):
        return [idx for idx, edges in enumerate(G.indexed_out_edges(node))
                  if len(edges) == 1 and isinstance(edges[0].to_node, OutputNode) and edges[0].to_node.not_used]

    @staticmethod
    def get_ker_attrs(G, node):
        num_copies = len(node.out_dims)
        unused = GenSplitLastAxisParameters.get_unused(G, node)
        if unused:
            return num_copies, unused, f'{num_copies}_Unused_{"_".join(str(axis) for axis in unused)}'
        return num_copies, unused, f'{num_copies}'

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        gen.bindings.append(
            CommentBindingList("Node {} inq {} outq {}", node.name,
                               str(qrec.in_qs[0]), str(qrec.out_qs[0]))
        )
        unused = GenSplitLastAxisParameters.get_unused(gen.G, node)
        bindings = [GNodeArgEdge(in_eparams[0])] + [GNodeArgEdge(out_eparams[i], "GNA_OUT")
                                                    for i in range(len(node.out_dims)) if i not in unused]
        gen.bindings.append(
            NodeBindingList(cname, *bindings, node_weight=node.at_options.sort_node_weight))

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        unused = GenSplitLastAxisParameters.get_unused(gen.G, node)
        gen.kernels.append(SplitLastAxisKernel(cname, node, qrec, unused))
        return True

    @classmethod
    def basic_kernel_model_generator(cls, gen, node, qrec, cname, code=None) -> bool:
        num_copies, unused, suffix = cls.get_ker_attrs(gen.G, node)

        if num_copies <= 4 and not unused:
            return
        cache = gen.generator_cache.setdefault(cls, {}).setdefault('basic_kernel_model_generator', {})


        if not cache.get(num_copies):
            cache[num_copies] = True
            code.write(f'LibKernelTemplate("{cls.kernel_type_signature(num_copies)}",')
            code.indent()
            cls.write_cargs(code, num_copies)
            code.deindent().write(');')
            code.nl()

        if not cache.get(suffix):
            cache[suffix] = True
            code.write(f'LibKernel("CNN_Split_Width_In{suffix}", CALL_PARALLEL,')
            code.indent()
            cls.write_cargs(code, num_copies)
            code.append(',')
            code.write(f'"{cls.kernel_type_signature(num_copies)}", NULL')
            code.deindent()
            code.write(');')
            code.nl()

    @classmethod
    def write_cargs(cls, code, num_copies, unused=None):
        if unused is None:
            unused = []
        code.write(f'CArgs({(num_copies-len(unused))*2+3},')
        code.write('TCArg("void * __restrict__", "In"),')
        code.write('TCArg("int", "H"),')

        for i in range(num_copies):
            if i in unused:
                continue
            code.write(f'TCArg("void * __restrict__", "Out{i+1}"),')
            code.write(f'TCArg("int", "W{i+1}"),')
        code.write('TCArg("int", "DataSize")')
        code.write(')')

    @staticmethod
    def kernel_type_signature(num_copies):
        return f'SplitWidthIn{num_copies}Arg_T'

    @staticmethod
    def kernel_signature(num_copies, suffix):
        return (f'void CNN_Split_Width_In{suffix}'
                f'({GenSplitLastAxisParameters.kernel_type_signature(num_copies)} *Arg);')

    @classmethod
    def basic_kernel_header_types_generator(
        cls, gen: "CodeGenerator", node: StridedSliceNode, qrec, cname, code=None) -> bool:
        num_copies, unused, suffix = cls.get_ker_attrs(gen.G, node)

        if num_copies <= 4 and not unused:
            return

        cache = gen.generator_cache.setdefault(cls, {}).setdefault('basic_kernel_header_types_generator', {})
        if not cache.get(num_copies):
            cache[num_copies] = True

            code.write(f"typedef struct SplitWidthIn{num_copies}Arg_S {{").indent()
            code.write("void * In;")
            code.write("int DataSize;")
            code.write("int H;")
            for i in range(num_copies):
                code.write(f"int W{i+1};")
                code.write(f"void * Out{i+1};")
            code.deindent().write('} ' + f'{cls.kernel_type_signature(num_copies)};').nl()
            code.nl()

        if not cache.get(suffix):
            cache[suffix] = True
            code.write(cls.kernel_signature(num_copies, suffix))
            code.nl()

    @classmethod
    def basic_kernel_source_generator(cls, gen, node, qrec, cname, code=None) -> bool:
        num_copies, unused, suffix = cls.get_ker_attrs(gen.G, node)

        if num_copies <= 4 and not unused:
            return

        cache = gen.generator_cache.setdefault(cls, {}).setdefault('basic_kernel_source_generator', {})
        if not gen.generator_cache.get("copy_inserted"):
            gen.generator_cache['copy_inserted'] = True
            code.write(COPY_KERNEL)

        if cache.get(suffix):
            return
        cache[suffix] = True

        code.write(f'void CNN_Split_Width_In{suffix}(SplitWidthIn{num_copies}Arg_T *Arg)')
        code.write('{').indent()
        code.write('char *__restrict__ In = (char *__restrict__)Arg->In;')
        code.write('int DataSize = (int)Arg->DataSize;')
        code.write('int H = (int)Arg->H;')
        sum_widths = []
        for i in range(num_copies):
            if i not in unused:
                code.write(f'char *__restrict__ Out{i+1} = (char *__restrict__)Arg->Out{i+1};')
            code.write(f'int W{i+1} = (int)Arg->W{i+1} * DataSize;')
            sum_widths.append(f'W{i+1}')
        code.write(f'int Wi = {" + ".join(sum_widths)};')

        code.write('unsigned int CoreId = gap_coreid();')
        code.write('unsigned int Chunk = ChunkSize(H), First = Min(Chunk * CoreId, H), Last = Min(First + Chunk, H);')
        code.write('for (int h = First; h < Last; h++)')
        code.write('{').indent()
        carry = []
        for i in range(num_copies):
            if i not in unused:
                if carry:
                    carry_str = f' + {" + ".join(carry)}'
                else:
                    carry_str = ''
                code.write(f'Copy(Out{i+1} + h * W{i+1}, In + h * Wi{carry_str}, W{i+1});')
            carry.append(f'W{i+1}')
        code.deindent().write('}')
        code.write('gap_waitbarrier(0);')
        code.deindent().write('}').nl()

class SplitLastAxisKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = '''
CNN_SplitLastAxis_Generator2("{cname}", {gen_ctrl}, {feature_size}, {height}, {num_outs}, KOP_SPLIT, {widths});
'''

    def __init__(self, cname, params, qrec, unused, gen_ctrl=None):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, qrec.in_qs[0].dtype)

        if qrec.out_qs[0].is_floating:
            gen_ctrl.float_dump = 1

        inp_shape = params.in_dims[0].shape
        inp_rank = len(inp_shape)
        if inp_rank == 1:
            height = 1
        else:
            height = np.prod(inp_shape[:params.axis])
        assert np.prod(inp_shape[params.axis:]) == inp_shape[params.axis]
        widths = ",".join(str(dim.shape[params.axis] * (-1 if i in unused else 1))
                          for i, dim in enumerate(params.out_dims))

        attrs = {
            'height': height,
            'widths': widths,
            'num_outs': len(params.out_dims),
            'feature_size': (qrec.out_qs[0].dtype_bits//8) * (1 if qrec.out_qs[0].signed else -1),
        }
        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
