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

from copy import deepcopy
import logging

from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.generators.general.autotiler_kernel import NewAutoTilerKernel
from nntool.generation.generators.general.gen_ctrl_utils import get_gen_ctrl_argtype
from nntool.generation.generators.generator_base import GeneratorBase, paramstype
from nntool.generation.generators.helpers.in_out_bindings_mixin import \
    InOutBindingsMixin
from nntool.graph.types import PadNode

LOG = logging.getLogger(__name__)

@paramstype(PadNode)
class GenPadNode(GeneratorBase, InOutBindingsMixin):
    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        cls.set_in_out_bindings(
            gen, in_eparams, out_eparams, cname, node, qrec)
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        gen.kernels.append(PadKernelGen(cname, node, qrec))
        return True

class PadKernelGen(NewAutoTilerKernel):
    CALL_TEMPLATE = '''// generator for {node_name}
CNN_Padding_Generator(
    "{cname}", {gen_ctrl}, {pad_value}, {item_size},
    {par_space_dim},                // ParSpaceDim (>0 if first, <0 if last, 0 or 1 if no)
    {dim1}, {dim2},                 // Dim1, Dim2
    {pad_before1}, {pad_after1},    // PadBefore1, PadAfter1
    {pad_before2}, {pad_after2}     // PadBefore1, PadAfter1
);
'''

    def __init__(self, cname, params, qrec, gen_ctrl=None):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, qrec.in_qs[0].dtype)

        if qrec.out_qs[0].is_floating:
            gen_ctrl.float_dump = 1

        if len(params.out_dims[0].shape) > 3:
            raise NotImplementedError(
                f"Error generator for layer {params.name}: \
                    more than 3 dimensions padding not supported")

        tot_pad = [p[0] + p[1] for p in params.padding]
        if all(tot_pad):
            raise NotImplementedError(
                f"Error generator for layer {params.name}: \
                    standalone padding layer only support padding up to 2 dimensions")
        if tot_pad[0] != 0 and tot_pad[-1] != 0 and len(params.out_dims[0].shape) == 3:
            raise NotImplementedError(
                f"Error generator for layer {params.name}: \
                    you cannot have padding both first and last axis in a 3 dimension tensor")

        par_space_idx = None
        if len(params.out_dims[0].shape) == 3:
            if tot_pad[0] == 0:
                par_space_idx = 0
            elif tot_pad[2] == 0:
                par_space_idx = 2
            else:
                raise NotImplementedError(
                    f"Error generator for layer {params.name}: \
                        you cannot have padding both first and last axis in a 3 dimension tensor")
            # we have 3 dimensions --> one is the parametric space (not padded) remove it
            original_pads = [p for i, p in enumerate(params.padding) if par_space_idx != i]
            # the 2 others are surely the paddings
            pad_before1, pad_after1 = original_pads[0]
            pad_before2, pad_after2 = original_pads[1]
        else:
            # here we have either 1 or 2 dimensions which can or not be padded
            pad_before1, pad_after1 = params.padding[0]
            pad_before2, pad_after2 = params.padding[1] if len(params.padding) > 1 else (0, 0)
        in_dim = params.in_dims[0].shape

        attrs = {
            'size': params.out_dims[0].size(),
            'item_size': (qrec.out_qs[0].dtype_bits//8) * (1 if qrec.out_qs[0].signed else -1),
            'pad_value': qrec.out_qs[0].zero_point[0],
            'dim1': in_dim[0 if par_space_idx else 1],
            'dim2': in_dim[1 if par_space_idx else 2],
            'par_space_dim': 1 if par_space_idx is None else (-1 if par_space_idx > 0 else 1) * in_dim[par_space_idx],
            'pad_before1': pad_before1,
            'pad_after1': pad_after1,
            'pad_before2': pad_before2,
            'pad_after2': pad_after2,
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }

        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
