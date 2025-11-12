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

import numpy as np

from nntool.generation.generators.general.autotiler_kernel import \
    NewAutoTilerKernel
from nntool.generation.generators.general.gen_ctrl_utils import \
    get_gen_ctrl_argtype
from nntool.generation.generators.generator_base import (GeneratorBase, ktype,
                                                         paramstype)
from nntool.generation.generators.helpers.in_out_bindings_mixin import \
    InOutBindingsMixin
from nntool.graph.types import LayerNormNode

LOG = logging.getLogger(__name__)


@paramstype(LayerNormNode)
@ktype('float')
class LayerNormGenerator(GeneratorBase, InOutBindingsMixin):

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        cls.set_in_out_bindings(
                gen, in_eparams, out_eparams, cname, node, qrec)
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        gen.kernels.append(LayerNormKernel(node.name, cname, node, qrec, gen_ctrl=node.get_gen_ctrl()))
        return True


class LayerNormKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = """// generator for {node_name}
CNN_LayerNorm1D_fp16("{cname}", {gen_ctrl},
                 {channels}, {spatial}, {complex});
"""

    def __init__(self, node_name, cname, params, qrec, gen_ctrl=None):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, qrec.in_qs[0].dtype)

        in_shape = params.in_dims[0].shape
        size = np.prod(in_shape)
        spatial_size = np.prod([dim for idx, dim in enumerate(in_shape)
                                if idx in params.axes])
        assert size//spatial_size == size/spatial_size
        channels = size//spatial_size
        if params.complex:
            spatial_size //= 2
            is_complex = 1
        else:
            is_complex = 0

        attrs = {
            'channels': channels,
            'spatial': spatial_size,
            'complex': is_complex
        }

        extra_attrs = {
            'cname': cname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
