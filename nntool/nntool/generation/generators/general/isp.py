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

from nntool.generation.generators.general.autotiler_kernel import NewAutoTilerKernel
from nntool.generation.generators.generator_base import GeneratorBase, paramstype
from nntool.generation.generators.helpers.in_out_bindings_mixin import \
    InOutBindingsMixin
from nntool.graph.types import DemosaicNodeBase, DemosaicAndDownsampleNode, DemosaicNode, WhiteBalanceNode

LOG = logging.getLogger(__name__)


@paramstype(DemosaicNodeBase)
class GenDemosaicParameters(GeneratorBase, InOutBindingsMixin):
    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        # No global info to generate
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        cls.set_in_out_bindings(
            gen, in_eparams, out_eparams, cname, node, qrec)
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        del in_eparams, out_eparams

        if isinstance(node, DemosaicAndDownsampleNode):
            if qrec.in_qs[0].is_floating:
                raise NotImplementedError("Demosaic is only supported in int8/uint8")
            elif qrec.in_qs[0].dtype_bits == 16:
                raise NotImplementedError("Demosaic is only supported in int8/uint8")
            else:
                kernel = DemosaicAndDownsampleKernel
        else:
            raise NotImplementedError("Demosaic is only supported in DemosaicAndDownsampleNode")

        gen.kernels.append(
            kernel(cname, node, qrec))
        return True


class DemosaicKernelBase(NewAutoTilerKernel):

    def __init__(self, cname, params, qrec, gen_ctrl=None):
        if gen_ctrl is None:
            gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname

        in_dim = params.in_dims[0]
        hin, win = in_dim.h, in_dim.w

        attrs = {
            'win': win,
            'hin': hin,
            'pixel_order': params.pixel_order,
            'signed_mark': "Signed" if qrec.in_qs[0].dtype == np.int8 else ""
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)

class DemosaicAndDownsampleKernel(DemosaicKernelBase):
    CALL_TEMPLATE = '''// generator for {node_name}
Simple_DeMosaic_Resize{signed_mark}("{cname}", {win}, {hin}, 0, 0, {pixel_order});
'''

@paramstype(WhiteBalanceNode)
class GenWhiteBalanceParameters(GeneratorBase, InOutBindingsMixin):
    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        # No global info to generate
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        cls.set_in_out_bindings(
            gen, in_eparams, out_eparams, cname, node, qrec)
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        del in_eparams, out_eparams

        if qrec.in_qs[0].is_floating:
            raise NotImplementedError("WhiteBalance is only supported in int8/uint8")
        elif qrec.in_qs[0].dtype_bits == 16:
            raise NotImplementedError("WhiteBalance is only supported in int8/uint8")

        gen.kernels.append(
            WhiteBalanceAndDownsampleKernel(cname, node, qrec))
        return True


class WhiteBalanceKernelBase(NewAutoTilerKernel):

    def __init__(self, cname, params, qrec, gen_ctrl=None):
        if gen_ctrl is None:
            gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname

        in_dim = params.in_dims[0]
        hin, win = in_dim.h, in_dim.w

        attrs = {
            'w': win,
            'h': hin,
            'percentile': params.percentile
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)

class WhiteBalanceAndDownsampleKernel(WhiteBalanceKernelBase):
    CALL_TEMPLATE = '''// generator for {node_name}
GenerateWBPercentile_HWC("{cname}", {w}, {h}, 0, {percentile});
'''
