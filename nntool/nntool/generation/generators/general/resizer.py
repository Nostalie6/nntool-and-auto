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
from nntool.generation.generators.general.gen_ctrl_utils import get_gen_ctrl_argtype
from nntool.generation.generators.generator_base import GeneratorBase, paramstype
from nntool.generation.generators.helpers.in_out_bindings_mixin import \
    InOutBindingsMixin
from nntool.graph.types import ResizerNodeBase, DilateResizeNode

LOG = logging.getLogger(__name__)


@paramstype(ResizerNodeBase)
class GenResizerParameters(GeneratorBase, InOutBindingsMixin):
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
        del in_eparams, out_eparams
        if isinstance(node, DilateResizeNode):
            kernel = DilateResizeKernel
        elif qrec.in_qs[0].is_floating:
            kernel = FP16ResizerKernel
        elif qrec.in_qs[0].dtype_bits == 16:
            kernel = Q16ResizerKernel
        else:
            kernel = Q8ResizerKernel

        gen.kernels.append(
            kernel(cname, node, qrec))
        return True


class ResizeKernelBase(NewAutoTilerKernel):
    RESIZE_KOP = {
        "bilinear": "KOP_BILINEAR_RESIZE",
        "nearest_neighbor": "KOP_NEAREST_NEIGHBOR_RESIZE"}

    def __init__(self, cname, params, qrec, gen_ctrl=None):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, qrec.in_qs[0].dtype)

        in_dim = params.in_dims[0]
        assert len(in_dim.shape) == 3, "Can only handle 3 dimensions"
        if params.spatial_axes == (0, 1):
            gen_ctrl.hwc = 1

        if params.coordinate_transformation_mode == "half_pixel":
            gen_ctrl.resize_hscale = int((1 << 16) / params.scales[0])
            gen_ctrl.resize_wscale = int((1 << 16) / params.scales[1])
            op_name = "KOP_BILINEAR_RESIZE_HALFPIXEL"
        else:
            op_name = self.RESIZE_KOP[params.op_name]

        in_dim_h, in_dim_w = in_dim[params.spatial_axes[0]], in_dim[params.spatial_axes[1]]
        in_dim_c = [c for idx, c in enumerate(in_dim.shape) if idx not in params.spatial_axes][0]

        new_shape = params.new_shape
        chin = in_dim_c
        win, wout = in_dim_w, new_shape[1]
        hin, hout = in_dim_h, new_shape[0]

        if in_dim_w == 1 and in_dim_h == 1:
            # If both are 1s the autotiler cannot solve the tiling problem
            # --> exchange channels with one of the HW dimensions (the one that does not change)
            if 1 in new_shape:
                idx_one = new_shape.index(1)
                win, wout = (in_dim_w, new_shape[1]) if idx_one == 0 else (
                    in_dim_c, in_dim_c)
                hin, hout = (in_dim_h, new_shape[0]) if idx_one == 1 else (
                    in_dim_c, in_dim_c)
                chin = 1
            else:
                # If both HW change from 1x1 to HxW this is not going to work
                LOG.warning(f"Resize Node {params.name} has 1x1xc input but resizes both "
                            "HW dimension, could not work in autotiler")

        if params.op_name not in self.RESIZE_KOP:
            raise NotImplementedError(
                f'{params.op_name} resize generator not implemented')

        attrs = {
            'win': win,
            'hin': hin,
            'chin': chin,
            'wout': wout,
            'hout': hout,
            'inout_t': "SIGNED_INOUT" if qrec.in_qs[0].signed else "UNSIGNED_INOUT",
            'resize_kop': op_name,
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }

        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)


class FP16ResizerKernel(ResizeKernelBase):
    CALL_TEMPLATE = '''// generator for {node_name}
GenerateResizeMultiChannel_fp16("{cname}", {gen_ctrl}, {win}, {hin}, {wout}, {hout}, {chin}, {inout_t}, {resize_kop});
'''


class Q16ResizerKernel(ResizeKernelBase):
    CALL_TEMPLATE = '''// generator for {node_name}
GenerateResizeMultiChannelQ16("{cname}", {gen_ctrl}, {win}, {hin}, {wout}, {hout}, {chin}, {inout_t}, {resize_kop});
'''


class Q8ResizerKernel(ResizeKernelBase):
    CALL_TEMPLATE = '''// generator for {node_name}
GenerateResizeMultiChannel("{cname}", {gen_ctrl}, {win}, {hin}, {wout}, {hout}, {chin}, {inout_t}, {resize_kop});
'''

# class DilateResizeKernelFloat(NewAutoTilerKernel):
#     CALL_TEMPLATE = '''// generator for {node_name}
# GenerateMultiChannelDilateResizeFloat("{cname}", {gen_ctrl}, {in_feat}, {in_size}, 1, {stride}, 1);
# '''
#     def __init__(self, cname, params, qrec, gen_ctrl=None):
#         attrs = {
#             'in_feat': params.in_dims[0].size() // params.in_dims[0][-1],
#             'in_size': params.in_dims[0][-1],
#             'stride': params.strides[0] # TODO - Modify for 2D case
#         }

#         # other attributes
#         extra_attrs = {
#             'cname': cname,
#             'node_name': params.name
#         }

#         super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)

# class DilateResizeKernel(NewAutoTilerKernel):
#     CALL_TEMPLATE = '''// generator for {node_name}
# GenerateMultiChannelDilateResize("{cname}", {gen_ctrl}, {in_feat}, {in_size}, 1, {feature_size}, {stride}, 1);
# '''
#     def __init__(self, cname, params, qrec, gen_ctrl=None):
#         oqtype = qrec.out_qs[0]
#         attrs = {
#             'in_feat': params.in_dims[0].size() // params.in_dims[0][-1],
#             'in_size': params.in_dims[0][-1],
#             'feature_size': (oqtype.dtype_bits//8) * (1 if oqtype.signed else -1),
#             'stride': params.strides[0] # TODO - Modify for 2D case
#         }

#         # other attributes
#         extra_attrs = {
#             'cname': cname,
#             'node_name': params.name
#         }

#         super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)

class DilateResizeKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = '''// generator for {node_name}
DilateResizeGenerator("{cname}", {gen_ctrl}, {in_feat}, {in_w}, {in_h}, {inout_t}, {feature_size}, {stride_w}, {stride_h});
'''
    def __init__(self, cname, params, qrec, gen_ctrl=None):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, qrec.in_qs[0].dtype)

        if len(params.spatial_axes) > 2:
            raise NotImplementedError("Cannot handle more than 2 spatial axes")

        in_dim = params.in_dims[0]
        # channel size is the size of all the other axes
        chin = np.prod([c for idx, c in enumerate(in_dim.shape)
                        if idx not in params.spatial_axes], initial=1)

        if params.spatial_axes == (0, 1) or (params.spatial_axes == (0,) and chin > 1):
            gen_ctrl.hwc = 1
        else:
            gen_ctrl.hwc = 0

        if len(params.spatial_axes) == 1:
            hin, win = 1, in_dim[params.spatial_axes[0]]
            stride_h, stride_w = 1, params.strides[0]
        else:
            hin, win = in_dim[params.spatial_axes[0]], in_dim[params.spatial_axes[1]]
            stride_h, stride_w = params.strides[0], params.strides[1]

        inout_t = "FLOAT_INOUT" if qrec.in_qs[0].is_floating else \
            ("SIGNED_INOUT" if qrec.in_qs[0].signed else "UNSIGNED_INOUT")
        attrs = {
            'in_w': win,
            'in_h': hin,
            'in_feat': chin,
            'stride_w': stride_w,
            'stride_h': stride_h,
            'feature_size': (qrec.in_qs[0].bits // 8),
            'inout_t': inout_t,
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }

        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
