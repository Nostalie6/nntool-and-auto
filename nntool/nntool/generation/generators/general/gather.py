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
from typing import Union

import numpy as np

from nntool.generation.at_types.constant_info import ConstantInfo
from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.at_types.tc_arg_info import GlobalArgInfo
from nntool.generation.bindings import (CommentBindingList, GNodeArgEdge,
                                        GNodeArgNode, NodeBindingList)
from nntool.generation.generators.general.autotiler_kernel import \
    NewAutoTilerKernel
from nntool.generation.generators.general.gen_ctrl_utils import get_gen_ctrl_argtype
from nntool.generation.generators.generator_base import (GeneratorBase,
                                                         paramstype)
from nntool.graph.types import GatherElementsNode, GatherNDNode, GatherNode
from nntool.quantization.qtype import QType

LOG = logging.getLogger(__name__)

def get_max_index(node):
    if isinstance(node, (GatherNode, GatherElementsNode)):
        return node.in_dims[0].shape[node.axis]
    elif isinstance(node, GatherNDNode):
        x_shape, y_shape = node.in_dims[0].shape, node.indices.shape
        batch_dims = node.batch_dims
        y_shape_rest = y_shape[batch_dims:]
        x_shape_res = x_shape[batch_dims:]

        r_1 = y_shape_rest[-1]
        return np.prod(x_shape_res[:r_1], initial=1)
    else:
        raise NotImplementedError()

def get_index_size(max_index):
    if max_index <= 0xff:
        return 1
    elif max_index <= 0xffff:
        return 2
    else:
        return 4

INDEX_DTYPE = {
    1: np.uint8,
    2: np.uint16,
    4: np.uint32,
}

@paramstype(GatherNode, GatherNDNode, GatherElementsNode)
class GenGatherParameters(GeneratorBase):
    @classmethod
    def globals_generator(cls, gen, node: GatherNode, qrec, pnode, fnode) -> bool:
        cname = gen.naming_convension.get_node_name(node.name, node.step_idx, node)
        cname = f'{cname}_indexes'
        file_name = f"{cname}.tensor"
        dtype = INDEX_DTYPE[get_index_size(get_max_index(node))]
        qtype = QType(dtype=dtype, scale=1)
        const_info = ConstantInfo(file_name, qtype,
                                  contents=node.indices.astype(dtype), numeric_format="fixed")
        gen.name_cache.set(node, "INDEXES", cname)
        gen.globals.append(GlobalArgInfo(qtype.ctype, cname,
                                            gen.opts['default_global_home_location'],
                                            gen.opts['default_global_exec_location'],
                                            const_info=const_info))
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        gen.bindings.append(
            CommentBindingList("Node {} inq {} outq {}", node.name,
                               str(qrec.in_qs[0]), str(qrec.out_qs[0]))
        )
        bindings = [
            GNodeArgEdge(in_eparams[0]),
            GNodeArgNode(node, "INDEXES"),
            GNodeArgEdge(out_eparams[0], "GNA_OUT")]
        gen.bindings.append(
            NodeBindingList(cname, *bindings, node_weight=node.at_options.sort_node_weight))
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        del in_eparams, out_eparams
        kernel = GatherElementsKernel if isinstance(node, GatherElementsNode) else GatherKernel
        gen.kernels.append(
            kernel(cname, node, qrec)
        )
        extra = (f"axis {node.axis}" if isinstance(node, (GatherNode, GatherElementsNode)) else
                 f"batch_dims {node.batch_dims}")
        LOG.debug("generating for gather in %s out %s axis %s",
                 node.in_dims[0], node.out_dims[0], extra)
        return True

class GatherKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = '''
// generator for {node_name} Gather {in_dim} -> {out_dim}
CNN_Gather("{cname}", {gen_ctrl},
            {featuresize}, {indexsize},
            {outerdim}, {innerdim}, {innerstride}, {isbatched}, {indexlength},
            KOP_GATHER);
'''
    def __init__(self, cname, params: Union[GatherNode, GatherNDNode], qrec, gen_ctrl=None):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, qrec.in_qs[0].dtype)

        if qrec.out_qs[0].is_floating:
            gen_ctrl.float_dump = 1

        featuresize = qrec.out_qs[0].dtype_bits//8
        if not qrec.out_qs[0].signed:
            featuresize = -featuresize
        
        if isinstance(params, GatherNode):
            indexsize = -get_index_size(params.in_dims[0].shape[params.axis])

            in_shape = params.in_dims[0].shape

            outerdim = np.prod(in_shape[0:params.axis], initial=1)
            innerdim = in_shape[params.axis]
            innerstride = np.prod(in_shape[params.axis+1:], initial=1)
            indexlength = len(params.indices)
            isbatched = 0
        elif isinstance(params, GatherNDNode):
            x_shape, y_shape = params.in_dims[0].shape, params.indices.shape
            batch_dims = params.batch_dims

            y_shape_batch = y_shape[:batch_dims]
            y_shape_rest = y_shape[batch_dims:]
            x_shape_res = x_shape[batch_dims:]

            r_1 = y_shape_rest[-1]

            innerdim = np.prod(x_shape_res[:r_1], initial=1)
            innerstride = np.prod(x_shape_res[r_1:], initial=1)
            indexsize = -get_index_size(innerdim)
            indexlength = np.prod(y_shape_rest, initial=1)
            outerdim = np.prod(y_shape_batch, initial=1)
            isbatched = 1 if outerdim > 1 else 0
        else:
            raise NotImplementedError()

        attrs = {
            'in_dim': params.in_dims[0],
            'out_dim': params.out_dims[0],
            'indexlength': indexlength,
            'innerstride': innerstride,
            'innerdim': innerdim,
            'outerdim': outerdim,
            'featuresize': featuresize,
            'isbatched': isbatched,
            'indexsize': indexsize
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }

        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)

class GatherElementsKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = '''
// generator for {node_name} GatherElements {in_dim} -> {out_dim}
CNN_GatherElements("{cname}", {gen_ctrl},
            {featuresize}, {indexsize},
            {dim0}, {gather_dim}, {dim1},
            KOP_GATHER_ELEMENTS);
'''
    def __init__(self, cname, params: Union[GatherNode, GatherNDNode], qrec, gen_ctrl=None):
        gen_ctrl = get_gen_ctrl_argtype(gen_ctrl, cname, qrec.in_qs[0].dtype)

        if qrec.out_qs[0].is_floating:
            gen_ctrl.float_dump = 1

        featuresize = qrec.out_qs[0].dtype_bits//8
        if not qrec.out_qs[0].signed:
            featuresize = -featuresize
        indexsize = -get_index_size(params.in_dims[0].shape[params.axis])
        in_shape = params.in_dims[0].shape
        if params.axis == len(in_shape) - 1:
            dim0=0
            dim1=np.prod(in_shape[:params.axis], initial=1)
        else:
            dim0=np.prod(in_shape[:params.axis+1], initial=1)
            dim1=np.prod(in_shape[params.axis+1:], initial=1)

        gather_dim=in_shape[params.axis]

        attrs = {
            'in_dim': params.in_dims[0],
            'out_dim': params.out_dims[0],
            'dim0': dim0,
            'dim1': dim1,
            'gather_dim': gather_dim,
            'featuresize': featuresize,
            'indexsize': indexsize
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }

        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
