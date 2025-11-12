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

import logging

import numpy as np

from nntool.graph.dim import PAD_HORIZ_DIMS, PAD_VERT_DIMS
from nntool.graph.types import Conv2DNode, ConvFusionNode
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, groups, match_name, run_after, needs_valid_dimension,
                       run_qtune_on_match)

LOG = logging.getLogger(__name__)

@groups('*')
@match_name("trim_unused_kernel")
@run_qtune_on_match
@run_after('remove_split_unused')
@description("removes portions of filter kernel if they are only used with zero padding")
@needs_valid_dimension
class TrimUnusedKernelMatch(Matcher):
    def _match(self, G: GraphView, **kwargs) -> bool:

        graph_changed = False
        for start_node in G.nodes(node_classes=(Conv2DNode, ConvFusionNode)):
            filter_node = start_node.contained_filters()[0] if isinstance(start_node, ConvFusionNode) else start_node
            weights_node = G.indexed_in_edges(start_node)[1].from_node
            changes = []
            for dim, pad_dims in [("h", PAD_VERT_DIMS), ("w", PAD_HORIZ_DIMS)]:
                dilation = getattr(filter_node.dilation, dim)
                stride = getattr(filter_node.stride, dim)
                inp_dim = getattr(filter_node.in_dims[0], dim)
                kernel_dim = getattr(filter_node.filter_dim, dim)
                if kernel_dim <= inp_dim:
                    continue
                padl, padr = [getattr(filter_node.padding, dim) for dim in pad_dims]
                axis = filter_node.filter_dim.get_order_idx(dim)

                # dilate the kernel dimension
                dilated_kernel_dim = kernel_dim + (kernel_dim - 1) * (dilation - 1)
                padded_width = inp_dim + padl + padr

                # check if dilated kernel is bigger that the padded input width
                if padded_width < dilated_kernel_dim:
                    # in the case of dilation make sure that we do not reduce the input width
                    # when the dilated kernel does not align.
                    # TODO - This needs testing
                    unusedf = dilated_kernel_dim - padded_width
                    undilatedf = ((dilation * unusedf) + dilation - 1)//dilation
                    dilatedf = unusedf + (unusedf - 1) * (dilation - 1)
                    if unusedf != dilatedf:
                        if filter_node.pad_type != "zero":
                            continue
                        changes.append(f'increase pad {pad_dims[1]} by {unusedf}')
                        padr += unusedf
                        setattr(filter_node.padding, pad_dims[1], padr)
                    else:
                        changes.append(f'reduce {dim} kernel width by {undilatedf}')
                        # reduce the kernel size so that it matches the padded input width
                        weights_node.value = np.delete(weights_node.value, np.s_[-undilatedf:], axis)
                        setattr(filter_node.filter_dim, dim, kernel_dim - undilatedf)
                        kernel_dim -= undilatedf
                if filter_node.pad_type != "zero":
                    continue

                # calculate the actual used portion of the input
                used_width = (((padded_width - dilated_kernel_dim)//stride) + dilated_kernel_dim)
                unused_width = padded_width - used_width

                unusedl = min(kernel_dim - padr - inp_dim - unused_width, padl)
                unusedr = min(kernel_dim - padl - inp_dim, padr)
                if unusedl > 0:
                    undilatedl = ((dilation * unusedl) + dilation - 1)//dilation
                    if undilatedl > 0:
                        changes.append(f'reduce {pad_dims[0]} by {undilatedl}')
                        # unused kernel on the left - reduce lpad and kernel by this amount
                        weights_node.value = np.delete(weights_node.value, np.s_[:undilatedl], axis)
                        setattr(filter_node.filter_dim, dim, kernel_dim - undilatedl)
                        kernel_dim -= undilatedl
                        setattr(filter_node.padding, pad_dims[0], padl - undilatedl)
                if unusedr > 0:
                    undilatedr = ((dilation * unusedr) + dilation - 1)//dilation
                    if undilatedr > 0:
                        changes.append(f'reduce {pad_dims[1]} by {undilatedr}')
                        # unused kernel on the right - reduce rpad and kernel by this amount
                        weights_node.value = np.delete(weights_node.value, np.s_[-undilatedr:], axis)
                        setattr(filter_node.filter_dim, dim, kernel_dim - undilatedr)
                        kernel_dim -= undilatedr
                        setattr(filter_node.padding, pad_dims[1], padr - undilatedr)
                assert kernel_dim > 0
            if changes:
                graph_changed = True
                LOG.info(f'on filter {filter_node.name} {", ".join(changes)}')

        return graph_changed
