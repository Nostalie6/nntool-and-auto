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

from nntool.graph.types.pooling import PoolingNodeBase
import logging
from copy import deepcopy

from nntool.graph.types import Conv2DNode, ConvFusionNode, TransposeConv2DNode
from nntool.quantization.qtype import QType

from ..adjust_base import AdjusterBase, handles

LOG = logging.getLogger(__name__)


@handles(Conv2DNode, TransposeConv2DNode)
class ConvAdjuster(AdjusterBase):
    def needs_adjust(self, G, node):
        names = node.in_dims[0].order
        if names != node.ker_in_order[0]:
            return True
        if node.in_dims[1].order != node.ker_in_order[1]:
            return True
        return False

    def adjust(self, G, node):
        modified = False
        # cope with insertion and removal of batch dimension
        if node.in_dims[0].order[0] == 'n' and node.ker_in_order[0][0] != 'n':
            node.ker_in_order[0] = ['n'] + node.ker_in_order[0]
        elif node.ker_in_order[0][0] == 'n' and node.in_dims[0].order[0] != 'n':
            node.ker_in_order[0] = node.ker_in_order[0][1:]
        # check that the transposed input 0 matches autotiler order
        names = node.in_dims[0].order
        if names != node.ker_in_order[0]:
            trans = self.adjust_in_out_order(
                G, node, names, order=node.ker_in_order[0], has_batch=node.batch is not None)
            # if G.quantization and G.quantization.stats[node.name]['range_in']:
            #     # Transpose stats because they might have been collected with a different order
            #     node_stat = G.quantization.stats[node.name]["range_in"][0].get("per_axis")
            #     if node_stat:
            #         G.quantization.stats[node.name]["range_in"][0]['per_axis'] = [node_stat[i] for i in trans]
            modified = True

        # if it doesn't then insert transpose before and after
        # check that the filter and bias match autotiler order
        if node.in_dims[1].order != node.ker_in_order[1]:
            modified = True
            LOG.debug("step %s: %s adjust weights %s => %s",
                      node.step_idx, node.name, node.filter_dim, " x ".join(node.ker_in_order[1]))
            trans = self.get_trans(node.filter_dim.order, node.ker_in_order[1])
            self.apply_input_trans(G, node, trans, index=1)
            node.filter_dim.impose_order(node.ker_in_order[1])
            if G.quantization:
                qrec = G.quantization.get(node.name, None)
                if qrec is None:
                    LOG.warning(
                        'quantization set on graph but quantization parameters '
                        'for %s not found during adjust', node.name)
                else:
                    wqtype = qrec.in_qs[1]
                    # if the weights are channel quantized we need to update the qrec
                    if isinstance(wqtype, QType) and wqtype.quantized_dimension is not None:
                        wqtype = deepcopy(wqtype)
                        wqtype.quantized_dimension = trans.index(
                            wqtype.quantized_dimension)
                        qrec.in_qs[1] = wqtype
                    if G.quantization.stats.get(node.name):
                        node_stat = G.quantization.stats[node.name]["range_in"][1].get("per_axis")
                        if node_stat:
                            G.quantization.stats[node.name]["range_in"][1]['per_axis'] = [node_stat[i] for i in trans]

        if G.quantization and node.out_dims[0].order != node.ker_out_order[0] and G.quantization.stats.get(node.name) and G.quantization.stats[node.name]['range_out']:
            trans = self.get_trans(
                node.out_dims[0].order, node.ker_out_order[0])
            node_stat = G.quantization.stats[node.name]["range_out"][0].get("per_axis")
            if node_stat:
                G.quantization.stats[node.name]["range_out"][0]['per_axis'] = [node_stat[i] for i in trans]

        return modified


@handles(ConvFusionNode, fusion_type=lambda x: x.startswith('conv') or x.startswith('transconv'))
class ConvFusionAdjuster(AdjusterBase):
    def needs_adjust(self, G, node):
        filter_node = node.contained_filters()[0]
        names = filter_node.in_dims[0].order
        if names != filter_node.ker_in_order[0]:
            return True
        if filter_node.in_dims[1].order != filter_node.ker_in_order[1]:
            return True
        return False

    def adjust(self, G, node):
        modified = False
        fusion_node = node
        filter_node = node.contained_filters()[0]

        # cope with insertion and removal of batch dimension
        if filter_node.in_dims[0].order[0] == 'n' and filter_node.ker_in_order[0][0] != 'n':
            filter_node.ker_in_order[0] = ['n'] + filter_node.ker_in_order[0]
        elif filter_node.ker_in_order[0][0] == 'n' and filter_node.in_dims[0].order[0] != 'n':
            filter_node.ker_in_order[0] = filter_node.ker_in_order[0][1:]
        # check that the transposed input 0 matches autotiler order
        names = filter_node.in_dims[0].order
        if names != filter_node.ker_in_order[0]:
            trans = self.adjust_in_out_order(G, filter_node, names, order=filter_node.ker_in_order[0],
                                             fusion=fusion_node, has_batch=filter_node.batch is not None)
            # if G.quantization and G.quantization.stats[node.name]['range_in']:
            #     # Transpose stats because they might have been collected with a different order
            #     node_stat = G.quantization.stats[node.name]["range_in"][0].get("per_axis")
            #     if node_stat:
            #         G.quantization.stats[node.name]["range_in"][0]['per_axis'] = [node_stat[i] for i in trans]
            modified = True

        # if it doesn't then insert transpose before and after
        # check that the filter and bias match autotiler order
        if filter_node.in_dims[1].order != filter_node.ker_in_order[1]:
            modified = True
            LOG.debug("step %s: %s adjust weights %s => %s",
                      node.step_idx, node.name, filter_node.filter_dim, " x ".join(filter_node.ker_in_order[1]))
            trans = self.get_trans(
                filter_node.filter_dim.order, filter_node.ker_in_order[1])
            self.apply_input_trans(G, node, trans, index=1)
            filter_node.filter_dim.impose_order(filter_node.ker_in_order[1])
            if G.quantization:
                qrec = G.quantization.get(node.name, None)
                if qrec is None:
                    LOG.warning(
                        'quantization set on graph but quantization parameters '
                        'for %s not found during adjust', node.name)
                else:
                    wqtype = qrec.in_qs[1]
                    # if the weights are channel quantized we need to update the qrec
                    if isinstance(wqtype, QType) and wqtype.quantized_dimension is not None:
                        wqtype = deepcopy(wqtype)
                        wqtype.quantized_dimension = trans.index(
                            wqtype.quantized_dimension)
                        qrec.in_qs[1] = wqtype
                    G.quantization[(fusion_node.name, filter_node.name)].in_qs[1] = wqtype
                    if G.quantization.stats.get(node.name):
                        node_stat = G.quantization.stats[node.name]["range_in"][1].get("per_axis")
                        if node_stat:
                            G.quantization.stats[node.name]["range_in"][1]['per_axis'] = [node_stat[i] for i in trans]

        if G.quantization and filter_node.out_dims[0].order != filter_node.ker_out_order[0] and G.quantization.stats.get(node.name) and G.quantization.stats[node.name]['range_out']:
            trans = self.get_trans(
                filter_node.out_dims[0].order, filter_node.ker_out_order[0])
            node_stat = G.quantization.stats[node.name]["range_out"][0].get("per_axis")
            if node_stat:
                G.quantization.stats[node.name]["range_out"][0]['per_axis'] = [node_stat[i] for i in trans]

        pool_node = next(iter([node for node in fusion_node.contained_nodes()
                               if isinstance(node, PoolingNodeBase)]), None)
        if pool_node:
            pool_node.ker_in_order = [filter_node.ker_out_order[0]]
            pool_node.in_dims_hint = [filter_node.ker_out_order[0]]
            pool_node.out_dims_hint = [filter_node.ker_out_order[0]]

        return modified
