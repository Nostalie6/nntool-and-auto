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

import math

import matplotlib.pyplot as plt
import numpy as np
from nntool.graph.types import ConstantInputNode
from nntool.utils.tabular import Tabular, TabularColumn, TabularColumnGroup


def scale_num(num):
    if not num:
        return ""
    if num > 1000000000:
        return "{:>.2f}G".format(num/1000000000)
    elif num > 1000000:
        return "{:>.2f}M".format(num/1000000)
    elif num > 1000:
        return "{:>.2f}K".format(num/1000)
    else:
        return "{:>d}".format(num)

def str_dim_xl(node, dim_name, dim_idx):
    dim = getattr(node, dim_name)[dim_idx]
    if dim.is_named:
        return [str(dim.c), str(dim.h), str(dim.w)]
    if dim.is_unknown:
        return ["N/A", "N/A", "N/A"]
    return dim.shape

def str_dim(node, dim_name, dim_idx):
    dim = getattr(node, dim_name)[dim_idx]
    return str(dim)

def str_dims(node, dim_name):
    return "\n".join([str(dim) for dim in getattr(node, dim_name) if dim is not None])

def get_dim(dims, idx):
    if idx < len(dims):
        return dims[idx]
    return None

def graph_walk(steps, liveness, quantization_set=None):
    active = 0

    for i, step in enumerate(steps):
        node = step['node']
        if isinstance(node, ConstantInputNode) and node.use_compressed:
            bits_per_element = node.compressed_value.bits
        elif quantization_set:
            bits_per_element = quantization_set[node.name].out_qs[0].bits
        else:
            bits_per_element = 8

        params_size = (node.get_parameter_size() * bits_per_element) // 8

        for t_name in step['start']:
            live = liveness[t_name]
            active += (live['dims'].size() * bits_per_element) // 8

        ops = node.compute_load()

        yield i, node, active, params_size, ops

        for t_name in step['end']:
            live = liveness[t_name]
            active -= (live['dims'].size() * bits_per_element) // 8

def get_opname(node):
    operation = getattr(node, 'op_name')
    return operation

def get_graph_memory_usage(steps, liveness, quantization_set=None):
    max_active = 0
    tot_params = 0
    for _, node, active, params_size, _ in graph_walk(steps, liveness, quantization_set):
        tot_params += params_size
        if active > max_active:
            max_active = active
    return max_active, tot_params

class GraphReporter():
    def __init__(self, do_totals=False, split_dims=False, show_constants=False):
        self._do_totals = do_totals
        self._split_dims = split_dims
        self._show_constants = show_constants

    def report(self, G, nodes=None) -> Tabular:
        if nodes is None:
            nodes = G.nodes()

        nodes = sorted(nodes, key=lambda x: x.step_idx)
        start_step = nodes[0].step_idx
        end_step = nodes[-1].step_idx

        steps = G.graph_state.steps
        liveness = G.graph_state.liveness
        first_node = steps[start_step]['node']
        active_order = "x".join(first_node.out_dims[0].order)
        tab = Tabular()
        self.do_headers(active_order, tab)

        max_active = 0
        tot_params = 0
        tot_ops = 0

        for i, node, active, params_size, ops in graph_walk(steps, liveness):
            if node.step_idx < start_step or node.step_idx > end_step:
                continue

            tot_params += params_size
            if ops:
                tot_ops += ops
            if active > max_active:
                max_active = active

            if self._show_constants or not isinstance(node, ConstantInputNode):
                self.do_operation(node, G, tab, i, active, params_size, ops)

        if start_step != end_step:
            self.check_do_totals(tab, max_active, tot_params, tot_ops)
        return tab

    def do_operation(self, node, G, tab, i, active, params_size, ops):
        operation = get_opname(node)

        in_edges = G.in_edges(node.name)
        in_edges.sort(key=lambda edge: edge.to_idx)
        in_steps = "\n".join([f'{edge.from_node.step_idx}/{edge.from_idx}' for edge in in_edges])

        if self._split_dims:
            s_in = str_dim_xl(node, 'in_dims', 0)
            s_out = str_dim_xl(node, 'out_dims', 0)

            tab.add_row([
                i,
                node.name,
                operation,
                get_dim(s_in, 0),
                get_dim(s_in, 1),
                get_dim(s_in, 2),
                get_dim(s_out, 0),
                get_dim(s_out, 1),
                get_dim(s_out, 2),
                in_steps,
                active,
                params_size,
                scale_num(ops),
                str(node),
                node.hints_str
            ])
        else:
            tab.add_row([
                i,
                node.name,
                operation,
                str_dims(node, 'in_dims'),
                str_dims(node, 'out_dims'),
                in_steps,
                active,
                params_size,
                scale_num(ops),
                str(node),
                node.hints_str
            ])

    def do_headers(self, active_order, tab):
        headers = [
            TabularColumn("Step", fmt="^d"),
            TabularColumn("Step name"),
            TabularColumn("Operation"),
        ]
        if self._split_dims:
            headers.append(
                TabularColumnGroup("Input Dims",
                                   [TabularColumn("C", fmt="^s"),
                                    TabularColumn("H", fmt="^s"),
                                    TabularColumn("W", fmt="^s")]))
            headers.append(
                TabularColumnGroup("Output Dims",
                                   [TabularColumn("C", fmt="^s"),
                                    TabularColumn("H", fmt="^s"),
                                    TabularColumn("W", fmt="^s")]))
        else:
            headers.append(
                TabularColumn("Input Dims\n({})".format(active_order), fmt="^s")
            )
            headers.append(
                TabularColumn("Output Dims\n({})".format(active_order), fmt="^s")
            )
        headers.extend([
            TabularColumn("Inputs", fmt="^s"),
            TabularColumn("Active\nsize", fmt="^d"),
            TabularColumn("Params\nsize", fmt="^d"),
            TabularColumn("Ops", fmt=">s"),
            TabularColumn("Params"),
            TabularColumn("Hints")
        ])

        tab.add_row(headers)

    def check_do_totals(self, tab, max_active, tot_params, tot_ops):
        if self._do_totals:
            if self._split_dims:
                tab.add_row(["", "Totals (#)\nMax active/Total params", "", "", "", "",
                             "", "", "", "", max_active, tot_params, scale_num(tot_ops), "", ""])
                tab.add_row(["", "Totals (#)\nMax mem usage", "", "", "", "", "", "", "",
                             "", "", max_active + tot_params, scale_num(tot_ops), "", ""])
            else:
                tab.add_row(["", "Totals (#)\nMax active/Total params",
                             "", "", "", "", max_active, tot_params, scale_num(tot_ops), "", ""])
                tab.add_row(["", "Totals (#)\nMax mem usage", "", "", "",
                             "", "", max_active + tot_params, scale_num(tot_ops), "", ""])

def plot_graph_sizes(G, normalized=False, tot_mem_usage=False, l2_size=None):
    nodes = G.nodes()
    nodes = sorted(nodes, key=lambda x: x.step_idx)
    start_step = nodes[0].step_idx
    end_step = nodes[-1].step_idx

    steps = G.graph_state.steps
    liveness = G.graph_state.liveness

    nodes_info = {}
    max_active = 0
    tot_params = 0
    tot_ops = 0
    for i, node, active, params_size, ops in graph_walk(steps, liveness):
        if node.step_idx < start_step or node.step_idx > end_step:
            continue

        tot_params += params_size
        if ops:
            tot_ops += ops
        else:
            ops = 0
        if active > max_active:
            max_active = active

        if isinstance(node, ConstantInputNode):
            key = G.out_edges(node)[0].to_node.name
            active = 0
            uncompressed_params_size = node.dims.size()
        else:
            key = node.name
            uncompressed_params_size = params_size

        if key in nodes_info:
            nodes_info[key][0] += active
            nodes_info[key][1] += params_size
            nodes_info[key][2] += uncompressed_params_size
            nodes_info[key][3] += ops
        else:
            nodes_info[key] = [active, params_size, uncompressed_params_size, ops]

    arr = np.array([v for v in nodes_info.values()])
    active_sizes = arr[:, 0]
    const_sizes = arr[:, 1]
    uncompr_const_sizes = arr[:, 2]
    ops_per_layer = arr[:, 3]

    # set width of bar
    barWidth = 0.35
    fig, axs = plt.subplots(figsize =(16, 9), dpi=180)
    
    # set height of bar
    x_names = [k for k in nodes_info.keys()]
    
    # Set position of bar on X axis
    br1 = np.arange(len(x_names))
    br2 = [x + barWidth for x in br1]

    # Make the plot
    lns = []
    if tot_mem_usage:
        lns.append(axs.bar(br1, (active_sizes - const_sizes) / 1024, color ='r', width = barWidth,
                edgecolor ='none', label ='activations'))
        lns.append(axs.bar(br1, const_sizes / 1024, color ='b', width = barWidth,
                edgecolor ='none', label ='constants', bottom=((active_sizes - const_sizes) / 1024)))
        axs1 = axs.twinx()
        lns.append(axs1.bar(br2, ops_per_layer / 1e6, width=barWidth, label ='ops', edgecolor ='none'))
        axs1.set_ylabel('MOps', fontweight ='bold', fontsize = 15)
        if l2_size:
            lns.append(axs.axhline(l2_size / 1024, 0, 1, color="black", linestyle="dashed", label="L2 limit"))
    elif normalized:
        lns.append(axs.bar(br1, 100 * (active_sizes - const_sizes) / max_active, color ='r', width = barWidth,
                edgecolor ='none', label ='activations'))
        lns.append(axs.bar(br2, 100 * const_sizes / tot_params, color ='b', width = barWidth,
                edgecolor ='none', label ='constants'))
        if np.any(uncompr_const_sizes - const_sizes):
            lns.append(axs.bar(br2, 100 * (uncompr_const_sizes - const_sizes) / tot_params, color ='g', width = barWidth,
                    edgecolor ='none', label ='uncompressed constants', bottom=(100 * const_sizes / tot_params)))
    else:
        lns.append(axs.bar(br1, (active_sizes - const_sizes) / 1024, color ='r', width = barWidth,
                edgecolor ='none', label ='activations'))
        lns.append(axs.bar(br2, const_sizes / 1024, color ='b', width = barWidth,
                edgecolor ='none', label ='constants'))
        if np.any(uncompr_const_sizes - const_sizes):
            lns.append(axs.bar(br2, (uncompr_const_sizes - const_sizes) / 1024, color ='g', width = barWidth,
                    edgecolor ='none', label ='uncompressed constants', bottom=(const_sizes / 1024)))

    # Adding Xticks
    axs.set_xlabel('Layer', fontweight ='bold', fontsize = 15)
    axs.set_ylabel('Size [kB]', fontweight ='bold', fontsize = 15)
    axs.set_xticks([r + barWidth / 2 for r in range(len(x_names))], x_names, rotation=90)

    labs = [l.get_label() for l in lns]
    axs.legend(lns, labs, loc="upper right")

    plt.show()
