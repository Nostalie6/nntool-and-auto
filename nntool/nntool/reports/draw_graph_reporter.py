# Copyright (C) 2020, 2023  GreenWaves Technologies, SAS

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

import tempfile
import typing
from abc import ABC

import numpy as np
from graphviz import Digraph, nohtml
from matplotlib import cm

from nntool.expressions.symbolic.basic import CompoundFunction
from nntool.expressions.symbolic.symbol import Constant, InfosRef, Variable
from nntool.graph.types import ExpressionFusionNode, FusionNodeBase, NNNodeBase
from nntool.graph.types.activations import ActivationNodeBase
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.graph.types.fusions import FusionInputNode, FusionOutputNode
from nntool.graph.types.rnn import RNNNodeBase
from nntool.graph.types.tensor_shape import StackedEdgeMixin

from .reporter_constants import MAX_PORTS

if typing.TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph

class ColorRange(ABC):
    def get_color_out(self, node, out_idx):
        pass

class QSNRColorRange(ColorRange):
    def __init__(self, qsnr_res, n_colors=10):
        qsnr_res = np.atleast_1d(qsnr_res)
        step = (qsnr_res.max() - qsnr_res.min())/n_colors
        colors = tuple(
            ["#"+"".join(f"{int(digit*255):02X}" for digit in color[:3])
            #pylint: disable=no-member
            for color in cm.RdBu(np.flip(np.linspace(0, 1.0, n_colors)))])
        self._heat_range = [
            colors[int(min(max((val-qsnr_res.min())/step, 0), n_colors - 1))] for val in qsnr_res
        ]

    def get_color_out(self, node, out_idx):
        return self._heat_range[node.step_idx]



def str_shape(shape):
    if shape is None:
        return ""
    return "x".join(str(dim) for dim in shape)


# def make_ports(name, num, is_in):
#     label = "in" if is_in else "o"
#     if num > MAX_PORTS:
#         [f'{name}:{label}1' for idx in range(num)]
#     return [f'{name}:{label}{idx}' for idx in range(num)]


# def make_labels(num, is_in):
#     label = "in" if is_in else "o"
#     if num == 1 or num > MAX_PORTS:
#         return [f'<{label}0>']
#     return [f'<{label}{idx}>{idx}' for idx in range(num)]

def make_ports(name, num, is_in):
    label = "in" if is_in else "o"
    mult = num/MAX_PORTS if num > 10 else 1
    return [f'{name}:{label}{int(idx/mult)}' for idx in range(num)]


def make_labels(num, is_in):
    label = "in" if is_in else "o"
    if num == 1:
        return [f'<{label}0>']
    if num <= MAX_PORTS:
        return [f'<{label}{idx}>{idx}' for idx in range(num)]
    res = []
    start = 0
    mult = num/MAX_PORTS if num > 10 else 1
    end = mult
    for idx in range(MAX_PORTS):
        res.append(f'<{label}{idx}>{int(start)}-{int(end)}')
        start += mult
        end += mult
    return res


class DrawGraphReporter():
    def __init__(self):
        self._name_cache = None

    @staticmethod
    def dim_or_error(dims, idx):
        if dims is None or len(dims) <= idx:
            return "not set", True
        return f'({dims[idx]})', False

    @staticmethod
    def get_ports(all_ports, edge):
        if edge.from_node in all_ports:
            out_port = all_ports[edge.from_node][1][edge.from_idx]
        else:
            out_port = None
        if edge.to_node in all_ports:
            in_port = all_ports[edge.to_node][0] and all_ports[edge.to_node][0][edge.to_idx]
        else:
            in_port = None
        return out_port, in_port

    # @staticmethod
    # def add_edges(node, dir_name, num, names):
    #     if num > 1:
    #         label = 'i' if dir_name == 'in' else 'o'
    #         ports = [f'{node.name}:{label}{idx}' for idx in range(num)]
    #         edges = "|".join(
    #             [f'<{label}{idx}> {idx}' for idx in range(num)])
    #         names.append(f'{{{edges}}}')
    #     else:
    #         ports = [f'{node.name}:name'] * num
    #     return ports

    @staticmethod
    def insert_tag(idx, tag, names):
        if idx >= len(names):
            raise ValueError()
        name = names[idx]
        if isinstance(name, str):
            names[idx] = f'{tag} {name}'
            return
        name = name[0]
        names[idx] = [f'{tag} {name}'] + names[idx][1::]
        return

    @staticmethod
    def get_label(node, anon, qrec):
        if hasattr(node, 'graph_label'):
            node_label = node.graph_anon_label if anon else node.graph_label()
        else:
            node_label = [node.name]
        if qrec and hasattr(node, 'graph_qrec_label'):
            node_label += node.graph_qrec_label(qrec)
        return node_label

    @staticmethod
    def build_nodebox(node, parent, ports, num_in, num_out, anon=False, qrecs=None):
        names = []
        if qrecs:
            if isinstance(node, FusionNodeBase):
                qrec = [qrecs.get(node.name)]
                if qrec:
                    qrec += [qrecs.get((node.name, n.name)) for n in node.contained_nodes()]
            else:
                if parent:
                    qrec = qrecs.get((parent.name, node.name))
                else:
                    qrec = qrecs.get(node.name)
        else:
            qrec = None

        if num_in > 1 and num_in <= MAX_PORTS:
            ports[0] = make_ports(node.name, num_in, True)
            edges = make_labels(num_in, True)
            names.append(edges)
            names.extend(DrawGraphReporter.get_label(node, anon, qrec))
        else:
            ports[0] = [f'{node.name}:name'] * num_in
            names.extend(DrawGraphReporter.get_label(node, anon, qrec))
            DrawGraphReporter.insert_tag(0, '<name>', names)

        if num_out > 1 and num_out <= MAX_PORTS:
            ports[1] = make_ports(node.name, num_out, False)
            edges = make_labels(num_out, False)
            names.append(edges)
        else:
            if len(names) == 1:
                ports[1] = [f'{node.name}:name'] * num_out
            else:
                ports[1] = [f'{node.name}:bottom'] * num_out
                DrawGraphReporter.insert_tag(-1, '<bottom>', names)
        names = [name if isinstance(
            name, str) else f'{{{"|".join(name)}}}' for name in names]
        names = f'{{{"|".join(name for name in names)}}}'
        return names

    def init_name_cache(self):
        self._name_cache = {}

    def reset_name_cache(self):
        self._name_cache = None

    def get_next(self, name_type):
        next_idx = self._name_cache.setdefault(name_type, 0)
        next_id = f'{name_type}{next_idx}'
        self._name_cache[name_type] = next_idx + 1
        return next_id

    def out_label(self, G, edge, qrecs, parent=None, to_node=True, from_node=True):
        node = edge.from_node
        idx = edge.from_idx
        if qrecs:
            nid = node.name if parent is None else (parent.name, node.name)
            if from_node:
                qrec = qrecs.get(nid)
                if qrec is None:
                    qtype = 'no qrec'
                else:
                    qtype = qrec.out_qs[idx] if qrec.out_qs and idx < len(
                        qrec.out_qs) else None
                    if not qtype:
                        qtype = 'no qtype'
            else:
                qtype = "n/a"
            if to_node:
                nid = edge.to_node.name if parent is None else (
                    parent.name, edge.to_node.name)
                to_qrec = qrecs.get(nid)
                if to_qrec is None:
                    return f'{qtype}/no qrec', True
                to_qtype = to_qrec.in_qs[edge.to_idx] if to_qrec.in_qs and edge.to_idx < len(
                    to_qrec.in_qs) else None
                if not to_qtype:
                    return f'{qtype}/no qtype', True
            else:
                to_qtype = "n/a"
            if not to_node:
                assert from_node
                return str(qtype), False
            if not from_node:
                return str(to_qtype), False
            if not to_qtype.quantization_equal(qtype):
                return f'{qtype}/{to_qtype}', True
            return str(qtype), False
        else:
            if node.out_dims:
                return f'({node.out_dims[idx]})', False
            return 'not set', True

    def in_label(self, G, edge, qrecs, parent=None, to_node=True, from_node=True):
        node = edge.to_node
        idx = edge.to_idx
        if qrecs:
            if to_node:
                nid = node.name if parent is None else (parent.name, node.name)
                qrec = qrecs.get(nid)
                if qrec is None:
                    qtype = 'no qrec'
                else:
                    qtype = qrec.in_qs[idx] if qrec.in_qs and idx < len(
                        qrec.in_qs) else None
                    if qtype is None:
                        return 'no qtype', True
            else:
                qtype = "n/a"
            if from_node:
                nid = edge.from_node.name if parent is None else (
                    parent.name, edge.from_node.name)
                from_qrec = qrecs.get(nid)
                if from_qrec is None:
                    return f'no qrec/{qtype}', True
                from_qtype = from_qrec.out_qs[edge.from_idx] if from_qrec.out_qs and edge.from_idx < len(
                    from_qrec.out_qs) else None
                if not from_qtype:
                    return f'no qtype/{qtype}', True
            else:
                from_qtype = "n/a"
            if not from_node:
                assert to_node
                return str(qtype), False
            if not to_node:
                return str(from_qtype), False
            if not from_qtype.quantization_equal(qtype):
                return f'{from_qtype}/{qtype}', True
            return str(qtype), False
        elif isinstance(node, NNNodeBase):
            if node.in_dims:
                return self.dim_or_error(node.in_dims, idx)
            return 'not set', True
        return '', False

    def report_graph(self, G: "NNGraph", dot, all_ports, fake_idx, nodes=None, all_dims=False,
                     anonymise=False, expressions=False, qrecs=None, fusions=False, parent=None,
                     edge_colors=None, subgraph=False, exp_name_labels=False):
        if nodes is None:
            nodes = set(node for node in G.nodes() if not isinstance(
                node, ConstantInputNode))
        for node in G.topological_sort():
            if node not in nodes:
                continue
            if isinstance(node, (FusionInputNode)):
                continue
            if expressions and isinstance(node, ExpressionFusionNode):
                all_ports[node] = self.report_expression(
                    dot, G, node, anonymise=anonymise, report_quantized=expressions == "quantized",
                    qrecs=qrecs, parent=parent, exp_name_labels=exp_name_labels)
            elif fusions and isinstance(node, FusionNodeBase) and node.quantize_internals:
                all_ports[node] = self.report_fusion(
                    dot, G, node, all_ports, fake_idx, all_dims=all_dims,
                    anonymise=anonymise, expressions=expressions, qrecs=qrecs)

            else:
                num_in_edges = len(G.indexed_in_edges(node.name))
                num_out_edges = len(G.indexed_out_edges(node.name))
                ports = all_ports.setdefault(node, [None] * 2)
                if not isinstance(node, FusionOutputNode):
                    names = self.build_nodebox(
                        node, parent, ports, num_in_edges, num_out_edges, anon=anonymise, qrecs=qrecs)
                    if not isinstance(node, NNNodeBase):
                        dot.node(node.name, nohtml(names),
                                 shape='record', color='black')
                    else:
                        try:
                            if node.no_model_code:
                                color = "green" if isinstance(node, StackedEdgeMixin) and node.stack and len(node.stack.nodes) > 1 else "blue"
                            else:
                                color = "orange"
                        except (AttributeError, IndexError):
                            color = 'red'
                        dot.node(node.name, nohtml(names), shape='record',
                                 xlabel=f"{node.step_idx}" if parent is None else "",
                                 color=color)
            for edge in G.in_edges(node.name):
                if edge.from_node not in nodes:
                    if not all_dims:
                        continue

                out_port, in_port = self.get_ports(all_ports, edge)
                if edge_colors:
                    color = edge_colors.get_color_out(edge.from_node, edge.from_idx)
                else:
                    color = "black"
                if edge.from_node in nodes:
                    from_node_id = self.get_from_id(all_ports, edge, out_port)
                    to_node_id = self.get_to_id(all_ports, edge, in_port)
                    edge_label, edge_error = self.in_label(
                        G, edge, qrecs, parent=parent,
                        from_node=not isinstance(
                            edge.from_node, FusionInputNode),
                        to_node=not isinstance(edge.to_node, FusionOutputNode))
                    if edge_error:
                        color = "red"
                    dot.edge(
                        from_node_id,
                        to_node_id,
                        xlabel=edge_label,
                        color=color)
                else:
                    fake_name = f'fake_{fake_idx}'
                    fake_idx += 1
                    dot.node(fake_name, shape='point', fillcolor='black')
                    to_node_id = self.get_to_id(all_ports, edge, in_port)
                    edge_label, edge_error = self.in_label(
                        G, edge, qrecs, parent=parent)
                    if edge_error:
                        color = "red"
                    dot.edge(
                        fake_name,
                        to_node_id,
                        xlabel=edge_label,
                        color=color)
            if not all_dims:
                continue

            for edge_group in G.indexed_out_edges(node.name):
                if any(edge.to_node in nodes for edge in edge_group):
                    continue
                edge = edge_group[0]
                if edge_colors:
                    color = edge_colors.get_color_out(edge.from_node, edge.from_idx)
                else:
                    color = "black"
                out_port, _ = self.get_ports(all_ports, edge)
                fake_name = f'fake_{fake_idx}'
                fake_idx += 1
                dot.node(fake_name, shape='plaintext',
                         label=' ', fillcolor='black')
                from_node_id = self.get_from_id(all_ports, edge, out_port)
                edge_label, edge_error = self.out_label(
                    G, edge, qrecs, parent=parent,
                    from_node=not isinstance(
                        edge.from_node, FusionInputNode),
                    to_node=not isinstance(edge.to_node, FusionOutputNode))
                dot.edge(
                    from_node_id,
                    fake_name,
                    xlabel=edge_label,
                    color="red" if edge_error else color)

    def report(self, G: "NNGraph", nodes=None, graph_format='PDF', all_dims=False,
               filename=None, view=True, anonymise=False, expressions=False, quant_labels=False, fusions=False,
               comment=None, edge_heat=None, exp_name_labels=False):

        if edge_heat:
            edge_colors = ColorRange(edge_heat)
        else:
            edge_colors = None
        if quant_labels or expressions == "quantized":
            if G.quantization is None:
                raise ValueError("graph is not quantized")
            qrecs = G.quantization
        else:
            qrecs = None
        self.init_name_cache()
        all_ports = {}
        graph_name = G.name if hasattr(G, 'name') else 'graph'
        if comment is None:
            comment = graph_name
        dot = Digraph(
            body=[
                f'comment="{comment}"\n',
                # These stop endless layout hangs but may result in bad layout
                'maxiter=5000\n',
                'nslimit=2\n',
                'nslimit1=2\n'
            ],
            comment=comment,
            format=graph_format,
            node_attr={
                'height': '.1'},
            edge_attr={'fontsize': '10.0'})
        fake_idx = 0
        self.report_graph(G, dot, all_ports, fake_idx, nodes=nodes, all_dims=all_dims,
                          anonymise=anonymise, expressions=expressions, qrecs=qrecs, fusions=fusions,
                          edge_colors=edge_colors, exp_name_labels=exp_name_labels)

        # dot = dot.unflatten(stagger=2)
        if filename:
            dot.render(filename, cleanup=True)
        if view:
            filename = tempfile.mktemp('.gv')
            dot.view(filename, cleanup=True, quiet=True)
        self.reset_name_cache()
        return dot

    @staticmethod
    def get_from_id(subgraphs, edge, out_port):
        if edge.from_node in subgraphs:
            from_node_id = subgraphs[edge.from_node][1][edge.from_idx]
        else:
            from_node_id = f'{edge.from_node.name}:{out_port}'
        return from_node_id

    @staticmethod
    def get_to_id(subgraphs, edge, in_port):
        if edge.to_node in subgraphs and subgraphs[edge.to_node][0]:
            to_node_id = subgraphs[edge.to_node][0][edge.to_idx]
        else:
            to_node_id = f'{edge.to_node.name}:{in_port}'
        return to_node_id

    def report_expression(self, dot: Digraph, G: "NNGraph",
                          node: ExpressionFusionNode, report_quantized=False, anonymise=False,
                          qrecs=None, parent=None, exp_name_labels=False):
        if report_quantized:
            nid = node.name if parent is None else (parent.name, node.name)
            if qrecs is None or nid not in qrecs:
                raise ValueError(
                    f'requested drawing quantized expression {node.name} but it is not quantized')
            func_col = qrecs[nid].cache['qfunc_col']
        else:
            func_col = node.func_col
        self.report_expression_subgraph(
            dot, anonymise, func_col, node.name, f"{node.step_idx}" if parent is None else "", qrecs, exp_name_labels)

        return [node.input_symbols, node.output_symbols]

    def report_expression_subgraph(self, dot: Digraph, anonymise, func_col, name, label, qrecs, exp_name_labels):
        intermediates = {}
        with dot.subgraph(name=f'cluster{name}',
                          graph_attr={
                              'style': 'dashed',
                              'label': label,
                              'labelloc': 't',
                              'labeljust': 'l'},
                          node_attr={'style': 'solid(dashed)'}) as sub:
            for var, func in func_col:
                node_id, shape, qrec_str, qrec_err = self.report_symbol(
                    sub, func, intermediates, anonymise=anonymise, qrecs=qrecs, exp_name_labels=exp_name_labels)
                if var:
                    var_name = self.get_next('Var') if anonymise else var.name
                    if node_id == var.name:
                        intermediates[node_id] = shape
                    else:
                        dot.node(var.name, nohtml(var_name),
                                 shape='plaintext', fontsize='10.0')
                        label = qrec_str if qrec_str else f'{str_shape(shape)}'
                        sub.edge(
                            node_id, var.name,
                            xlabel=label,
                            color="red" if shape is None or qrec_err else "black")

    def report_fusion(self, dot: Digraph, G: "NNGraph",
                      node: FusionNodeBase, all_ports, fake_idx, nodes=None, all_dims=False,
                      anonymise=False, expressions=False, qrecs=None):

        inputs_by_idx = sorted(node.subgraph.nodes(
            node_classes=FusionInputNode), key=lambda x: x.idx)
        outputs_by_idx = sorted(node.subgraph.nodes(
            node_classes=FusionOutputNode), key=lambda x: x.idx)

        input_symbols = []
        output_symbols = []
        for input_node in inputs_by_idx:
            dot.node(input_node.name, nohtml(input_node.name),
                     shape='plaintext', fontsize='10.0')
            all_ports[input_node] = [[input_node.name], [input_node.name]]
            input_symbols.append(input_node.name)
        for output_node in outputs_by_idx:
            dot.node(output_node.name, nohtml(output_node.name),
                     shape='plaintext', fontsize='10.0')
            all_ports[output_node] = [[output_node.name], [output_node.name]]
            output_symbols.append(output_node.name)
        with dot.subgraph(name=f'cluster{node.name}',
                          graph_attr={
                              'style': 'dashed',
                              'label': f"{node.step_idx}",
                              'labelloc': 't',
                              'labeljust': 'l'},
                          node_attr={'style': 'solid(dashed)'}) as sub:
            self.report_graph(node.subgraph, sub, all_ports, fake_idx, all_dims=all_dims,
                              anonymise=anonymise, expressions=expressions, qrecs=qrecs, parent=node)
        return [input_symbols, output_symbols]

    def report_symbol(self, dot: Digraph, symbol, intermediates, anonymise=False, qrecs=None, exp_name_labels=False):
        if isinstance(symbol, Variable):
            if symbol.name in intermediates:
                return symbol.name, intermediates[symbol.name], "", False
            var_name = self.get_next('Var') if anonymise else symbol.name

            qrec_str = ""
            qrec_err = False
            if symbol.qrec and qrecs:
                qrec_str = str(symbol.qrec)
                if symbol.external_edge and qrecs:
                    ext_node_name, ext_dir, ext_idx = symbol.external_edge
                    ext_qrec = qrecs.get(ext_node_name)
                    if ext_qrec:
                        qtype = ext_qrec.in_qs[ext_idx] if ext_dir == "in" else ext_qrec.out_qs[ext_idx]
                        if symbol.qrec.to_qtype() != qtype:
                            qrec_str = f"{qtype}/{symbol.qrec.to_qtype()}"
                            qrec_err = True
            dot.node(symbol.name, nohtml(var_name),
                     shape='plaintext', fontsize='10.0')
            return symbol.name, symbol.shape, qrec_str, qrec_err
        if isinstance(symbol, (Constant, InfosRef)):
            const_name = self.get_next('Const')
            val = 'Const' if anonymise else symbol.value.item()
            dot.node(const_name,
                     f'{"*" if isinstance(symbol, InfosRef) else ""}{val}',
                     shape='oval',
                     fontsize='10.0')
            return const_name, symbol.shape, str(symbol.qrec) if qrecs and symbol.qrec else "", False
        func_label = self.get_next(
            'Op') if anonymise else (symbol.name if exp_name_labels else symbol.draw_name())
        if isinstance(symbol, CompoundFunction):
            with dot.subgraph(name=f'cluster{symbol.name}',
                              graph_attr={
                                  'style': 'dashed',
                                  'label': func_label,
                                  'labelloc': 't',
                                  'labeljust': 'l'},
                              node_attr={'style': 'solid(dashed)'}) as sub:
                return self.report_symbol(sub, symbol.inner_function, intermediates, anonymise=anonymise, qrecs=qrecs, exp_name_labels=exp_name_labels)

        return self.report_inner_symbols(dot, symbol, intermediates, func_label, anonymise=anonymise, qrecs=qrecs, exp_name_labels=exp_name_labels)

    def report_inner_symbols(self, dot: Digraph, symbol, intermediates, func_label, anonymise=False, qrecs=None, exp_name_labels=False):
        ids_and_shapes = [self.report_symbol(dot, sym, intermediates, anonymise=anonymise, qrecs=qrecs, exp_name_labels=exp_name_labels)
                          for sym in symbol.contents]
        dot.node(symbol.name, nohtml(func_label), shape='record')
        for child_id, shape, qrec_str, qrec_err in ids_and_shapes:
            label = qrec_str if qrec_str else f'{str_shape(shape)}'
            dot.edge(child_id,
                     symbol.name,
                     xlabel=label,
                     color="red" if shape is None or qrec_err else "black")
        try:
            symbol_shape = symbol.shape
        except ValueError:
            symbol_shape = None
        return symbol.name, symbol_shape, str(symbol.qrec) if qrecs and symbol.qrec else "", False
