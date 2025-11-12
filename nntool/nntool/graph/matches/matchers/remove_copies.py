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
from typing import Mapping, NamedTuple, Sequence

from nntool.graph.types import ConcatNode, CopyNode, NNEdge
from nntool.graph.types.base import NNNodeBase
from nntool.graph.types.tensor_shape import StackedEdgeMixin
from nntool.utils.graph import GraphView

from ..matcher import (Matcher, description, groups, match_name,
                       modifies_dimensions, run_after)
from .insert_copies import COPIES_BETWEEN_CLSES

LOG = logging.getLogger(__name__)

def validate_concat_axis(node):
    return not isinstance(node, ConcatNode) or node.no_model_code

class EdgeDir(NamedTuple):
    node: NNEdge
    direction: str

def do_check(node: NNNodeBase, edge: NNEdge, checks: Sequence[Mapping], direction):
    cls_key = f'{direction}_cls'
    func_key = f'check_{direction}'
    for check in checks:
        clses = check[cls_key]
        if isinstance(clses, type):
            clses = [clses]
        for cls_to_check in clses:
            if isinstance(cls_to_check, tuple):
                if not isinstance(node, cls_to_check[0]):
                    continue
                if direction == "from" and cls_to_check[1] == "down":
                    continue
                if direction == "to" and cls_to_check[1] == "up":
                    continue
            else:
                if not isinstance(node, cls_to_check):
                    continue
            if func_key in check and not check[func_key](node):
                continue
            if "check_edge" in check and not check["check_edge"](edge):
                continue
            return True
    return False

# def can_pass_node(node):
#     return node.exclude_from_generation

# def real_edge_up(G: GraphView, edge: NNEdge):
#     if can_pass_node(edge.from_node):
#         return real_edge_up(G, G.in_edges(edge.from_node)[0])
#     return edge.from_node, edge

# def real_edge_down(G: GraphView, edge: NNEdge):
#     if can_pass_node(edge.to_node):
#         return real_edge_up(G, G.out_edges(edge.to_node)[0])
#     return edge.to_node, edge

def explore(G: GraphView, edges: Sequence[EdgeDir], checks: Sequence[Mapping]):
    visited = set()
    while edges:
        edge, direction = edges.pop(0)
        if edge in visited:
            continue
        node = getattr(edge, "to_node" if direction == "down" else "from_node")
        if direction == "up":
            for out_edge in G.indexed_out_edges(node)[edge.from_idx]:
                if out_edge in visited or out_edge == edge:
                    continue
                edges.append(EdgeDir(out_edge, "down"))
            edges.append(EdgeDir(edge, "this"))
            continue
        if direction == "this":
            direction = "up"
        visited.add(edge)
        if direction == "up":
            if do_check(node, edge, checks, "from"):
                return node
        else:
            if do_check(node, edge, checks, "to"):
                return node
        if not node.exclude_from_generation and not edges:
            return False
        for in_edge in G.in_edges(node):
            if in_edge in visited:
                continue
            edges.append(EdgeDir(in_edge, "up"))
        if direction == "down":
            for out_edge in G.out_edges(node):
                if out_edge in visited:
                    continue
                edges.append(EdgeDir(out_edge, "down"))
    assert False, "graph issue"

@match_name("remove_copies")
@description("Remove unnecessary copies")
@modifies_dimensions(True)
@groups('*')
@run_after('remove_noops')
class MatchRemoveCopies(Matcher):

    def _match(self, G: GraphView, **kwargs):
        has_modified_graph = False
        nodes_to_remove = []
        for node in G.nodes(node_classes=CopyNode):
            from_node = explore(G, [EdgeDir(G.in_edges(node)[0], "up")], COPIES_BETWEEN_CLSES)
            to_node = explore(G, [EdgeDir(edge, "down") for edge in G.out_edges(node)], COPIES_BETWEEN_CLSES)

            if (from_node and to_node):
                if isinstance(from_node, StackedEdgeMixin) and isinstance(to_node, StackedEdgeMixin):
                    if not(from_node != to_node and (from_node.stack or to_node.stack) and from_node.stack == to_node.stack):
                        continue
                else:
                    continue
            nodes_to_remove.append(node)
        for node in nodes_to_remove:
            LOG.info(
                "remove redundant copy %s",
                node.name)
            has_modified_graph = True
            G.remove_and_reconnect(node, edge_class=NNEdge)
            if G.quantization:
                nid = node.name
                if nid in G.quantization:
                    del G.quantization[nid]


        return has_modified_graph
