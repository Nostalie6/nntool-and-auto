# Copyright (C) 2023  GreenWaves TechnoLOGies, SAS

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

from typing import MutableSet

from nntool.graph.types import NNEdge, QuantizeMarkerNode, InsensitiveToQuantizationMixin
from nntool.quantization.qtype import QType
from nntool.utils.graph import GraphView

def propagate(G: GraphView, edge: NNEdge, direction: str, qtype: QType, visited: MutableSet[NNEdge]):
    if edge in visited:
        return
    visited.add(edge)
    node, idx = edge.to_pair if direction == "down" else edge.from_pair
    qrec = G.quantization[node.name]
    if direction == "down":
        qrec.in_qs[idx] = qtype
        if isinstance(node, InsensitiveToQuantizationMixin):
            for edge in G.out_edges(node):
                if edge not in visited:
                    propagate(G, edge, 'down', qtype, visited)
    else:
        qrec.out_qs[idx] = qtype
        if isinstance(node, InsensitiveToQuantizationMixin):
            for edge in G.in_edges(node):
                if edge not in visited:
                    propagate(G, edge, 'up', qtype, visited)
        for edge in G.indexed_out_edges(node)[idx]:
            if edge not in visited:
                propagate(G, edge, 'down', qtype, visited)

    qrec.ktype = "float" if qtype.is_floating else "scaled"

def propagate_quantize_markers(G: GraphView):
    markers = G.nodes(node_classes=QuantizeMarkerNode)
    while markers:
        node = markers.pop(0)
        visited = set()
        for edge in G.in_edges(node):
            propagate(G, edge, "up", node.qtype, visited)
        for edge in G.out_edges(node):
            propagate(G, edge, "down", node.qtype, visited)
        G.remove_and_reconnect(node, edge_class=NNEdge)
