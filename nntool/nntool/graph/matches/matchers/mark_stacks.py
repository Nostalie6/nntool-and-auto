# # Copyright (C) 2023  GreenWaves Technologies, SAS

# # This program is free software: you can redistribute it and/or modify
# # it under the terms of the GNU Affero General Public License as
# # published by the Free Software Foundation, either version 3 of the
# # License, or (at your option) any later version.

# # This program is distributed in the hope that it will be useful,
# # but WITHOUT ANY WARRANTY; without even the implied warranty of
# # MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# # GNU Affero General Public License for more details.

# # You should have received a copy of the GNU Affero General Public License
# # along with this program.  If not, see <https://www.gnu.org/licenses/>.

# from itertools import permutations
# import logging
# from typing import Sequence, Set

# from nntool.graph.types import ConcatNode, CopyNode, NNEdge, SplitNode
# from nntool.graph.types.base import NNNodeBase
# from nntool.graph.types.tensor_shape import ReshapeNode, StackedEdgeMixin
# from nntool.utils.graph import GraphView
# from nntool.utils.tensor_stacks import TensorStackSegment, TensorStacks, TensorStack

# from ..matcher import (Matcher, description, groups, match_name, run_after,
#                        run_again_on_match, run_qtune_on_match)

# LOG = logging.getLogger(__name__)

# def mark_stacks(
#         G, node: NNNodeBase, internal_edges: Set[NNEdge], visited: Set[NNEdge],
#         stacks: TensorStacks, cur_stack: TensorStack=None, cur_seg: TensorStackSegment=None):
#     in_edges = [edge for edge in internal_edges if edge.to_node == node]
#     if not all(edge in visited for edge in in_edges):
#         return
#     if isinstance(node, (CopyNode, ReshapeNode)):
#         edges = G.out_edges(node)
#         for edge in edges:
#             if edge in visited:
#                 continue
#             visited[edge] = (cur_stack, cur_seg)
#             mark_stacks(G, edge.to_node, internal_edges, visited, stacks, cur_stack=cur_stack, cur_seg=cur_seg)
#     elif isinstance(node, StackedEdgeMixin):
#         if not node.no_model_code:
#             return
#         if isinstance(node, ConcatNode):
#             if cur_stack is None:
#                 merged_to_stack = True
#                 cur_stack = stacks.from_concat(node)
#             else:
#                 in_segs = tuple(visited.get(edge) if edge in visited else None for edge in G.indexed_in_edges(node))
#                 in_edges = tuple(edge if edge in internal_edges else None for edge in G.indexed_in_edges(node))
#                 merged_to_stack = stacks.concat_on_output(
#                     node,
#                     cur_stack,
#                     cur_seg,
#                     in_segs,
#                     in_edges)
#                 if not merged_to_stack:
#                     cur_stack = stacks.from_concat(node)
#         elif isinstance(node, SplitNode):
#             if cur_stack is None:
#                 merged_to_stack = True
#                 cur_stack = stacks.from_split(node)
#             else:
#                 merged_to_stack = stacks.split_on_output(node, cur_stack, cur_seg)
#                 if not merged_to_stack:
#                     cur_stack = stacks.from_split(node)

#         for idx, bundle in enumerate(G.indexed_out_edges(node)):
#             for edge in bundle:
#                 if edge not in internal_edges:
#                     continue
#                 cur_stack, seg = stacks.output_seg(node, idx)
#                 if edge in visited:
#                     visited[edge] = (cur_stack, seg)
#                     continue
#                 visited[edge] = (cur_stack, seg)
#                 mark_stacks(G, edge.to_node, internal_edges, visited, stacks, cur_stack=cur_stack, cur_seg=seg)

# def walk_undirected(G, edge, edges, visited, edge_path, direction="down"):
#     if edge in visited:
#         return
#     visited.add(edge)
#     node = edge.from_node if direction == "up" else edge.to_node
#     if isinstance(node, StackedEdgeMixin):
#         if not node.no_model_code:
#             return
#         edges |= edge_path
#     elif not isinstance(node, (ReshapeNode, CopyNode)):
#         return
#     for edge in G.in_edges(node):
#         walk_undirected(G, edge, edges, visited, edge_path|{edge}, direction="up")
#     for edge in G.out_edges(node):
#         walk_undirected(G, edge, edges, visited, edge_path|{edge})

# def connected_nodes(G, start_node):
#     edges = set()
#     visited = set()
#     for edge in G.in_edges(start_node):
#         walk_undirected(G, edge, edges, visited, {edge}, direction="up")
#     for edge in G.out_edges(start_node):
#         walk_undirected(G, edge, edges, visited, {edge})
    
#     all_to_nodes = set(edge.to_node for edge in edges)
#     all_from_nodes = set(edge.from_node for edge in edges)
#     start_nodes = all_from_nodes - all_to_nodes
#     return all_to_nodes|all_from_nodes, edges, start_nodes

# def find_stacks(G, start_nodes: Sequence[NNNodeBase], internal_edges: Set[NNEdge]):
#     res = None
#     for nodes in permutations(start_nodes):
#         visited = {}
#         stacks = TensorStacks()
#         for node in nodes:
#             mark_stacks(G, node, internal_edges, visited, stacks)
#         if res is None or len(stacks) < len(res):
#             res = stacks
#     return res

# @match_name('mark_stacks')
# @description('Mark concats and splits that will create stacked tensors')
# @run_after('concat_split', 'concat_slice', 'combine_concats', 'combine_splits', 'split_concat')
# @run_again_on_match('remove_copies')
# @groups('scaled', 'symmetric')
# @run_qtune_on_match
# class MarkStacks(Matcher):

#     def _match(self, G: GraphView, **kwargs):
#         nodes = set(G.nodes(node_classes=StackedEdgeMixin))
#         if all((node.stack and node.no_model_code) or (not node.stack and not node.no_model_code) for node in nodes):
#             return False
#         for node in nodes:
#             node.stack = None
#         has_modified_graph = True
#         while nodes:
#             node = nodes.pop()
#             if not node.no_model_code:
#                 continue
#             internal_nodes, internal_edges, start_nodes = connected_nodes(G, node)
#             if not start_nodes:
#                 start_nodes.add(node)
#             nodes -= internal_nodes
#             stacks = find_stacks(G, start_nodes, internal_edges)
#             stacks.number_stacks()
#             stacks.apply_stacks()

#         return has_modified_graph
