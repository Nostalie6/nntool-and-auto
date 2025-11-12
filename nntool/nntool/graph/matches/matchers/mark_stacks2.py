# # # Copyright (C) 2023  GreenWaves Technologies, SAS

# # # This program is free software: you can redistribute it and/or modify
# # # it under the terms of the GNU Affero General Public License as
# # # published by the Free Software Foundation, either version 3 of the
# # # License, or (at your option) any later version.

# # # This program is distributed in the hope that it will be useful,
# # # but WITHOUT ANY WARRANTY; without even the implied warranty of
# # # MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# # # GNU Affero General Public License for more details.

# # # You should have received a copy of the GNU Affero General Public License
# # # along with this program.  If not, see <https://www.gnu.org/licenses/>.

# import itertools
# import logging
# from itertools import count, permutations
# from operator import itemgetter
# from typing import Mapping, Set, Tuple

# from nntool.graph.types import ConcatNode, CopyNode, SplitNode
# from nntool.graph.types.base import NNNodeBase
# from nntool.graph.types.tensor_shape import ReshapeNode, StackedEdgeMixin
# from nntool.utils.graph import GraphView
# from nntool.utils.tensor_stacks import (TensorStack, TensorStacks,
#                                         TensorStackSegment)

# from ..matcher import (Matcher, description, groups, match_name, run_after,
#                        run_again_on_match, run_qtune_on_match)

# LOG = logging.getLogger(__name__)

# def colapse(l):
#     if hasattr(l, '__iter__') and not isinstance(l, tuple):
#         for elem in l:
#             yield from colapse(elem)
#     else:
#         yield l

# class InnerGraph():
#     def __init__(self) -> None:
#         self._tensors = {}
#         self._invtensors = {}
#         self._web = {}
#         self._invweb = {}

#     @property
#     def tensors(self):
#         return self._tensors

#     @property
#     def web(self):
#         return self._web

#     @property
#     def nodes(self):
#         return (set(prod[0] for producers in self._tensors.values() for prod in producers) |
#                 set(consumer[0] for consumers in self._web.values() for consumer in consumers))

#     @property
#     def start_nodes(self):
#         nodes_with_external_inputs = set(cons[0] for tensor in self._tensors
#                                          if not self._tensors[tensor]
#                                          for cons in self._web[tensor])
#         produced_tensors = set(
#             tensor for tensor, producers in self._tensors.items() if producers)
#         nodes_consuming_produced_tensors = set(
#             cons[0] for tensor in produced_tensors for cons in self._web[tensor])
#         return nodes_with_external_inputs - nodes_consuming_produced_tensors

#     @property
#     def max_node_idx(self):
#         return max(node.step_idx for node in self.nodes)

#     def tensor_seen(self, node, out_idx):
#         return any(t[0] == node and t[1] == out_idx for t in colapse(self._tensors.values()))

#     def get_tensor(self):
#         tensor = next(x for x in count(0) if x not in self._tensors)
#         self._tensors[tensor] = []
#         self._web[tensor] = set()
#         return tensor

#     def add_producer(self, tensor, producing_node, producing_idx, indirect=False):
#         producer = (producing_node, producing_idx, indirect)
#         self._tensors.setdefault(tensor, []).append(producer)
#         self._invtensors[producer] = tensor

#     def add_consumer(self, tensor, consuming_node, consuming_idx, indirect=False):
#         consumer = (consuming_node, consuming_idx)
#         assert not self._tensors.get(
#             tensor) or all(prod[2] == indirect for prod in self._tensors[tensor])
#         if consumer in self._invweb:
#             existing_tensor = self._invweb[consumer]
#             if existing_tensor in self._web:
#                 self._web[tensor] |= self._web[existing_tensor]
#                 for other in self._web[existing_tensor]:
#                     self._invweb[other] = tensor
#                 del self._web[existing_tensor]
#             if existing_tensor in self._tensors:
#                 for prod in self._tensors[existing_tensor]:
#                     if prod not in self._tensors[tensor]:
#                         self._tensors[tensor].append(prod)
#                         self._invtensors[prod] = tensor
#                 del self._tensors[existing_tensor]
#             return tensor
#         self._invweb[consumer] = tensor
#         self._web[tensor].add(consumer)
#         return tensor

#     def in_tensors(self, consuming_node):
#         # filter on consuming node - sort by intex, return tensors
#         in_tensors = tuple((tensor, cons[1]) for cons, tensor in self._invweb.items()
#                            if cons and cons[0] == consuming_node)
#         if in_tensors:
#             return tuple(zip(*sorted(in_tensors, key=itemgetter(1))))[0]
#         return tuple()

#     def out_tensors(self, producing_node):
#         out_tensors = tuple((tensor, prod[1]) for tensor, producers in self._tensors.items()
#                             for prod in producers
#                             if prod and prod[0] == producing_node)
#         if out_tensors:
#             return list(zip(*sorted(out_tensors, key=itemgetter(1))))[0]
#         return tuple()

#     def delete_unconsumed(self):
#         for tensor in list(self._tensors.keys()):
#             if tensor in self._web:
#                 if not self._web[tensor]:
#                     del self._web[tensor]
#                     del self._tensors[tensor]
#             else:
#                 del self._tensors[tensor]


# def mark_stacks(
#         graph: InnerGraph, node: NNNodeBase, visited: Mapping[NNNodeBase, Set[int]], tensors_segs: Mapping[int, Tuple[TensorStack, TensorStackSegment]],
#         stacks: TensorStacks, cur_stack: TensorStack = None, cur_seg: TensorStackSegment = None, cur_tensor: int = None):

#     in_tensors = graph.in_tensors(node)
#     if set(tensor for tensor in in_tensors if tensor in graph.tensors and graph.tensors[tensor]) != visited.get(node, set()):
#         return
#     if isinstance(node, ConcatNode):
#         if cur_stack is None:
#             merged_to_stack = True
#             cur_stack = stacks.from_concat(node)
#         else:
#             in_segs = tuple(tensors_segs.get(tensor) for tensor in in_tensors)
#             merged_to_stack = stacks.concat_on_output(
#                 node,
#                 cur_stack,
#                 cur_seg,
#                 in_segs,
#                 in_tensors,
#                 cur_tensor)
#             if not merged_to_stack:
#                 cur_stack = stacks.from_concat(node)
#     elif isinstance(node, SplitNode):
#         if cur_stack is None:
#             merged_to_stack = True
#             cur_stack = stacks.from_split(node)
#         else:
#             merged_to_stack = stacks.split_on_output(
#                 node, cur_stack, cur_seg, cur_tensor)
#             if not merged_to_stack:
#                 cur_stack = stacks.from_split(node)

#     for tensor in graph.out_tensors(node):
#         producers = graph.tensors[tensor]
#         if not producers:
#             continue
#         segs = []
#         for prod in producers:
#             cur_stack, seg = stacks.output_seg(prod[0], prod[1])
#             segs.append((cur_stack, seg, prod[2]))
#         tensors_segs[tensor] = segs
#         for cons, in_idx in graph.web[tensor]:
#             visited.setdefault(cons, set()).add(tensor)
#             mark_stacks(graph, cons, visited, tensors_segs,
#                         stacks, cur_stack=cur_stack, cur_seg=seg, cur_tensor=tensor)


# def walk_undirected(G, graph, visited, edge, direction="down", current_tensor=None):
#     if edge in visited:
#         return
#     visited.add(edge)
#     node = edge.from_node if direction == "up" else edge.to_node
#     if isinstance(node, StackedEdgeMixin):
#         if not node.no_model_code:
#             return
#         if direction == "up":
#             graph.add_producer(current_tensor, node, edge.from_idx)
#         else:
#             current_tensor = graph.add_consumer(
#                 current_tensor, node, edge.to_idx)
#         create_tensors = True
#     elif isinstance(node, (ReshapeNode, CopyNode)):
#         create_tensors = False
#         new_tensor = current_tensor
#     else:
#         return
#     for edge in G.in_edges(node):
#         if create_tensors:
#             new_tensor = graph.get_tensor()
#             graph.add_consumer(new_tensor, node, edge.to_idx)
#         walk_undirected(G, graph, visited, edge,
#                         direction="up", current_tensor=new_tensor)
#     for idx, bundle in enumerate(G.indexed_out_edges(node)):
#         if create_tensors:
#             new_tensor = graph.get_tensor()
#             graph.add_producer(new_tensor, node, idx)
#         for edge in bundle:
#             walk_undirected(G, graph, visited, edge, current_tensor=new_tensor)

# # def connected_nodes2(G, start_node):
# #     nodes_web={}
# #     to_visit = []
# #     visited = set()
# #     add_edges(G, start_node, to_visit, visited)

# #     while to_visit:
# #         edge, direction, origin = to_visit.pop(0)
# #         if edge in visited:
# #             continue
# #         visited.add(edge)
# #         if direction == "up":
# #             node = edge.from_node
# #             idx = edge.from_idx
# #         else:
# #             node = edge.to_node
# #             idx = edge.to_idx
# #         if isinstance(node, (ReshapeNode, CopyNode)):
# #             add_edges(G, node, to_visit, visited, source=origin)
# #         elif isinstance(node, StackedEdgeMixin):
# #             if direction == "up":
# #                 sink = (node, idx, "out")
# #             else:
# #                 sink = (node, idx, "in")

# #             if origin[2] == "in":
# #                 nodes_web.setdefault(sink, []).append(origin)
# #             elif origin[2] == "out":
# #                 nodes_web.setdefault(origin, []).append(sink)
# #             add_edges(G, node, to_visit, visited)
# #         elif direction == "up":
# #             add_edges(G, node, to_visit, visited, source=origin, add_up=False, idx=idx)

# #     all_nodes = set(origin[0] for origins in nodes_web.values()
# #                     for origin in origins) | set(origin[0] for origin in nodes_web)
# #     connected = set(sink[0] for source, sinks in nodes_web.items()
# #                    for sink in sinks if source[2] == "out" and sink[2] == "in")
# #     start_nodes = all_nodes - in_nodes

# #     max_idx = max(node.step_idx for node in out_nodes|in_nodes)

# #     to_visit = []
# #     indirect = {}
# #     for node in start_nodes:
# #         add_edges(G, node, to_visit, set(), add_up=False)
# #     while to_visit:
# #         edge, direction, origin = to_visit.pop(0)
# #         if origin in nodes_web:
# #             continue
# #         node, idx = edge.to_pair
# #         if node.step_idx > max_idx:
# #             continue
# #         if isinstance(node, StackedEdgeMixin):
# #             sink = (node, idx, "in")
# #             indirect[sink] = True
# #             indirect[origin] = True
# #             nodes_web.setdefault(origin, []).append(sink)
# #             add_edges(G, node, to_visit, set(), add_up=False)
# #         else:
# #             add_edges(G, node, to_visit, set(), add_up=False, source=origin)
# #     x=0




# # def add_edges(G, node, edges_to_visit, visited, source=None, add_down=True, add_up=True, idx=None):
# #     if add_up:
# #         for in_edge in G.in_edges(node):
# #             if in_edge not in visited and (idx is None or in_edge.to_idx == idx):
# #                 in_source = (node, in_edge.to_idx, 'in') if source is None else source
# #                 edges_to_visit.append((in_edge, 'up', in_source))
# #     if add_down:
# #         for out_edge in G.out_edges(node):
# #             if out_edge not in visited and (idx is None or out_edge.from_idx == idx):
# #                 out_source = (node, out_edge.from_idx, 'out') if source is None else source
# #                 edges_to_visit.append((out_edge, 'down', out_source))







# def connected_nodes(G, start_node):
#     # First construct a graph of the directly connected StackedEdgeMixin nodes
#     visited = set()
#     graph = InnerGraph()

#     for edge in G.in_edges(start_node):
#         tensor = graph.get_tensor()
#         graph.add_consumer(tensor, start_node, edge.to_idx)
#         walk_undirected(G, graph, visited, edge,
#                         direction="up", current_tensor=tensor)
#     for idx, bundle in enumerate(G.indexed_out_edges(start_node)):
#         if all(edge in visited for edge in bundle):
#             continue
#         tensor = graph.get_tensor()
#         graph.add_producer(tensor, start_node, idx)
#         for edge in bundle:
#             walk_undirected(G, graph, visited, edge, current_tensor=tensor)

#     graph.delete_unconsumed()
#     # Now discover the indirect connections in the subgraph
#     nodes = [(node, None) for node in graph.start_nodes]
#     max_idx = graph.max_node_idx  # no point stepping past the last node
#     while nodes:
#         node, tensor = nodes.pop(0)
#         if tensor is None:
#             for idx, bundle in enumerate(G.indexed_out_edges(node)):
#                 if graph.tensor_seen(node, idx):
#                     continue
#                 # by definition the to nodes here cannot be StackedEdgeMixin
#                 tensor = graph.get_tensor()
#                 graph.add_producer(tensor, node, idx, indirect=True)
#                 for edge in bundle:
#                     nodes.append((edge.to_node, tensor))
#         else:
#             # explore out edges of non StackedEdgeMixin nodes
#             for idx, bundle in enumerate(G.indexed_out_edges(node)):
#                 for edge in bundle:
#                     if edge.to_node.step_idx > max_idx:  # gone past end of subgraph
#                         continue
#                     if edge.to_node in graph.nodes:  # indirect connection
#                         graph.add_consumer(
#                             tensor, edge.to_node, edge.to_idx, indirect=True)
#                     else:
#                         nodes.append((edge.to_node, tensor))
#     # now get rid of unconsumed indirect tensors
#     graph.delete_unconsumed()
#     return graph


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
#             # connected_nodes2(G, node)
#             graph = connected_nodes(G, node)
#             res = None
#             for start_node_perm in permutations(graph.start_nodes):
#                 stacks = TensorStacks()
#                 visited = {}
#                 tensor_segs = {}
#                 for start_node in start_node_perm:
#                     mark_stacks(graph, start_node, visited,
#                                 tensor_segs, stacks)
#                 if res is None or len(stacks) < len(res):
#                     res = stacks
#             nodes -= graph.nodes
#             res.number_stacks()
#             res.apply_stacks()

#         return has_modified_graph
