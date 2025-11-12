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
#


from itertools import groupby
from nntool.graph.types.base import NNEdge, NNNodeBase
from nntool.utils.graph_matcher_base import GraphMatcherBase, MatchResult, OpWrapper


class NNGraphOpWrapperBase(OpWrapper):
    def __init__(self, graph_matcher, graph) -> None:
        self._graph = graph
        self._graph_matcher = graph_matcher

    @property
    def nntool_graph(self):
        return self._graph


class NNGraphOpWrapper(NNGraphOpWrapperBase):
    def __init__(self, graph_matcher, graph, op) -> None:
        super().__init__(graph_matcher, graph)
        assert op
        self._op = op

    @property
    def op_type(self):
        return self._op.op_name.upper()

    @property
    def input(self):
        return self._graph.indexed_in_edges(self._op)

    @property
    def inputs(self):
        return [self._graph_matcher.find_output(self._graph, edge.from_node.name)
                for edge in self.input]

    @property
    def nngraph_op(self):
        return self._op

    @property
    def name(self):
        return self._op.name

    def only_output(self, graph, tensor):
        # check that tensor (which is an NNEdge) is the only output
        if not tensor: # match is on bottom start element
            return True
        return len(graph.indexed_out_edges(tensor.from_node)[tensor.from_idx]) == 1

    def is_same(self, match_op_type, match_op_type_set):
        if match_op_type is None or isinstance(match_op_type, str):
            return super().is_same(match_op_type, match_op_type_set)
        if (isinstance(match_op_type, type) and issubclass(match_op_type, NNNodeBase)) or (isinstance(match_op_type, tuple)):
            return isinstance(self._op, match_op_type)
        raise ValueError('bad match pattern')

    def __repr__(self) -> str:
        return f'{self.op_type}({self._op.name})'

class NNGraphMatchResult(MatchResult):
    def get_nngraph_op(self, name):
        op = self.get_op(name)
        if op:
            return op.nngraph_op
        return None

    @property
    def nngraph_nodes(self):
        return [node.nngraph_op for node in self.nodes]

    def to_graph(self, inputs=None, outputs=None):
        from nntool.graph.nngraph import NNGraph
        if inputs is None:
            inputs = []
        if outputs is None:
            outputs = {}
        graph = NNGraph(name="result")
        for pattern, (op, edges) in self._pattern_to_op_tensor.items():
            if pattern.name:
                if pattern.name in inputs:
                    assert edges and len(edges) == 1
                    edges=edges.pop()
                    input_node=graph.add_input(
                        name=pattern.name,
                        dim=edges.from_node.out_dims[edges.from_idx])
                    graph.add_edge(
                        edges.clone(from_node=input_node, from_idx=0))
                    continue
                elif pattern.name in outputs:
                    output_node=graph.add_output(name=pattern.name)
                    graph.add_edge(
                        NNEdge(
                            from_node=op.nngraph_op,
                            from_idx=outputs[pattern.name],
                            to_node=output_node))
            if edges:
                graph.add_edges(edges)
        return graph

class NNGraphMatcher(GraphMatcherBase):
    MATCH_RESULT_CLASS=NNGraphMatchResult

    def __init__(self, pattern, allow_reorder=False, pass_nodes=None, cache_outputs=True):
        # Note: set cache outputs to false if you are modifying the graph in the loop reading match graph
        super().__init__(pattern, allow_reorder, pass_nodes=pass_nodes)
        self._output_cache = None
        self._cache_outputs = cache_outputs

    def _get_operations(self, graph):
        if self._output_cache is None:
            self._build_output_cache(graph)
        return list(self._output_cache.values())

    def _build_output_cache(self, graph):
        self._output_cache = {}
        for node in graph.nodes():
            self._output_cache[node.name] = NNGraphOpWrapper(
                self, graph, node)

    def find_output(self, graph, tensor_name):
        if self._output_cache is None:
            self._build_output_cache(graph)
        return self._output_cache.get(tensor_name)

    def _done_yield(self):
        if not self._cache_outputs:
            self._output_cache = None # don't trust the output cache after a yield that could have modified the graph

    def match_graph(self, graph, trace=None, start_at_name=None, group_by_name=None):
        if group_by_name:
            return groupby(super().match_graph(graph, start_at_name=start_at_name, trace=trace), key=lambda x: x.get_nngraph_op(group_by_name))
        return super().match_graph(graph, start_at_name=start_at_name, trace=trace)
