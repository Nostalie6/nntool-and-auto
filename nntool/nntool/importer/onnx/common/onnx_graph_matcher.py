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

from nntool.utils.graph_matcher_base import GraphMatcherBase, OpWrapper


class ONNXOpWrapperBase(OpWrapper):
    def __init__(self, graph_matcher, graph) -> None:
        self._graph = graph
        self._graph_matcher = graph_matcher

    @property
    def onnx_graph(self):
        return self._graph


class ONNXOpWrapper(ONNXOpWrapperBase):
    def __init__(self, graph_matcher, graph, op) -> None:
        super().__init__(graph_matcher, graph)
        assert op
        self._op = op

    @property
    def op_type(self):
        return self._op.op_type.upper()

    @property
    def input(self):
        return [input for input in self._op.input if input]

    @property
    def inputs(self):
        return [self._graph_matcher.find_output(self._graph, tensor)
                for tensor in self._op.input if tensor]

    @property
    def onnx_op(self):
        return self._op

    def __repr__(self) -> str:
        return f'{self.op_type}({", ".join(repr(inp) for inp in self.inputs)})'


class ONNXInputOpWrapper(ONNXOpWrapperBase):
    def __init__(self, graph_matcher, graph, tensor, is_constant) -> None:
        super().__init__(graph_matcher, graph)
        self._tensor = tensor
        self._is_constant = is_constant

    @property
    def op_type(self):
        return "CONSTANT" if self._is_constant else "INPUT"

    @property
    def input(self):
        return []

    @property
    def inputs(self):
        return []

    @property
    def tflite_tensor(self):
        return self._tensor

    def __repr__(self) -> str:
        return self.op_type


class ONNXGraphMatcher(GraphMatcherBase):
    def __init__(self, pattern, allow_reorder=False):
        super().__init__(pattern, allow_reorder)
        self._output_cache = None

    def _get_operations(self, graph):
        return [ONNXOpWrapper(self, graph.graph, op) for op in graph.graph.node]

    def _build_output_cache(self, graph):
        self._output_cache = {}
        for node in graph.node:
            for output in node.output:
                self._output_cache[output] = ONNXOpWrapper(
                    self, graph, node)
        for tensor in graph.initializer:
            self._output_cache[tensor.name] = ONNXInputOpWrapper(
                self, graph, tensor, True)
        for inp in graph.input:
            if inp.name in self._output_cache:
                continue
            self._output_cache[inp.name] = ONNXInputOpWrapper(
                self, graph, inp, False)

    def find_output(self, graph, tensor_name):
        if self._output_cache is None:
            self._build_output_cache(graph)
        return self._output_cache.get(tensor_name)
