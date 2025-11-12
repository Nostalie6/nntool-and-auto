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


class TFLiteOpWrapperBase(OpWrapper):
    def __init__(self, graph_matcher, graph) -> None:
        self._graph = graph
        self._graph_matcher = graph_matcher

    @property
    def tflite_graph(self):
        return self._graph


class TFLiteOpWrapper(TFLiteOpWrapperBase):
    def __init__(self, graph_matcher, graph, op) -> None:
        super().__init__(graph_matcher, graph)
        assert op
        self._op = op

    @property
    def op_type(self):
        return self._op.op_type.upper()

    @property
    def input(self):
        return [input.name for input in self._op.input if input is not None]

    @property
    def inputs(self):
        return [self._graph_matcher.find_output(self._graph, tensor.name)
                for tensor in self._op.input if tensor is not None]

    @property
    def tflite_op(self):
        return self._op

    def __repr__(self) -> str:
        return f'{self.op_type}({", ".join(repr(inp) for inp in self.inputs)})'


class TFLiteInputOpWrapper(TFLiteOpWrapperBase):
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


class TFLiteGraphMatcher(GraphMatcherBase):
    def __init__(self, pattern, allow_reorder=False):
        super().__init__(pattern, allow_reorder)
        self._output_cache = None

    def _get_operations(self, graph):
        return [TFLiteOpWrapper(self, graph, op) for op in graph.nodes]

    def _build_output_cache(self, graph):
        self._output_cache = {}
        for node in graph.nodes:
            for output in node.output:
                self._output_cache[output.name] = TFLiteOpWrapper(
                    self, graph, node)
        for inp in graph.input:
            self._output_cache[inp.name] = TFLiteInputOpWrapper(
                self, graph, inp, False)
        for tensor in graph.tensors:
            if tensor.name in self._output_cache:
                continue
            self._output_cache[tensor.name] = TFLiteInputOpWrapper(
                self, graph, tensor, True)

    def find_output(self, graph, tensor_name):
        if self._output_cache is None:
            self._build_output_cache(graph)
        return self._output_cache.get(tensor_name)
