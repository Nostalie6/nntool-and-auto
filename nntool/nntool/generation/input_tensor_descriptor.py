# Copyright (C) 2024  GreenWaves Technologies, SAS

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

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping, Sequence, Tuple, Union, TYPE_CHECKING

import numpy as np

from nntool.utils.exception import NNToolInternalError

if TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph
    from nntool.quantization.qtype import QType

class InputTensorDescriptor(ABC):
    """ Abstract base class for input descriptors
    """
    @staticmethod
    def get_num_iterations_from_inputs(G: "NNGraph", inputs: Sequence[Union[np.ndarray, "InputTensorDescriptor"]]):
        """ Internal use only
        """
        num_iterations = None
        for i, node in enumerate(G.input_nodes()):
            inp = inputs[i]
            if inp is None:
                continue
            size = node.out_dims[0].size()
            if isinstance(inp, InputTensorDescriptor):
                this_iterations = inp.get_num_iterations(node.out_dims[0].shape)
            else:
                this_iterations = inp.size // node.out_dims[0].size()
                if inp.size % node.out_dims[0].size() != 0:
                    raise ValueError(f"input tensor supplied for node {node.name} "
                                     "has a strange size. Expecting a multiple of {size}")
            if num_iterations is None or num_iterations == 1:
                num_iterations = this_iterations
            elif this_iterations != 1 and num_iterations != this_iterations:
                raise ValueError(f"input tensor supplied for node {node.name} has a strange "
                                 f"size. Expecting {size} or {num_iterations} * {size}")
        return num_iterations

    @staticmethod
    def get_all_inputs(G: "NNGraph", input_tensors: Sequence[Union[np.ndarray, "InputTensorDescriptor"]], iteration: int):
        """ Internal use only
        """
        processed_inputs = []
        for i, node in enumerate(G.input_nodes()):
            inp = input_tensors[i]
            shape = node.out_dims[0].shape
            size = np.prod(shape)
            if inp is None:
                processed_inputs.append(None)
                continue
            if isinstance(inp, InputTensorDescriptor):
                processed_inputs.append(inp.get_input(iteration, shape))
            else:
                num_iter = size // node.out_dims[0].size()
                if num_iter == 1:
                    offset = 0
                else:
                    offset = node.out_dims[0].size() * iteration
                processed_inputs.append(inp[offset:offset+size])
        return processed_inputs

    @staticmethod
    def set_all_outputs(
        G: "NNGraph",
        inputs: Sequence[Union[np.ndarray, "InputTensorDescriptor"]],
        results: Union[Mapping[str, Sequence[np.ndarray]], Sequence[Sequence[np.ndarray]]]):
        """ Internal use only
        """

        for i, node in enumerate(G.input_nodes()):
            inp = inputs[i]
            if inp is None or not isinstance(inp, InputTensorDescriptor):
                continue
            inp.save_output(G, results)

    @abstractmethod
    def quantize(self, qtype: "QType") -> "InputTensorDescriptor":
        pass

    @abstractmethod
    def dequantize(self, qtype: "QType") -> "InputTensorDescriptor":
        pass

    @abstractmethod
    def get_input(self, iteration: int, shape: Tuple[int], as_qtype: "QType"=None) -> np.ndarray:
        pass

    @abstractmethod
    def get_file_contents(self, shape: Tuple[int], as_qtype: "QType"=None) -> np.ndarray:
        pass

    def save_output(self, graph: "NNGraph", outputs: Union[Mapping[str, Sequence[np.ndarray]],
                                                           Sequence[Sequence[np.ndarray]]]):
        pass

#pylint: disable=unused-argument
    def get_num_iterations(self, shape: Tuple[int]):
        return 1

@dataclass
class StridedInputDescriptor(InputTensorDescriptor):
    """ A strided tensor input 

    This descriptor allows a tensor input to be strided by stride amount between
    each iteration of the graph.

    Args:
        tensor (np.ndarray): The input tensor to be used.
        stride (int): A single integer. The input tensor will be flattened and
            strided by this amount at each iteration of the graph
    """
    tensor: np.ndarray
    stride: int

    def __post_init__(self):
        if not isinstance(self.tensor, np.ndarray):
            raise ValueError("expecting tensor to be a numpy ndarray")
        if not isinstance(self.stride, int):
            raise ValueError("expecting stride to be an integer")

    def quantize(self, qtype: "QType"):
        return StridedInputDescriptor(tensor=qtype.quantize(self.tensor), stride=self.stride)

    def dequantize(self, qtype: "QType"):
        return StridedInputDescriptor(tensor=qtype.dequantize(self.tensor), stride=self.stride)

    def get_input(self, iteration: int, shape: Tuple[int], as_qtype: "QType"=None) -> np.ndarray:
        tensor = self.tensor.flatten()
        size = np.prod(shape)
        offset = iteration*self.stride
        tensor = tensor[offset:offset+size].reshape(shape)
        if as_qtype is None or tensor.dtype == as_qtype.dtype:
            return tensor
        return as_qtype.quantize(tensor)

    def get_file_contents(self, shape: Tuple[int], as_qtype: "QType"=None) -> np.ndarray:
        tensor = self.tensor.flatten()
        if as_qtype is None or tensor.dtype == as_qtype.dtype:
            return tensor
        return as_qtype.quantize(tensor)

    def get_num_iterations(self, shape: Tuple[int]):
        input_size = int(np.prod(shape))
        return 1 + (self.tensor.size - input_size) // self.stride

@dataclass
class RNNCopyStateDescriptor(InputTensorDescriptor):
    """ An RNN state input 

    This descriptor allows an RNN or other recurrent state to be propagated between invocations.

    Args:
        output_state_node_name (str): Name of the node to copy state input from
        initial_state (np.ndarray, optional): An initial state tensor. If None state will be zeroed.
        always_reset (bool, optional): Initialise the state before every graph iteration.
        copy_start (int, optional): Position in output to start from. Default 0.
        copy_end (int, optional):
            Position in output to end. Default None. None indicates to copy as much as possible.
            i.e. min(input_length, output_length - copy_start)
    """
    output_state_node_name: str = None
    initial_state: np.ndarray = None
    always_reset: bool = False
    copy_start: int = 0
    copy_end: int = None

    _last_output: np.ndarray = field(init=False, default=None)

    def quantize(self, qtype: "QType"):
        if self.initial_state is not None:
            return RNNCopyStateDescriptor(
                self.output_state_node_name, initial_state=qtype.quantize(self.initial_state),
                always_reset=self.always_reset)
        return self

    def dequantize(self, qtype: "QType"):
        if self.initial_state is not None:
            return RNNCopyStateDescriptor(
                self.output_state_node_name, initial_state=qtype.dequantize(self.initial_state),
                always_reset=self.always_reset)
        return self

    def get_input(self, iteration: int, shape: Tuple[int], as_qtype: "QType"=None) -> "InputTensorDescriptor":
        if iteration == 0 or self.always_reset:
            if self.initial_state is None:
                if as_qtype is None:
                    return np.zeros(shape, dtype=np.float32)
                return as_qtype.quantize(np.zeros(shape, dtype=np.float32))
            if as_qtype is None or as_qtype.dtype == self.initial_state.dtype:
                return self.initial_state
            return as_qtype.quantize(self.initial_state)

        if self._last_output is None:
            raise NNToolInternalError("last output not found")
        if as_qtype is None or as_qtype.dtype == self._last_output.dtype:
            output = self._last_output
        else:
            output = as_qtype.quantize(self._last_output)
        in_size = np.prod(shape)
        out_size = np.prod(output.shape)
        # check copy size
        if (in_size == out_size and
            self.copy_start == 0 and
            (self.copy_end is None or self.copy_end == out_size)):
            return output.reshape(shape)
        # min size is min(input_size, content_size)
        copy_end = out_size if self.copy_end is None else self.copy_end
        copy_len = min(in_size, copy_end - self.copy_start)
        output = output.flatten()[self.copy_start:self.copy_start + copy_len]
        return output.reshape(shape)


    def get_file_contents(self, shape: Tuple[int], as_qtype: "QType"=None) -> np.ndarray:
        return self.get_input(0, shape, as_qtype)

    def save_output(self,
                    graph: "NNGraph",
                    outputs: Union[Mapping[str, Sequence[np.ndarray]], Sequence[Sequence[np.ndarray]]]):
        if not self.always_reset:
            if isinstance(outputs, Mapping):
                self._last_output = outputs[self.output_state_node_name][0]
            else:
                self._last_output = outputs[graph[self.output_state_node_name].step_idx][0]
