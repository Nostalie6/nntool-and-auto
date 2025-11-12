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

from operator import attrgetter
from typing import Mapping, Optional, Sequence, Tuple, Union, TYPE_CHECKING

import numpy as np
import onnxruntime as ort

import onnx

from nntool.graph.types.input_output import InputNode

if TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph
    from nntool.graph.types import NNNodeBase

def extend_list(l, sz, with_list=False):
    while len(l) <= sz:
        if with_list:
            l.append([])
        else:
            l.append(None)

def remove_ones(shape: tuple[int]):
    return tuple(dim for dim in shape if dim > 1)

def match_shape(tensor: np.ndarray, shape: Tuple[int]):
    cur_shape = tuple(tensor.shape)
    trim_cur_shape = remove_ones(cur_shape)
    trim_shape = remove_ones(shape)
    if trim_shape == trim_cur_shape:
        return np.reshape(tensor, shape)
    if len(trim_cur_shape) != len(set(trim_cur_shape)):
        raise NotImplementedError("ONNX shape differs from NNTOOL shape with an ambiguous transpose")
    transpose = tuple(trim_cur_shape.index(dim) for dim in trim_shape)
    return np.reshape(np.transpose(np.reshape(tensor, trim_cur_shape), transpose), shape)

def check_shape(inp_node: InputNode, tensor: np.ndarray):
    onnx_shape = inp_node.meta.get('onnx_shape')
    if onnx_shape is None:
        return tensor
    return match_shape(tensor, onnx_shape)

def get_inputs(G: "NNGraph", tensors: Union[Sequence[np.ndarray], np.ndarray, Mapping[str, np.ndarray]], ort_inputs: Sequence):
    if isinstance(tensors, np.ndarray):
        tensors = [tensors]
    if isinstance(tensors, Sequence):
        tensors = {node.name: tensors[i] for i, node in enumerate(G.input_nodes())}
    return {G[node_name].meta['onnx_name']: check_shape(G[node_name], tensor) 
            for node_name, tensor in tensors.items()
            if G[node_name].meta.get('onnx_name')}

def get_outputs(G: "NNGraph", tensors: Sequence[np.ndarray],
                onnx_output_names: Sequence[str], as_dict=False, output_each_layer=False,
                transpose_map: Mapping[str, Sequence[Optional[Tuple[int]]]] = None):

    if transpose_map is None:
        transpose_map = {}
    outputs: Union[list, dict] = {} if as_dict else []

    if output_each_layer:
        iterate = sorted(G.nodes(), key=attrgetter('step_idx'))
    else:
        iterate = (node for node in G.output_nodes() if not node.not_used)

    node_dict = {}
    for node_idx, node in enumerate(iterate):
        onnx_outputs = node.meta.get('onnx_outputs')
        if onnx_outputs is None:
            continue
        for idx, name in enumerate(onnx_outputs):
            if name:
                node_dict[name] = (node, node_idx, idx)

    for onnx_output_name, tensor in zip(onnx_output_names, tensors):
        if onnx_output_name not in node_dict:
            continue
        node, node_idx, idx = node_dict[onnx_output_name]
        if tensor.shape != node.out_dims[idx].shape:
            tensor = match_shape(tensor, node.out_dims[idx].shape)
        if as_dict:
            if output_each_layer:
#pylint: disable=no-member
                outs = outputs.setdefault(node.name, [])
                extend_list(outs, idx)
                outs[idx] = tensor
            else:
                outputs[node.name] = tensor
        else:
            extend_list(outputs, node_idx, with_list=output_each_layer)
            if output_each_layer:
                outs = outputs[node_idx]
                extend_list(outs, idx)
                outs[idx] = tensor
            else:
                outputs[node_idx] = tensor
    return outputs

def onnx_run(
        G: "NNGraph",
        onnx_model_path: str,
        input_tensors: Union[Sequence[np.ndarray], np.ndarray, Mapping[str, np.ndarray]],
        output_each_layer=False,
        as_dict=False) -> Union[Sequence[np.ndarray], Mapping[str, np.ndarray]]:
    """ Run an ONNX graph using the ONNX runtime matching input and output tensors to nntool graph order.

    Args:
        G (NNGraph):
            NNTOOL imported graph.
        onnx_model_path (str):
            path to ONNX file.
        input_tensors (Union[Sequence[np.ndarray], np.ndarray, Mapping[str, np.ndarray]]):
            input tensors as a single numpy array if only one input or as a sequence in NNGraph.input_nodes() order
            or dict of nntool node name to numpy array.
        output_each_layer (bool, optional):
            Output all the layers of the graph. Defaults to False.
            If output all layers is False then the result is a list or dict, depending on the
            as_dict parameter, of tensors. If a list then the order is the same as the
            :py:meth:`nntool.api.NNGraph.output_nodes` method.
            If output all layers is True then the result is a list or dict of lists of tensors
            as the result of :py:meth:`nntool.api.NNGraph.execute` method.
        as_dict (bool, optional):
            Outputs as dict otherwise a sequence in NNGraph.output_nodes() order. Defaults to False.

    Returns:
        Union[Sequence[np.ndarray], Mapping[str, np.ndarray]]:
            Output tensors as a list or dict depending on the as_dict parameter.
    """
    ort_session = ort.InferenceSession(onnx_model_path)
    org_outputs = [x.name for x in ort_session.get_outputs()]
    if output_each_layer:
        model = onnx.load(onnx_model_path)
        for inp in model.graph.input:
            if inp.name not in org_outputs:
                model.graph.output.append(onnx.ValueInfoProto(name=inp.name))
        for node in model.graph.node:
            for output in node.output:
                if output not in org_outputs:
                    model.graph.output.append(onnx.ValueInfoProto(name=output))

        ort_session = ort.InferenceSession(model.SerializeToString())
        org_outputs = [x.name for x in ort_session.get_outputs()]

    ort_inputs = get_inputs(G, input_tensors, ort_session.get_inputs())

    ort_outs = ort_session.run(org_outputs, ort_inputs)
    return get_outputs(G, ort_outs, org_outputs, as_dict=as_dict, output_each_layer=output_each_layer)
