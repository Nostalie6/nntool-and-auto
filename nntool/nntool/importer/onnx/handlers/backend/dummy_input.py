# Copyright (C) 2023  GreenWaves Technologies, SAS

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

from nntool.importer.common.provisional_dim import ProvisionalDim

from ..backend_handler import BackendHandler
from ..handler import onnx_op, domain

def follow_attr(elem, *args, default=None):
    for arg in args:
        if not hasattr(elem, arg):
            return default
        elem = getattr(elem, arg)
    return elem

def extract_type_and_dim(type_proto):
    if not hasattr(type_proto, 'tensor_type'):
        return (None, None)
    tensor_type = follow_attr(type_proto, 'tensor_type')
    if not tensor_type:
        return (None, None)
    elem_type = follow_attr(tensor_type, 'elem_type')
    dim = follow_attr(tensor_type, 'shape', 'dim')
    if dim:
        dim = tuple(follow_attr(elem, 'dim_value') for elem in dim)
        if any(not elem for elem in dim):
            dim = None
    return (elem_type, dim)


@onnx_op("DummyInput")
@domain("__internal.gwt.ai")
class DummyInput(BackendHandler):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        shapes = kwargs.get('shapes', {})
        if node.output and node.output[0] in shapes:
            type_proto = shapes[node.output[0]]
            _, dim = extract_type_and_dim(type_proto)
        if not dim:
            inputs = [all_nodes[inp] for inp in node.input]
            if inputs:
                dim = inputs[0][2].shape
        if not dim:
            opts = kwargs.get('opts', {})
            subs = opts.get('substitute_inputs', {})
            if hasattr(subs, 'get'):
                dim = subs.get(valid_name, None)
        if not dim:
            raise ValueError(f"Unable to determine shape of substituted input {valid_name}."
                             "Please set shape in substitute_inputs map.")

        params = G.add_input(dim=dim)
        all_nodes[node.output[0]] = (params, 0, ProvisionalDim(dim), None)
        return params

    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)
