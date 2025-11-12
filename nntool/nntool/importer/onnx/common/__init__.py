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

import logging
import uuid

from onnx import helper

_logger = logging.getLogger('nntool.' + __name__)

class logger:
    @staticmethod
    def info(*args, **kwargs):
        _logger.info(*args, **kwargs)

    @staticmethod
    def warning(*args, **kwargs):
        _logger.warning(*args, **kwargs)

    @staticmethod
    def debug(*args, **kwargs):
        _logger.debug(*args, **kwargs)

def get_unique_suffix():
    """ Get unique suffix by using first 8 chars from uuid.uuid4
    to make unique identity name.
    :return: Unique suffix string.
    """
    return str(uuid.uuid4())[:8]

def convert_onnx(attr_proto):
    """
    Convert an ONNX AttributeProto into an appropriate Python object
    for the type.
    NB: Tensor attribute gets returned as the straight proto.
    """
    if attr_proto.HasField('f'):
        return attr_proto.f
    elif attr_proto.HasField('i'):
        return attr_proto.i
    elif attr_proto.HasField('s'):
        return str(attr_proto.s, 'utf-8')
    elif attr_proto.HasField('t'):
        return attr_proto.t  # this is a proto!
    elif attr_proto.HasField('g'):
        return attr_proto.g
    elif attr_proto.floats:
        return list(attr_proto.floats)
    elif attr_proto.ints:
        return list(attr_proto.ints)
    elif attr_proto.strings:
        str_list = list(attr_proto.strings)
        str_list = list(map(lambda x: str(x, 'utf-8'), str_list))
        return str_list
    elif attr_proto.HasField('sparse_tensor'):
        return attr_proto.sparse_tensor
    else:
        raise ValueError("Unsupported ONNX attribute: {}".format(attr_proto))

def onnx2np(dtype):
    return helper.tensor_dtype_to_np_dtype(dtype)

ONNX_ATTR_TRANSLATOR = {
    "axis": int,
    "axes": lambda x: [int(a) for a in x],
    "dtype": onnx2np,
    "keepdims": bool,
    "to": onnx2np,
}

def translate_onnx(key, val):
    return ONNX_ATTR_TRANSLATOR.get(key, lambda x: x)(val)

class TensorTypeInferenceMixin():
    @classmethod
    def get_numpy_dtype(cls, onnx_model, input_name):
        if not hasattr(onnx_model, 'value_info') or not onnx_model.value_info:
            raise ValueError(f"ONNX Import Error: Unable to deternine type of {input_name}")
        for value_info in onnx_model.value_info:
            if value_info.name == input_name:
                return helper.tensor_dtype_to_np_dtype[value_info.type.tensor_type.elem_type]
