# Copyright (C) 2020  GreenWaves Technologies, SAS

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


from nntool.importer.common.constant_mixin import ConstantMixin
from nntool.importer.onnx.common.sequence_container import SequenceContainer

from ..backend_handler import BackendHandler
from ..handler import onnx_op, constant_only, partial_support


@onnx_op("SequenceConstruct")
@constant_only(True)
@partial_support(True)
class SequenceConstruct(ConstantMixin, BackendHandler):
    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] for inp in node.input]
        if all(cls.is_constant(inp) for inp in inputs):
           all_nodes[node.output[0]] = SequenceContainer(*inputs)
        else:
            raise ValueError("SequenceConstruct is only supported when all inputs are constant")
        return None


    @classmethod
    def version_11(cls, node, **kwargs):
        return cls._common(node, **kwargs)
