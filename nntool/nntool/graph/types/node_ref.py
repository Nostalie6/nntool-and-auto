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

import importlib
from nntool.utils.graph import NodeRef


class NNNodeRef(NodeRef):

    def __getattr__(self, name):
        return getattr(self._node, name)

    def __setattr__(self, name, val):
        if name in ['_node', '_G', '_idx']:
            return super().__setattr__(name, val)
        return setattr(self._node, name, val)

    def __hasattr__(self, name):
        return self._node.__hasattr__(name)

    def __str__(self) -> str:
        return self._node.__str__()

    def __repr__(self) -> str:
        return self._node.__repr__()

    def __op_impl(self, other, name, cls_name, module_name="nntool.graph.types.tensor_arithmetic"):
        module = importlib.import_module(module_name)
        return NNNodeRef(self.G, getattr(module, cls_name)(self._G.unique_name(f"{self.G.name}_{name}"))(self, other), 0)

    def __rop_impl(self, other, name, cls_name, module_name="nntool.graph.types.tensor_arithmetic"):
        module = importlib.import_module(module_name)
        return NNNodeRef(self.G, getattr(module, cls_name)(self._G.unique_name(f"{self.G.name}_{name}"))(other, self), 0)

    def __sub__(self, other):
        return self.__op_impl(other, "sub", "MatrixSubNode")

    def __rsub__(self, other):
        return self.__rop_impl(other, "sub", "MatrixSubNode")

    def __mul__(self, other):
        return self.__op_impl(other, "mul", "MatrixMulNode")

    def __rmul__(self, other):
        return self.__rop_impl(other, "mul", "MatrixMulNode")

    def __truediv__(self, other):
        return self.__op_impl(other, "div", "MatrixDivNode")

    def __rtruediv__(self, other):
        return self.__rop_impl(other, "div", "MatrixDivNode")

    def __add__(self, other):
        return self.__op_impl(other, "add", "MatrixAddNode")

    def __radd__(self, other):
        return self.__rop_impl(other, "add", "MatrixAddNode")

    def __pow__(self, other):
        return self.__op_impl(other, "pow", "PowOpNode")

    def __rpow__(self, other):
        return self.__rop_impl(other, "pow", "PowOpNode")

    def __matmul__(self, other):
        return self.__op_impl(other, "pow", "MatMulOpNode")

    def __rmatmul__(self, other):
        return self.__rop_impl(other, "pow", "MatMulOpNode")
