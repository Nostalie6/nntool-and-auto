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

# pylint: disable=line-too-long

from typing import Sequence
import logging

from nntool.generation.code_block import CodeBlock

LOG = logging.getLogger(__name__)


class TensorStack():
    def __init__(self, out_name: str, in_names: Sequence[str]):
        self._out_name = out_name
        self._in_names = in_names

    def set_unused(self, name, size):
        self._in_names[self._in_names.index(name)] = (name, "unused", size)

    def set_used(self, name, size, offset):
        self._in_names[self._in_names.index(name)] = (name, "used", size, offset)

    def delete_name(self, name):
        del self._in_names[self._in_names.index(name)]

    @staticmethod
    def render_alias(name):
        if isinstance(name, tuple):
            if name[1] == 'unused':
                return f'AT_UnusedStackMember("{name[0]}", {name[2]})'
            elif name[1] == 'used':
                return f'AT_StackMember("{name[0]}", {name[2]}, {name[3]})'
            else:
                raise ValueError('unknow element type')
        else:
            return f'"{name}"'

    def write(self, code_block: CodeBlock=None):
        code_block.write("AddStackedTensors(")
        code_block.indent()
        code_block.write(f'"{self._out_name}",')
        rendered_in_names = []
        for in_name in self._in_names:
            rendered = self.render_alias(in_name)
            if rendered:
                rendered_in_names.append(rendered)
        if any(isinstance(name, tuple) for name in self._in_names):
            code_block.write(f'{len(rendered_in_names)},')
            for idx, in_name in enumerate(rendered_in_names):
                code_block.write(f'{in_name}{"," if idx < len(rendered_in_names) - 1 else ""}')
        else:
            code_block.write(f'{len(rendered_in_names)}, {", ".join(rendered_in_names)}')
        code_block.deindent()
        code_block.write(");")

    def __str__(self):
        in_names = []
        for in_name in self._in_names:
            rendered = self.render_alias(in_name)
            if rendered:
                in_names.append(rendered)
        names_len = len(in_names)
        in_names = ', '.join(in_names)
        return f'AddStackedTensors("{self._out_name}", {names_len}, {in_names});'
