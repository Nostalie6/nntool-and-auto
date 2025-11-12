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

import argparse

from cmd2 import Cmd2ArgumentParser, with_argparser

from nntool.graph.types.resizers import SpatialResizerNodeBase
from nntool.interpreter.nntool_shell_base import NNToolShellBase



class InputResizerCommand(NNToolShellBase):
    def inputs_choices(self):
        if self.G is None:
            return []
        return [node.name for node in self.G.inputs()]

    def op_choices(self):
        return [fmt.lower() for fmt in SpatialResizerNodeBase.SUPPORTED_OP_TYPES] + ['none']

    # resizer COMMAND
    parser_resizer = Cmd2ArgumentParser("inserts image format node into graphs")
    parser_resizer.add_argument('input_node',
                                choices_method=inputs_choices,
                                help='input node name to format')
    parser_resizer.add_argument('resize_op',
                                choices_method=op_choices,
                                help='input node name to format')
    parser_resizer.add_argument('--from_w', type=int, default=None, help='from_width')
    parser_resizer.add_argument('--from_h', type=int, default=None, help='from_height')

    @with_argparser(parser_resizer)
    def do_input_resizer(self, args: argparse.Namespace):
        """ Add or modify image format options."""
        self._check_graph()
        if args.input_node not in self.G:
            self.perror("input node not found")
            return
        input_node = self.G[args.input_node]
        if args.resize_op == "none":
            self.pfeedback("no resize operation set")
            self.G.add_dimensions()
            return
        if args.from_w is None or args.from_h is None:
            self.pfeedback("no from_shape arguments set")
            return
        from_shape = (args.from_h, args.from_w)
        self.G.insert_resizer(input_node, from_shape, args.resize_op)
