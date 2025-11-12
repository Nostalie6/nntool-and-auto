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


from nntool.graph.types.constant_input import ConstantInputNode


class CompressionMixin():
    @staticmethod
    def check_compressed(node):
        if not isinstance(node, ConstantInputNode) or not node.is_compressed:
            return 0
        #return node.compressed_value.bits | (0x80 if node.compressed_value.sparse else 0)
        return node.compressed_value

    @classmethod
    def check_compressed_in(cls, G, node):
        val = [cls.check_compressed(edge.from_node) if edge else 0
               for edge in G.indexed_in_edges(node)]
        visited = []
        for i, el in enumerate(val):
            if el and el.name not in visited:
                visited.append(el.name)
                val[i] = el.bits | (0x80 if el.sparse else 0)
            else:
                val[i] = 0

        val = val + ([0] * (4 - len(val)))
        return int.from_bytes(bytearray(val), 'little')

    @classmethod
    def which_compressed_int(cls, G, node):
        return [edge.from_node for edge in G.indexed_in_edges(node) if edge and cls.check_compressed(edge.from_node)]
