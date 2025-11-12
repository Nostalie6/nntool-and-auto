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

from collections.abc import MutableSet as MutableSetABC
from typing import Sequence, TypeVar

V = TypeVar("V")

class OrderedSet(MutableSetABC[V]):
    def __init__(self, init: Sequence[V] = None) -> None:
        self._set_order = []
        self._set_contents = set()
        if init:
            for elem in init:
                self.add(elem)

    def add(self, value: V):
        if value not in self._set_contents:
            self._set_order.append(value)
            self._set_contents.add(value)

    def discard(self, value: V):
        if value in self._set_contents:
            self._set_order.remove(value)
            self._set_contents.discard(value)

    def __contains__(self, x: V) -> bool:
        return self._set_contents.__contains__(x)

    def __iter__(self):
        return iter(self._set_order)

    def __len__(self):
        return len(self._set_contents)

    def __repr__(self):
        return f"OrderedSet({repr(self._set_order)})"