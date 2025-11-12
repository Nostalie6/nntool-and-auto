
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

import itertools
import typing
from typing import Any, Iterator
from collections.abc import MutableMapping

SCOPE_SEP = '___'

class FrozenMapping(MutableMapping):
    def __init__(self, collection: typing.MutableMapping) -> None:
        self._col = collection
        self._mod = {}

    def __contains__(self, key: str) -> bool:
        return key in self._mod or key in self._col

    def __delitem__(self, key: str) -> None:
        return self._mod.__delitem__(key)

    def __getitem__(self, key: str) -> Any:
        if key in self._mod:
            return self._mod.__getitem__(key)
        if key in self._col:
            return self._col.__getitem__(key)
        raise KeyError() # @IgnoreException

    def __setitem__(self, key: str, value: Any) -> None:
        return self._mod.__setitem__(key, value)

    def __iter__(self) -> Iterator:
        return itertools.chain(self._mod.__iter__(), self._col.__iter__())

    def __len__(self) -> int:
        return self._mod.__len__() + self._col.__len__()


class ScopedMutableMapping(MutableMapping):
    def __init__(self, collection: typing.MutableMapping, scope: str, hide=False) -> None:
        # inherit scope of outer collection
        self.scope = scope
        if hide:
            collection = FrozenMapping(collection)
        self._col = collection
        super().__init__()

    @property
    def full_scope(self) -> str:
        if isinstance(self._col, ScopedMutableMapping):
            return f'{self._col.full_scope}{SCOPE_SEP}{self.scope}'
        return self.scope

    @staticmethod
    def is_scoped(key: str) -> bool:
        return SCOPE_SEP in key

    def contains_scoped(self, key: str) -> bool:
        if isinstance(self._col, ScopedMutableMapping):
            return self._col.contains_scoped(key)
        return key in self._col

    def get_key(self, key: str) -> str:
        if self.is_scoped(key) and self.contains_scoped(key):
            return key
        my_scoped_key = f'{self.full_scope}{SCOPE_SEP}{key}'
        if isinstance(self._col, ScopedMutableMapping):
            if self._col.contains_scoped(my_scoped_key):
                return my_scoped_key
            return self._col.get_key(key)
        if my_scoped_key in self._col:
            return my_scoped_key
        return key

    def __delitem__(self, key: str) -> None:
        return self._col.__delitem__(self.get_key(key))

    def __getitem__(self, key: str) -> Any:
        return self._col.__getitem__(self.get_key(key))

    def __setitem__(self, key: str, __value: Any) -> None:
        return self._col.__setitem__(f'{self.scope}{SCOPE_SEP}{key}', __value)

    def __iter__(self) -> Iterator:
        return self._col.__iter__()

    def __len__(self) -> int:
        return self._col.__len__()
