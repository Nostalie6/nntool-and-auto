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

from collections.abc import Sequence

class SequenceContainer(Sequence):
    def __init__(self, *inputs) -> None:
        self._inputs = inputs

    @property
    def inputs(self):
        return self._inputs

    def __getitem__(self, k):
        return self._inputs.__getitem__(k)

    def __len__(self):
        return self._inputs.__len__()
