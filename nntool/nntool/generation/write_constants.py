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

import os
from typing import Sequence

from nntool.generation.at_types.tc_arg_info import TCArgInfo


def write_constants(global_recs: Sequence[TCArgInfo], tensor_directory=None):
    if tensor_directory is None:
        tensor_directory = "."
    elif tensor_directory != ".":
        os.makedirs(tensor_directory, mode=0o750, exist_ok=True)
    for global_rec in global_recs:
        if global_rec.const_info is None:
            continue
        const_info = global_rec.const_info
        const_info.write_constant(tensor_directory)
