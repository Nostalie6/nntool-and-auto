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

import re
import hashlib

def get_reasonable_name(name, name_cache=None, anonymise=False, length=30):
    uniq = hashlib.sha1(name.encode("UTF-8")).hexdigest()[:8]
    if anonymise:
        valid_name = f"node_{uniq}"
    else:
        valid_name = f"{re.sub(r'[^a-zA-Z0-9_]', '_', name)[0:length:]}"
        if re.search(r'^[0-9].*', valid_name):
            valid_name = '_' + valid_name
        if name_cache is not None and valid_name not in name_cache:
            name_cache.add(valid_name)
            return valid_name
        valid_name += f'_{uniq}'
    if name_cache is None:
        return valid_name
    idx = 0
    while f'{valid_name}_{idx}' in name_cache:
        idx += 1
    valid_name = f'{valid_name}_{idx}'
    name_cache.add(valid_name)
    return valid_name
