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

import hashlib
from abc import ABC, abstractmethod

from nntool.graph.types import InputNode, OutputNode
from nntool.utils.slugify import variablize


class NamingConvension(ABC):

    def __init__(self, G=None):
        self._G = G
        self._name_suffix = ''

    @property
    def G(self):
        return self._G

    @G.setter
    def G(self, val):
        self._G = val

    @property
    def name_suffix(self):
        return self._name_suffix

    @name_suffix.setter
    def name_suffix(self, val):
        self._name_suffix = val

    @abstractmethod
    def get_node_name(self, node_name, step_idx, params):
        pass

    @abstractmethod
    def get_edge_name(self, node, step_idx, edge_type, edge_order=None):
        pass

    @abstractmethod
    def get_global_name(self, name, step_idx, params, gtype):
        pass

    @abstractmethod
    def get_project_name(self):
        pass

class DefaultNamingConvension(NamingConvension):

    def __init__(self, *args, anonymise=False, **kwargs):
        super(DefaultNamingConvension, self).__init__(*args, **kwargs)
        self._anonymise = anonymise
        self._name_cache = set()

    def _get_step_name(self, name, step_idx):
        if self._anonymise:
            return f'S{step_idx}_{hashlib.sha1(name.encode("UTF-8")).hexdigest()[:10]}'
        return f'S{step_idx}_{name}'

    def get_project_name(self):
        return variablize(self.G.name)

    def get_global_name(self, name, step_idx, params, gtype):
        return self._get_step_name(gtype.capitalize(), step_idx)

    def get_node_name(self, node_name, step_idx, params):
        if isinstance(params, (InputNode, OutputNode)):
            return f"{node_name.capitalize()}"
        return self._get_step_name(self.__get_node_name(node_name, params), step_idx)

    def __get_node_name(self, node_name, params):
        if self.name_suffix:
            return f'{params.name}_{self.name_suffix}'
        return params.name

    def get_edge_name(self, node, step_idx, edge_type, edge_order=None):
        node_name = node.name
        if hasattr(node, 'short_name') and node.short_name:
            return self._get_step_name(node.short_name.capitalize(), step_idx)
        if edge_type == "in":
            return f"{node_name.capitalize()}"
        if edge_type == "out":
            if self.G.num_out_edges(node_name):
                return self.G.out_edges(node_name)[0].to_node.name.capitalize()
            return node_name.capitalize()
        if edge_type == "in_out":
            ename = "S{}_Output".format(step_idx)
            if edge_order is not None:
                return ename + "_{}".format(edge_order)
            return ename
        raise ValueError("unknown edge type")
