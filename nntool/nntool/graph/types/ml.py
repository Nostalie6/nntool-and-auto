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

from nntool.graph.dim import Dim
from .base import NNNodeBase, SensitiveToOrderMixin, cls_op_name

@cls_op_name('tree_ensemble_classifier')
class TreeEnsembleClassifierNode(NNNodeBase, SensitiveToOrderMixin):

    def __init__(self, name,
                 trees=None,
                 num_classes=None,
                 base_values=None,
                 class_labels=None,
                 binary_classifier=False,
                 weights_are_all_positive=False,
                 **kwargs):

        super().__init__(name, **kwargs)
        self.trees = trees
        self.num_classes = num_classes
        self.base_values = base_values
        self.class_labels = class_labels
        self.binary_classifier = binary_classifier
        self.weights_are_all_positive = weights_are_all_positive
        self._parameters = None
        self._stats = None

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "trees", "num_classes", "base_values", "class_labels"
        ]})
        return super_attrs

    @property
    def max_nodes_per_tree(self):
        return self.get_stat('max_nodes_per_tree')

    @property
    def min_nodes_per_tree(self):
        return self.get_stat('min_nodes_per_tree')

    @property
    def num_trees(self):
        return self.get_stat('num_trees')

    def get_stat(self, stat_name):
        if self._stats is not None:
            return self._stats[stat_name]
        stats = self._stats = { 'num_trees': len(self.trees) }
        min_nodes = max_nodes = None
        for tree in self.trees.values():
            total_nodes = tree['stats']['num_nodes'] + tree['stats']['num_leaves']
            if min_nodes is None or total_nodes < min_nodes:
                min_nodes = total_nodes
            if max_nodes is None or total_nodes > max_nodes:
                max_nodes = total_nodes
        stats['min_nodes_per_tree'] = min_nodes
        stats['max_nodes_per_tree'] = max_nodes
        return stats[stat_name]

    def __call__(self, *args, **kwargs):
        return super().__call__(*args, num_outputs=2, always_return_array=True, **kwargs)

    def get_parameter_size(self):
        if self._parameters is None:
            self._parameters = sum(tree['stats']['num_leaves']+tree['stats']['num_nodes']
                                   for tree in self.trees)
        return self._parameters

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        x_shape = in_dims[0]
        num_inputs = x_shape[0]
        out_size = [
            Dim.unnamed((num_inputs,)),
            Dim.unnamed((num_inputs, self.num_classes))]
        return out_size

    def __str__(self):
        return f"{len(self.trees)} trees"
