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

import numpy as np

from nntool.graph.types import NNEdge, ReshapeNode, TreeEnsembleClassifierNode, SigmoidNode, SoftMaxNode
from nntool.importer.common.provisional_dim import ProvisionalDim
from nntool.importer.onnx.common import logger

from ..backend_handler import BackendHandler
from ..handler import domain, onnx_op


@onnx_op("TreeEnsembleClassifier")
@domain("ai.onnx.ml")
class TreeEnsembleClassifier(BackendHandler):

    @classmethod
    def _common(cls, node, **kwargs):
        all_nodes = kwargs['all_nodes']
        G = kwargs['G']
        valid_name = kwargs['valid_name']
        inputs = [all_nodes[inp] for inp in node.input]
        x = inputs[0]
        x_shape = x[2].shape
        num_inputs = x_shape[0]
        num_features = x_shape[1]
        class_labels = node.attrs.get('classlabels_int64s')
        if not class_labels:
            class_labels = node.attrs.get('classlabels_strings')
            if not class_labels:
                raise ValueError(
                    f"{valid_name} TreeEnsembleClassifier does not define classes")
            logger.warning("%s TreeEnsembleClassifier Class labels are strings "
                           "but will be converted to 0-%d integers", valid_name, len(class_labels))
            class_labels = list(range(len(class_labels)))
        num_classes = len(class_labels)

        class_ids = node.attrs.get('class_ids', [])
        weights_classes = set(class_ids)
        binary_case = num_classes == 2 and len(weights_classes) == 1;
        if binary_case:
            # in binary case class 1 is always positive class
            if weights_classes == {0}:
                class_ids = [1] * len(class_ids)
        elif len(set(class_ids)) != num_classes:
            logger.warning(
                "%s TreeEnsembleClassifier does not have weights for all class ids", valid_name)
        base_values = node.attrs.get('base_values', [0.0] * num_classes)
        num_base_values = len(base_values)

        if list(class_labels) == list(range(num_classes)):
            class_labels = None

        if binary_case:
            if num_base_values == 1:
                base_values = [0.0, base_values[0]]
            else:
                base_values = [0.0, base_values[1]]
            num_base_values = 2
        elif num_base_values != num_classes:
            raise ValueError(f"TreeEnsembleClassifier {valid_name} has an incorrect number of base values")

        class_nodeids = node.attrs.get('class_nodeids', [])
        class_treeids = node.attrs.get('class_treeids', [])
        class_weights = node.attrs.get('class_weights', [])
        nodes_treeids = node.attrs.get('nodes_treeids', [])
        nodes_nodeids = node.attrs.get('nodes_nodeids', [])
        nodes_falsenodeids = node.attrs.get('nodes_falsenodeids', [])
        nodes_featureids = node.attrs.get('nodes_featureids', [])
        feature_ids = set(nodes_featureids)
        if max(feature_ids) > num_features:
            raise ValueError(
                f"{valid_name} TreeEnsembleClassifier feature index {max(feature_ids)}"
                f" greater than number of features {num_features}")
        nodes_hitrates = node.attrs.get('nodes_hitrates', [])
        nodes_missing_value_tracks_true = node.attrs.get(
            'nodes_missing_value_tracks_true', [])
        nodes_modes = node.attrs.get('nodes_modes', [])
        nodes_truenodeids = node.attrs.get('nodes_truenodeids', [])
        nodes_values = node.attrs.get('nodes_values', [])

        post_transform = node.attrs.get('post_transform', 'NONE')

        # Load all the nodes indexed by (tid, nid) tuple
        nodes = {
            (tid, nid): {
                'mode': mode,
                'links': {
                    False: (tid, false_id) if false_id else None,
                    True: (tid, true_id) if true_id else None,
                },
                'hitrate': hit_rate,
                'mvtt': (tid, mvtt) if mvtt else None,
                'value': val,
                'feat_id': feat_id,
                'tid': tid,
                'nid': nid
            } for tid, nid, mvtt, mode, true_id, false_id, val, feat_id, hit_rate in zip(
                nodes_treeids, nodes_nodeids, nodes_missing_value_tracks_true,
                nodes_modes, nodes_truenodeids, nodes_falsenodeids, nodes_values,
                nodes_featureids, nodes_hitrates)
        }

        # Load all the weights on the leaves
        for tid, nid, cid, weight in zip(class_treeids, class_nodeids, class_ids, class_weights):
            if (tid, nid) not in nodes:
                raise ValueError(
                    f'{valid_name} ({tid}, {nid}) present in classes but not in nodes')
            tree_node = nodes[(tid, nid)]
            if tree_node['mode'] == 'LEAF':
                weights = nodes[(tid, nid)].setdefault('weights', [])
                if weight:
                    weights.append((cid, weight))

        # Now everything is loaded link up the nodes
        for tree_node in nodes.values():
            if tree_node['mode'] == 'LEAF':
                continue
            if tree_node['links'][False]:
                tree_node['links'][False] = nodes[tree_node['links'][False]]
            if tree_node['links'][True]:
                tree_node['links'][True] = nodes[tree_node['links'][True]]
            if tree_node['mvtt']:
                tree_node['mvtt'] = nodes[tree_node['mvtt']]

        # Now collect some stats on the nodes and create the tree structure
        trees = {}
        for tid, nid, mode in zip(nodes_treeids, nodes_nodeids, nodes_modes):
            if tid not in trees:
                trees[tid] = {
                    'root': nodes[(tid, nid)],                      # Root node of the tree
                    'modes': set(),                                 # Set of test modes used by the tree
                    'stats': {
                        'values': (float('inf'), float('-inf')),    # Min and max values in nodes
                        'weights': (float('inf'), float('-inf')),   # Min and max weights in leaves
                        'max_weights': 0,                           # Maximum number of weights in a single leaf
                        'num_nodes': 0,                             # Number of internal nodes
                        'num_leaves': 0                             # Number of leaves
                    }
                }
            stats = trees[tid]['stats']
            tree_node = nodes[(tid, nid)]
            if mode == 'LEAF':
                stats['num_leaves'] += 1
                wmin_max = stats['weights']
                if 'weights' not in tree_node:
                    tree_node['weights'] = []
                    continue
                stats['max_weights'] = max(
                    stats['max_weights'], len(tree_node['weights']))
                for _, weight in tree_node['weights']:
                    stats['weights'] = (
                        min(wmin_max[0], weight), max(wmin_max[1], weight))
            else:
                stats['num_nodes'] += 1
                vmin_max = stats['values']
                value = tree_node['value']
                stats['values'] = (min(vmin_max[0], value),
                                   max(vmin_max[1], value))
                trees[tid]['modes'].add(mode)
        inp_node = x[0]
        inp_idx = x[1]

        # If input size is None reshape to 1
        if num_inputs is None:
            params = ReshapeNode(G.unique_name(
                f'{valid_name}_reshape'), shape=(1, num_features))
            G.add_edge(NNEdge(from_node=inp_node,
                       from_idx=inp_idx, to_node=params))
            inp_node = params
            inp_idx = 0
            num_inputs = 1

        # Add the tree node
        params = TreeEnsembleClassifierNode(
            valid_name,
            trees=trees,
            num_classes=num_classes,
            base_values=base_values,
            binary_classifier=binary_case,
            weights_are_all_positive=np.all(np.array(class_weights)>=0),
            class_labels=class_labels)
        G.add_edge(NNEdge(from_node=inp_node, from_idx=inp_idx, to_node=params))
        out_1_params = params
        out_1_idx = 1

        # Add post transform activation on the scores
        if post_transform != 'NONE':
            if post_transform in ['SOFTMAX', 'SOFTMAX_ZERO']:
                act_params = SoftMaxNode(G.unique_name(f'{valid_name}_act'), axis=1)
            elif post_transform in ['LOGISTIC']:
                act_params = SigmoidNode(G.unique_name(f'{valid_name}_act'))
            else:
                raise NotImplementedError(
                    f"{valid_name} TreeEnsembleClassifier post transform {post_transform} not implemented")
            G.add_edge(NNEdge(from_node=out_1_params, from_idx=out_1_idx, to_node=act_params))
            out_1_params = act_params
            out_1_idx = 0

        all_nodes[node.output[0]] = ( # Class
            params, 0, ProvisionalDim((num_inputs,)), None)
        all_nodes[node.output[1]] = ( # Scores
            out_1_params, out_1_idx, ProvisionalDim((num_inputs, num_classes)), None)
        return params

    @classmethod
    def version_1(cls, node, **kwargs):
        return cls._common(node, **kwargs)

    @classmethod
    def version_3(cls, node, **kwargs):
        return cls._common(node, **kwargs)
