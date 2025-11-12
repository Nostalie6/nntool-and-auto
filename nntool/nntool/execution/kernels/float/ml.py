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

import numpy as np
from bfloat16 import bfloat16
from nntool.execution.kernels.kernel_base import (KernelBase, params_type,
                                                  qrec_type)
from nntool.graph.types import TreeEnsembleClassifierNode
from nntool.quantization.new_qrec import AllFloatQRec, QRec

TREE_TESTS = {
    'BRANCH_LEQ': lambda x,y: x<=y,
    'BRANCH_LT': lambda x,y: x<y,
    'BRANCH_GTE': lambda x,y: x>=y,
    'BRANCH_GT': lambda x,y: x>y,
    'BRANCH_EQ': lambda x,y: x==y,
    'BRANCH_NEQ': lambda x,y: x!=y,
}

@params_type(TreeEnsembleClassifierNode)
@qrec_type('float')
class TreeEnsembleClassifierNodeFloat(KernelBase):
    @classmethod
    def execute(cls, params,
                in_tensors,
                qrec: QRec,
                **kwargs):

        if qrec is None:
            qrec = AllFloatQRec(params)
            class_dtype = np.int32
        else:
            class_dtype = qrec.out_qs[0].dtype

        in_tensors = qrec.prepare_inputs(params, in_tensors, ktype="float")
        dtype = qrec.in_qs[0].dtype
        num_inputs = params.in_dims[0].shape[0]

        class_scores = np.array(params.base_values).repeat(repeats=num_inputs).reshape(
            params.in_dims[0].shape[0], params.num_classes).astype(dtype)

        sorted_trees = sorted(params.trees.values(), key=len)
        for idx, feats in enumerate(in_tensors[0]):
            for tree in sorted_trees:
                tree_node = tree['root']
                while True:
                    if not tree_node:
                        break
                    mode = tree_node['mode']
                    if mode == 'LEAF':
                        break
                    feature = dtype(feats[tree_node['feat_id']])
                    tree_node = tree_node['links'][TREE_TESTS[mode](feature, dtype(tree_node['value']))]
                if not tree_node:
                    continue
                for class_id, weight in tree_node['weights']:
                    class_scores[idx][class_id] = np.add(class_scores[idx][class_id], dtype(weight), dtype=dtype)

        if params.binary_classifier:
            # see https://github.com/microsoft/onnxruntime/blob/8d298f6f78f3280ece8d42ddb50caa6e81a6826f/onnxruntime/core/providers/cpu/ml/ml_common.h#L338
            if params.weights_are_all_positive:
                # positive threshold is 0.5. scores have 1-score, score
                classes = np.where(class_scores[:,1] > 0.5, class_dtype(1), class_dtype(0))
                class_scores[:,0] = dtype(1.0) - class_scores[:,1]
            else:
                # positive threshold is 0. scores have -score, score
                classes = np.where(class_scores[:,1] > 0, class_dtype(1), class_dtype(0))
                class_scores[:,0] = np.negative(class_scores[:,1], dtype=dtype)
        else:
            classes = np.argmax(class_scores, axis=1).astype(class_dtype)

        if params.class_labels is not None:
            classes = np.take(params.class_labels, classes)

        return qrec.get_outputs(params, [classes, class_scores], ktype="float")
