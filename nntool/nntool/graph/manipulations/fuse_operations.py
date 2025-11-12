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

from typing import TYPE_CHECKING, Sequence

import numpy as np

from nntool.graph.types import (ConcatNode, ConstantInputNode, LinearNode, BroadcastableActivationFusionNode, MatMulTransposedNode,
                                NNNodeBase, ReshapeNode, NNEdge, MatrixAddNode, MatrixMulNode, MatrixDivNode, MatrixSubNode)
from nntool.graph.types.tensor_shape import SplitNode

if TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph

def broadcasted_twoarg_op_can_fuse(_, nodes: Sequence[NNNodeBase]):
    in0_shapes, in1_shapes = [list(shapes) for shapes in zip(*[(tuple(dim.shape) for dim in node.in_dims) for node in nodes])]
    return len(set(in0_shapes)) == 1 and len(set(in1_shapes)) == 1

def broadcasted_twoarg_add_in_edges(G: "NNGraph", in_edges: Sequence[NNEdge], concat: ConcatNode):
    cur_const = None
    concat_idx = 0
    # if constants are being concated then they can be grouped if not going elsewhere
    for edge in in_edges:
        from_node = edge.from_node
        if isinstance(from_node, ConstantInputNode) and len(G.out_edges(from_node)) == 1:
            if cur_const:
                cur_const.value = np.concatenate([cur_const.dqvalue, from_node.dqvalue], axis=0)
                G.remove(from_node)
                continue
            cur_const = from_node
        else:
            cur_const = None
        G.add_edge(NNEdge.from_pairs(edge.from_pair, (concat, concat_idx)))
        concat_idx += 1
    if concat_idx == 1:
        G.remove_and_reconnect(concat, edge_class=NNEdge)

def broadcasted_twoarg_op_do_fuse(G: "NNGraph", nodes: Sequence[NNNodeBase]):
    out_shape = tuple(nodes[1].out_dims[0].shape)

    # concats before
    concats = [
        ConcatNode(G.unique_name(f'{nodes[0].name}_group_in{idx}_concat'), axis=0)
        for idx in range(2)
    ]

    # split after
    grouped_out_shape = ((out_shape[0]*len(nodes)),) + out_shape[1:]
    act_slices, out_shapes, axis = SplitNode.get_splits(grouped_out_shape, 0, num_splits=len(nodes))
    split = SplitNode(
        G.unique_name(f'{nodes[0].name}_group_split'),
        act_slices=act_slices, out_shapes=out_shapes, axis=axis)

    all_in_edges = [[], []]
    for idx, node in enumerate(nodes):
        in_edges = G.indexed_in_edges(node)
        out_edges = G.out_edges(node)
        # out edges from split
        G.remove_edges(out_edges)
        G.add_edges(NNEdge.from_pairs((split, idx), edge.to_pair) for edge in out_edges)
        for edge_idx in range(2):
            all_in_edges[edge_idx].append(in_edges[edge_idx])
        G.remove_edges(in_edges)

    G.add_edge(NNEdge(nodes[0], split))
    for edge_idx in range(2):
        broadcasted_twoarg_add_in_edges(G, all_in_edges[edge_idx], concats[edge_idx])
        G.add_edge(NNEdge(
            from_node=concats[edge_idx],
            to_node=nodes[0],
            to_idx=edge_idx))
    G.remove_all(nodes[1:])

def broadcasted_twoarg_fusion_op_can_fuse(G: "NNGraph", nodes: Sequence[NNNodeBase]):
    op_nodes, act_nodes = [list(cnodes) for cnodes in zip(*[node.contained_nodes() for node in nodes])]
    if len(set(act_node.__class__ for act_node in act_nodes)) != 1:
        return False
    if len(set(op_node.__class__ for op_node in op_nodes)) != 1:
        return False
    return broadcasted_twoarg_op_can_fuse(G, op_nodes)


# def linear_can_fuse(_, nodes: Sequence[NNNodeBase]):
#     filter_shapes = [(node.filter_dim.out_c, node.filter_dim.sz) for node in nodes]
#     return len(set(filter_shapes)) == 1

# def linear_do_fuse(G: "NNGraph", nodes: Sequence[NNNodeBase]):
#     filter_shape = (nodes[0].filter_dim.out_c, nodes[0].filter_dim.sz)
#     full_in_shape = nodes[0].filter_dim.sz * len(nodes)
#     full_out_shape = (len(nodes), nodes[0].filter_dim.out_c)

#     # concat before
#     concat = ConcatNode(G.unique_name(f'{nodes[0].name}_grp_inc'), axis=0)
#     reshape_in = ReshapeNode(
#         G.unique_name(f'{nodes[0].name}_grp_inr'),
#         old_shape=(full_in_shape,),
#         shape=(len(nodes), filter_shape[1]))
#     G.add_edge(NNEdge(concat, reshape_in))

#     # split after
#     reshaped_out_shape = (full_out_shape[0]*full_out_shape[1],)
#     reshape_out = ReshapeNode(
#         G.unique_name(f'{nodes[0].name}_grp_outr'),
#         old_shape=full_out_shape,
#         shape=reshaped_out_shape)
#     act_slices, out_shapes, axis = SplitNode.get_splits(reshaped_out_shape, 0, num_splits=len(nodes))
#     split = SplitNode(
#         G.unique_name(f'{nodes[0].name}_grp_outs'),
#         act_slices=act_slices, out_shapes=out_shapes, axis=axis)
#     G.add_edge(NNEdge(reshape_out, split))

#     weight_nodes = []
#     bias_nodes = []

#     weights = []
#     biases = []
#     for idx, node in enumerate(nodes):
#         in_edges = G.indexed_in_edges(node)
#         out_edges = G.out_edges(node)
#         # out edges from split
#         G.remove_edges(out_edges)
#         G.add_edges(NNEdge.from_pairs((split, idx), edge.to_pair) for edge in out_edges)

#         weight_node = in_edges[1].from_node
#         bias_node = in_edges[2].from_node

#         assert isinstance(weight_node, ConstantInputNode) and isinstance(bias_node, ConstantInputNode)

#         # gather weights & biases
#         weights.append(weight_node.dqvalue)
#         biases.append(bias_node.dqvalue)
#         weight_nodes.append(weight_node)
#         bias_nodes.append(bias_node)

#         # input to concat with consistent shape
#         G.remove_edge(in_edges[0])
#         from_pair = in_edges[0].from_pair
#         if tuple(node.in_dims[0].shape) != (filter_shape[1],):
#             reshape = ReshapeNode(
#                 G.unique_name(f'{node.name}_grp_in{idx}r'),
#                 old_shape=node.in_dims[0].shape,
#                 shape=(filter_shape[1],))
#             G.add_edge(NNEdge.from_pairs(from_pair, (reshape, 0)))
#             from_pair = (reshape, 0)
#         G.add_edge(NNEdge.from_pairs(from_pair, (concat, idx)))

#     mul_node = MatMulTransposedNode(G.unique_name(f'{nodes[0]}_grp_matmul'))
#     G.add_edge(NNEdge(reshape_in, mul_node))
#     G.add_edge(NNEdge(mul_node, reshape_out))
#     G.remove_all(nodes)
#     G.remove_all(weight_nodes[1:])
#     G.remove_all(bias_nodes[1:])
#     weight_nodes[0].value = np.concatenate(weights, axis=0)
#     bias_nodes[0].value = np.concatenate(biases, axis=0)
#     G.add_edge(NNEdge.from_pairs((weight_nodes[0], 0), (mul_node, 1)))
#     G.add_edge(NNEdge.from_pairs((bias_nodes[0], 0), (mul_node, 2)))


FUSE_CLASSES = {
    # LinearNode: {
    #     'can_fuse': linear_can_fuse,
    #     'do_fuse': linear_do_fuse
    # },
    MatrixAddNode: {
        'can_fuse': broadcasted_twoarg_op_can_fuse,
        'do_fuse': broadcasted_twoarg_op_do_fuse
    },
    MatrixMulNode: {
        'can_fuse': broadcasted_twoarg_op_can_fuse,
        'do_fuse': broadcasted_twoarg_op_do_fuse
    },
    MatrixSubNode: {
        'can_fuse': broadcasted_twoarg_op_can_fuse,
        'do_fuse': broadcasted_twoarg_op_do_fuse
    },
    MatrixDivNode: {
        'can_fuse': broadcasted_twoarg_op_can_fuse,
        'do_fuse': broadcasted_twoarg_op_do_fuse
    },
    BroadcastableActivationFusionNode: {
        'can_fuse': broadcasted_twoarg_fusion_op_can_fuse,
        'do_fuse': broadcasted_twoarg_op_do_fuse
    }
}

def fuse_operations(G: "NNGraph", nodes: Sequence[NNNodeBase]):
    if len(nodes) < 2:
        raise ValueError("expecting more than one node to fuse")
    if not all(nodes[0].__class__ == node.__class__ for node in nodes):
        raise ValueError("all nodes must be the same class")
    if nodes[0].__class__ not in FUSE_CLASSES:
        raise ValueError(f"don't know how to fuse {nodes[0].__class__.__name__}")
    methods = FUSE_CLASSES[nodes[0].__class__]
    if 'can_fuse' in methods and not methods['can_fuse'](G, nodes):
        names = ','.join(node.name for node in nodes)
        raise ValueError(f"nodes {names} cannot be fused")
    methods['do_fuse'](G, nodes)
    G.add_dimensions()
