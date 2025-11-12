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

import logging
from typing import Mapping

import numpy as np
from bfloat16 import bfloat16
from nntool.graph.types import LSTMNode, RNNNode
from nntool.graph.types.rnn import GRUNode, RNNNodeBase
from nntool.execution.kernels.kernel_base import KernelBase, params_type, qrec_type
from nntool.quantization.new_qrec import AllFloatQRec, QRec
from nntool.utils.diag_collector import DiagCollector
from nntool.utils.fast_float import np_fastsigmoid, np_fasttanh

LOG = logging.getLogger(__name__)

def broadcast(tensor, to_tensor):
    to_tensor_shape = to_tensor.shape
    from_tensor_shape = tensor.shape
    to_tensor_rank = len(to_tensor_shape)
    from_tensor_rank = len(from_tensor_shape)
    if to_tensor_rank == from_tensor_rank:
        return tensor
    if to_tensor_rank > from_tensor_rank:
        to_shape = ((1, ) * (to_tensor_rank-from_tensor_rank)) + tensor.shape
        return tensor.reshape(to_shape)
    while to_tensor_rank < len(from_tensor_shape):
        if from_tensor_shape[0] != 1:
            raise ValueError(f'cannot broadcast reduce from {from_tensor_shape} to {to_tensor_shape}')
        from_tensor_shape = from_tensor_shape[1:]
    return tensor.reshape(from_tensor_shape)

def abs_clip(arr: np.ndarray, abs_limit):
    return np.clip(arr, -abs_limit, abs_limit).astype(arr.dtype)


def relu(x):
    return np.minimum(x, 0)


def sigmoid(x):
    pos_mask = (x >= 0)
    neg_mask = (x < 0)
    z = np.zeros_like(x)
    z[pos_mask] = np.exp(-x[pos_mask])
    z[neg_mask] = np.exp(x[neg_mask])
    top = np.ones_like(x)
    top[neg_mask] = z[neg_mask]
    return top / (1 + z)


def mean_stddev_normalization(arr: np.ndarray):
    mean = np.mean(arr)
    variance = np.sum(np.square(arr - mean)) / arr.size()
    stddev_inv = 1.0 / np.sqrt(variance + 1e-8)
    return (arr - mean) * stddev_inv


def htanh(x):
    return np.minimum(np.maximum(x, -1.0), 1.0)


def tanh(x):
    return np.tanh(x)


ACTIVATIONS = {
    "relu": relu,
    "sigmoid": sigmoid,
    "tanh": tanh
}


def init_stats(details, *names):
    for name in names:
        details[name] = {
            'min': float('inf'), 'max': float('-inf')}


def record_stat(details, name, val):
    details[name]['min'] = min(
        details[name]['min'], val.min())
    details[name]['max'] = max(
        details[name]['max'], val.max())


class RnnFloat32Mixin():
    @classmethod
    def execute(cls, params: RNNNodeBase,
                in_tensors,
                qrec: QRec,
                **kwargs):

        if qrec is None:
            qrec = AllFloatQRec(params)
        details = kwargs['details']
        in_tensor = qrec.prepare_inputs(params, in_tensors, ktype="float")[0]
        args = {params.INPUT_NAMES[idx]: in_tensors[idx]
                for idx in range(1, len(in_tensors))}
        kernel_state = kwargs.get('kernel_states', {}).setdefault(params, {})
        rnn_reset = kwargs.get('rnn_reset')
        if rnn_reset:
            if (rnn_reset == "always" or
               (rnn_reset == "first" and not kernel_state.get('states'))):
                for state_key in params.STATE_PARAMETERS:
                    args[state_key] = args[state_key].copy()
            elif rnn_reset == "first":
                states = kernel_state['states']
                for state_key in params.STATE_PARAMETERS:
                    args[state_key] = states[state_key]
            else:
                raise ValueError(f'unexpected value for rnn_reset {rnn_reset}')
        elif params.always_reset_state:
            for state_key in params.STATE_PARAMETERS:
                args[state_key] = args[state_key].copy()
        assert in_tensor.shape[0] == params.n_input_cells, "input shape incorrect - n_input_cells"
        if params.n_batches > 1:
            assert in_tensor.shape[1] == params.n_batches, "input shape incorrect - n_batches"
            assert in_tensor.shape[2] == params.n_inputs, "input shape incorrect - n_inputs"
        else:
            assert in_tensor.shape[1] == params.n_inputs, "input shape incorrect - n_inputs"
        if params.revert:
            in_tensor = np.flip(in_tensor, axis=0)
        out_dtype = qrec.out_qs[0].dtype if qrec.ktype.startswith(
            'float') else np.float32
        if params.n_batches > 1:
            out_tensor = np.zeros([params.n_output_cells, params.n_batches, params.n_states], dtype=out_dtype)
        else:
            out_tensor = np.zeros([params.n_output_cells, params.n_states], dtype=out_dtype)
        out_idx = 0
        if details is not None:
            init_stats(
                details,
                'range_state')
            if isinstance(params, LSTMNode):
                DiagCollector.active_set('__rnn_quant')
                init_stats(
                    details,
                    'range_cell',
                )
            elif isinstance(params, (GRUNode, RNNNode)):
                DiagCollector.active_set('__rnn_quant')

        step_kernel = (
            cls.step_kernel if (
                qrec.cache.get("float_dtype", np.float32) == np.float32 and not kwargs.get("emulate_at")
            ) or not hasattr(cls, "step_kernel_at") else
            cls.step_kernel_at)
        for idx in range(params.n_cells):
            if isinstance(params, LSTMNode):
                res, new_i_state, new_c_state = step_kernel(
                    params, args, idx, in_tensor, details=details,
                    qrec=qrec)
            else:
                res, new_i_state = step_kernel(
                    params, args, idx, in_tensor, details=details,
                    qrec=qrec)
            if idx >= (params.n_cells - params.n_output_cells):
                out_tensor[out_idx] = res
                out_idx += 1

            if details is not None:
                record_stat(details, 'range_state', res)
                if isinstance(params, LSTMNode):
                    record_stat(details, 'range_cell', args['c_state'])
        
        if details is not None:
            if isinstance(params, RNNNode):
                DiagCollector.store_ranges(
                    details,
                    '__rnn_quant',
                    'input_dot',
                    'state_dot',
                )
                DiagCollector.deactivate()
                DiagCollector.clear(set_name='__rnn_quant')
            elif isinstance(params, LSTMNode):
                DiagCollector.store_ranges(
                    details,
                    '__rnn_quant',
                    'i_gate_i',
                    'c_gate_i',
                    'f_gate_i',
                    'o_gate_i',
                    'i_gate_r',
                    'c_gate_r',
                    'f_gate_r',
                    'o_gate_r',
                    'i_gate',
                    'c_gate',
                    'f_gate',
                    'o_gate',
                )
                DiagCollector.deactivate()
                DiagCollector.clear(set_name='__rnn_quant')
            elif isinstance(params, GRUNode):
                DiagCollector.store_ranges(
                    details,
                    '__rnn_quant',
                    'z_gate_inp',
                    'r_gate_inp',
                    'h_gate_inp',
                    'z_gate_state',
                    'r_gate_state',
                    'h_gate_state',
                    'z_gate',
                    'r_gate',
                    'h_gate',
                )
                DiagCollector.deactivate()
                DiagCollector.clear(set_name='__rnn_quant')

        if params.revert:
            out_tensor = np.flip(out_tensor, axis=0)
        if params.output_directions:
            out_tensor = np.expand_dims(out_tensor, 0)
            new_i_state = np.expand_dims(new_i_state, 0)
            if isinstance(params, LSTMNode):
                new_c_state = np.expand_dims(new_c_state, 0)
        out_params = [out_tensor]
        if rnn_reset == "first":
            states = kernel_state.setdefault('states', {})
            states[params.STATE_PARAMETERS[0]] = new_i_state
            if isinstance(params, LSTMNode):
                states[params.STATE_PARAMETERS[1]] = new_c_state
        if params.output_h_state:
            out_params.append(new_i_state)
        if isinstance(params, LSTMNode) and params.output_c_state:
            out_params.append(new_c_state)
        return out_params


@params_type(RNNNode)
@qrec_type('float')
class RNNFloat32(RnnFloat32Mixin, KernelBase):
    @classmethod
    def step_kernel(cls, params: RNNNode,
                    args: Mapping[str, np.ndarray],
                    idx: int,
                    input_tensor: np.ndarray,
                    qrec: QRec = None,
                    **kwargs):

        del kwargs

        # These two sections could be combined by stacking the weights horizontally
        # and the input and state vertically

        # For each cell: compute input_weight * input if there is an input
        if idx < params.n_input_cells:
            input_gate_scratch = (input_tensor[idx] @ args['i_2_i_w'].T).astype(input_tensor[idx].dtype)
            DiagCollector.record(
                'input_dot', input_gate_scratch, node=params)

        # For each cell: compute recurrent_weight * output_state
        state_scratch = (args['i_state'] @ args['r_2_i_w'].T).astype(args['i_state'].dtype)
        DiagCollector.record(
            'state_dot', state_scratch, node=params)

        input_gate_scratch = args['i_b'].copy() + state_scratch + input_gate_scratch

        DiagCollector.record(
            'before_act', input_gate_scratch, node=params)

        input_gate_scratch = ACTIVATIONS[params.activation](input_gate_scratch)
        DiagCollector.record(
            'h_state_out', input_gate_scratch, node=params)
        DiagCollector.record_ref(
            'h_state_prescale', 'h_state_out', node=params)

        args['i_state'] = input_gate_scratch.copy()
        return input_gate_scratch, args['i_state']


@params_type(GRUNode)
@qrec_type('float')
class GRUFloat32(RnnFloat32Mixin, KernelBase):
    @classmethod
    def step_kernel(cls, params: GRUNode,
                    args: Mapping[str, np.ndarray],
                    idx: int,
                    input_tensor: np.ndarray,
                    qrec: QRec = None,
                    **kwargs):

        del kwargs
        DiagCollector.record('h_state', args['h_state'], node=params)
        DiagCollector.record('input', input_tensor[idx], node=params)
        z_gate_scratch = 0
        r_gate_scratch = 0

        DiagCollector.record('z_weigths', args['w_2_z_w'], node=params)
        if idx < params.n_input_cells:
            z_gate_scratch += (input_tensor[idx] @ args['w_2_z_w'].T).astype(input_tensor[idx].dtype)
            r_gate_scratch += (input_tensor[idx] @ args['w_2_r_w'].T).astype(input_tensor[idx].dtype)
            DiagCollector.record('z_gate_inp', z_gate_scratch, node=params)
            DiagCollector.record('r_gate_inp', r_gate_scratch, node=params)

        # zt = f(Xt*(Wz^T) + Ht-1*(Rz^T) + Wbz + Rbz)
        z_gate_state = (args['h_state'] @ args['r_2_z_w'].T).astype(args['h_state'].dtype)
        DiagCollector.record('z_gate_state', z_gate_state, node=params)
        z_gate_scratch += z_gate_state + args['z_b'].copy()
        DiagCollector.record('z_gate', z_gate_scratch, node=params)
        z_gate_scratch = sigmoid(z_gate_scratch)
        DiagCollector.record('z_gate_sigmoid', z_gate_scratch, node=params)
        # rt = f(Xt*(Wr^T) + Ht-1*(Rr^T) + Wbr + Rbr)
        r_gate_state = (args['h_state'] @ args['r_2_r_w'].T).astype(args['h_state'].dtype)
        DiagCollector.record('r_gate_state', r_gate_state, node=params)
        r_gate_scratch += r_gate_state + args['r_b'].copy()
        DiagCollector.record('r_gate', r_gate_scratch, node=params)
        r_gate_scratch = sigmoid(r_gate_scratch)
        DiagCollector.record('r_gate_sigmoid', r_gate_scratch, node=params)
        if params.linear_before_reset:
            # ht = g(Xt*(Wh^T) + (rt (.) (Ht-1*(Rh^T) + Rbh)) + Wbh) # when linear_before_reset != 0
            # h_gate_scratch already has Wbh in it
            h_gate_recurrent = ((args['h_state'] @ args['r_2_h_w'].T).astype(args['h_state'].dtype) + args['r_h_b'])
            DiagCollector.record(
                'h_gate_state', h_gate_recurrent,
                node=params)
            h_gate_scratch = h_gate_recurrent * r_gate_scratch
            DiagCollector.record(
                'hr_hadamard', h_gate_scratch,
                node=params)

        else:
            # ht = g(Xt*(Wh^T) + (rt (.) Ht-1)*(Rh^T) + Rbh + Wbh) # default, when linear_before_reset = 0
            # Rbh + Wbh is done above
            h_gate_scratch = args['h_state'] * r_gate_scratch
            DiagCollector.record(
                'hr_hadamard', h_gate_scratch,
                node=params)
            h_gate_scratch = (h_gate_scratch @ args['r_2_h_w'].T).astype(h_gate_scratch) + args['r_h_b']
            DiagCollector.record(
                'h_gate_state', h_gate_scratch,
                node=params)

        h_gate_input = np.repeat(args['w_h_b'], params.n_batches).reshape((params.n_batches, args['w_h_b'].shape[0]))
        if idx < params.n_input_cells:
            h_gate_input += (input_tensor[idx] @ args['w_2_h_w'].T).astype(input_tensor[idx].dtype)
        DiagCollector.record(
            'h_gate_inp', h_gate_input,
            node=params)
        h_gate_scratch += broadcast(h_gate_input, h_gate_scratch)
        DiagCollector.record(
            'h_gate', h_gate_scratch,
            node=params)
        h_gate_scratch = tanh(h_gate_scratch)
        DiagCollector.record('hr_gate_tanh', h_gate_scratch, node=params)

        # Ht = (1 - zt) (.) ht + zt (.) Ht-1
        args['h_state'] = (1 - z_gate_scratch) * \
            h_gate_scratch + z_gate_scratch * args['h_state']
        DiagCollector.record('h_state_out', args['h_state'], node=params)
        DiagCollector.record_ref('h_state_out_prenorm', 'h_state_out', node=params)

        return args['h_state'].copy(), args['h_state'].copy()

    @classmethod
    def step_kernel_at(
            cls, params: GRUNode,
            args: Mapping[str, np.ndarray],
            idx: int,
            input_tensor: np.ndarray,
            qrec: QRec = None,
            **kwargs
        ):

        int_dtype = qrec.cache.get("internal_dtype", np.float32)
        dyn_quant = qrec.cache.get("dyn_quant", False)
        del kwargs
        z_gate_scratch = 0
        r_gate_scratch = 0

        if idx < params.n_input_cells:
            z_gate_scratch += (input_tensor[idx] @ args['w_2_z_w'].T).astype(input_tensor[idx].dtype)
            r_gate_scratch += (input_tensor[idx] @ args['w_2_r_w'].T).astype(input_tensor[idx].dtype)
            if dyn_quant:
                z_gate_scratch = qrec.cache["mul_biases_q"]["w_2_z_w"].apply_scales(z_gate_scratch, axis=None)
                r_gate_scratch = qrec.cache["mul_biases_q"]["w_2_r_w"].apply_scales(r_gate_scratch, axis=None)
            DiagCollector.record('z_gate_inp', z_gate_scratch, node=params)
            DiagCollector.record('r_gate_inp', r_gate_scratch, node=params)

        # zt = f(Xt*(Wz^T) + Ht-1*(Rz^T) + Wbz + Rbz)
        z_gate_state = (args['h_state'] @ args['r_2_z_w'].T).astype(args['h_state'].dtype)
        if dyn_quant:
            z_gate_state = qrec.cache["mul_biases_q"]["r_2_z_w"].apply_scales(z_gate_state, axis=None)
        DiagCollector.record('z_gate_state', z_gate_state, node=params)

        z_gate_scratch += z_gate_state + args['z_b'].copy()
        z_gate_scratch = np_fastsigmoid(z_gate_scratch.astype(int_dtype), dtype=int_dtype)

        DiagCollector.record('z_gate_sigmoid', z_gate_scratch, node=params)

        # rt = f(Xt*(Wr^T) + Ht-1*(Rr^T) + Wbr + Rbr)
        r_gate_state = (args['h_state'] @ args['r_2_r_w'].T).astype(args['h_state'].dtype)
        if dyn_quant:
            r_gate_state = qrec.cache["mul_biases_q"]["r_2_r_w"].apply_scales(r_gate_state, axis=None)

        r_gate_scratch += r_gate_state + args['r_b'].copy()
        r_gate_scratch = np_fastsigmoid(r_gate_scratch.astype(int_dtype), dtype=int_dtype)

        DiagCollector.record('r_gate_sigmoid', r_gate_scratch, node=params)

        if params.linear_before_reset:
            # ht = g(Xt*(Wh^T) + (rt (.) (Ht-1*(Rh^T) + Rbh)) + Wbh) # when linear_before_reset != 0
            # h_gate_scratch already has Wbh in it
            h_gate_recurrent = (args['h_state'] @ args['r_2_h_w'].T).astype(args['h_state'].dtype)
            if dyn_quant:
                h_gate_recurrent = qrec.cache["mul_biases_q"]["r_2_h_w"].apply_scales(h_gate_recurrent, axis=None)

            h_gate_recurrent += args['r_h_b']
            h_gate_scratch = h_gate_recurrent * r_gate_scratch

        else:
            # ht = g(Xt*(Wh^T) + (rt (.) Ht-1)*(Rh^T) + Rbh + Wbh) # default, when linear_before_reset = 0
            # Rbh + Wbh is done above
            h_gate_scratch = args['h_state'] * r_gate_scratch
            h_gate_scratch = (h_gate_scratch @ args['r_2_h_w'].T).astype(h_gate_scratch)
            if dyn_quant:
                h_gate_scratch = qrec.cache["mul_biases_q"]["r_2_h_w"].apply_scales(h_gate_scratch, axis=None)
            h_gate_scratch += args['r_h_b']

        h_gate_input = 0.0
        if idx < params.n_input_cells:
            h_gate_input += (input_tensor[idx] @ args['w_2_h_w'].T).astype(input_tensor[idx].dtype)
            if dyn_quant:
                h_gate_input = qrec.cache["mul_biases_q"]["w_2_h_w"].apply_scales(h_gate_input, axis=None)

        h_gate_input += args['w_h_b'].copy()
        h_gate_scratch += h_gate_input
        h_gate_scratch = np_fasttanh(h_gate_scratch.astype(int_dtype), dtype=int_dtype)

        DiagCollector.record('hr_gate_tanh', h_gate_scratch, node=params)

        # Ht = (1 - zt) (.) ht + zt (.) Ht-1
        args['h_state'] = ((1 - z_gate_scratch) * \
            h_gate_scratch + z_gate_scratch * args['h_state']).astype(args['h_state'].dtype)

        return args['h_state'].copy(), args['h_state'].copy()

def ce(a1, a2):
    return np.max(np.abs(a1-a2))

@params_type(LSTMNode)
@qrec_type('float')
class LSTMFloat32(RnnFloat32Mixin, KernelBase):
    @classmethod
    def step_kernel(cls, params: LSTMNode,
                    args: Mapping[str, np.ndarray],
                    idx: int,
                    input_tensor: np.ndarray,
                    qrec: QRec = None,
                    **kwargs):

        del kwargs
        use_cifg = args.get('i_2_i_w') is None
        use_peephole = args.get('c_2_o_w') is not None
        use_layer_norm = args.get('f_norm') is not None

        # Initialize scratch buffers with bias for regular lstm or initialize with
        # zero for layer norm lstm.
        input_gate_scratch = None
        DiagCollector.record('i_state', args['i_state'], node=params)
        DiagCollector.record('c_state', args['c_state'], node=params)
        DiagCollector.record('input', input_tensor[idx], node=params)

        state_shape = (params.n_batches, params.n_states) if params.n_states > 1 else (params.n_states,)

        if not use_cifg:
            input_gate_scratch = np.zeros(
                state_shape).astype(args['i_b'].dtype)
        forget_gate_scratch = np.zeros(
            state_shape).astype(args['f_b'].dtype)
        cell_scratch = np.zeros(state_shape).astype(args['c_b'].dtype)
        output_gate_scratch = np.zeros(
            state_shape).astype(args['o_b'].dtype)

        # These two sections could be combined by stacking the weights horizontally
        # and the input and state vertically

        # For each cell: compute input_weight * input if there is an input
        if idx < params.n_input_cells:
            if not use_cifg:
                input_gate_scratch += (input_tensor[idx] @ args['i_2_i_w'].T).astype(input_gate_scratch.dtype)
            # in = ScaleW * ScaleI
            forget_gate_scratch += (input_tensor[idx] @ args['i_2_f_w'].T).astype(forget_gate_scratch.dtype)
            cell_scratch += (input_tensor[idx] @ args['i_2_c_w'].T).astype(cell_scratch.dtype)
            output_gate_scratch += (input_tensor[idx] @ args['i_2_o_w'].T).astype(output_gate_scratch.dtype)
            DiagCollector.record('i_gate_i', input_gate_scratch, node=params)
            DiagCollector.record('f_gate_i', forget_gate_scratch, node=params)
            DiagCollector.record('c_gate_i', cell_scratch, node=params)
            DiagCollector.record('o_gate_i', output_gate_scratch, node=params)

        # For each cell: compute recurrent_weight * output_state
        if not use_cifg:
            input_gate_scratch_state = (args['i_state'] @ args['r_2_i_w'].T).astype(args['r_2_i_w'].dtype)
            DiagCollector.record('i_gate_r', input_gate_scratch_state, node=params)
        # in + ScaleRW * ScaleOState
        forget_gate_scratch_state = (args['i_state'] @ args['r_2_f_w'].T).astype(args['r_2_f_w'].dtype)
        cell_scratch_state = (args['i_state'] @ args['r_2_c_w'].T).astype(args['r_2_c_w'].dtype)
        output_gate_scratch_state = (args['i_state'] @ args['r_2_o_w'].T).astype(args['r_2_o_w'].dtype)
        DiagCollector.record('f_gate_r', forget_gate_scratch_state, node=params)
        DiagCollector.record('c_gate_r', cell_scratch_state, node=params)
        DiagCollector.record('o_gate_r', output_gate_scratch_state, node=params)

        if not use_cifg:
            input_gate_scratch += args['i_b'].copy() + input_gate_scratch_state

        forget_gate_scratch += args['f_b'].copy() + forget_gate_scratch_state
        cell_scratch += args['c_b'].copy() + cell_scratch_state
        output_gate_scratch += args['o_b'].copy() + output_gate_scratch_state

        DiagCollector.record('i_gate', input_gate_scratch, node=params)
        DiagCollector.record('f_gate', forget_gate_scratch, node=params)
        DiagCollector.record('c_gate', cell_scratch, node=params)
        DiagCollector.record('o_gate', output_gate_scratch, node=params)

        DiagCollector.record_ref('i_gate_post_bias', 'i_gate', node=params)
        DiagCollector.record_ref('f_gate_post_bias', 'f_gate', node=params)
        DiagCollector.record_ref('c_gate_post_bias', 'c_gate', node=params)
        DiagCollector.record_ref('o_gate_post_bias', 'o_gate', node=params)

        # For each cell: update input gate.
        if not use_cifg:
            if use_peephole:
                input_gate_scratch += args['c_2_i_w'] * args['c_state']
            if use_layer_norm:
                input_gate_scratch = mean_stddev_normalization(
                    input_gate_scratch)
                input_gate_scratch *= args['i_norm']
                input_gate_scratch += args['i_b']
            input_gate_scratch = sigmoid(input_gate_scratch)
            # sigmoid at scale
            DiagCollector.record('i_gate_after_act',
                                 input_gate_scratch, node=params)

        # For each cell: update forget gate.
        if use_peephole:
            forget_gate_scratch += args['c_2_f_w'] * args['c_state']

        if use_layer_norm:
            forget_gate_scratch = mean_stddev_normalization(
                forget_gate_scratch)
            forget_gate_scratch *= args['f_norm']
            forget_gate_scratch += args['f_b']

        forget_gate_scratch = sigmoid(forget_gate_scratch)
        DiagCollector.record('f_gate_after_act',
                             forget_gate_scratch, node=params)

        # For each cell: update the cell.
        args['c_state'] = args['c_state'] * forget_gate_scratch
        DiagCollector.record('cstate_cbar_f', args['c_state'], node=params)

        if use_layer_norm:
            cell_scratch = mean_stddev_normalization(cell_scratch)
            cell_scratch *= args['c_norm']
            cell_scratch += args['c_b']

        cell_scratch = tanh(cell_scratch)
        DiagCollector.record('c_gate_after_act', cell_scratch, node=params)

        if use_cifg:
            forget_gate_scratch = 1.0 - forget_gate_scratch
            cstate_c_i = cell_scratch * forget_gate_scratch
        else:
            cstate_c_i = cell_scratch * input_gate_scratch
        DiagCollector.record('cstate_c_i', cstate_c_i, node=params)
        args['c_state'] += cstate_c_i
        DiagCollector.record('c_state_before_scale',
                             args['c_state'], node=params)
        if params.cell_clip > 0.0:
            args['c_state'] = abs_clip(args['c_state'], params.cell_clip)

        # For each cell: update the output gate.
        if use_peephole:
            output_gate_scratch += args['c_2_o_w'] * args['c_state']

        if use_layer_norm:
            output_gate_scratch = mean_stddev_normalization(
                output_gate_scratch)
            output_gate_scratch *= args['o_norm']
            output_gate_scratch += args['o_b']

        output_gate_scratch = sigmoid(output_gate_scratch)
        DiagCollector.record('o_gate_after_act',
                             output_gate_scratch, node=params)
        DiagCollector.record('c_state_out', args['c_state'], node=params)
 
        cell_scratch = tanh(args['c_state'])
        output_gate_scratch *= cell_scratch
        DiagCollector.record('output', output_gate_scratch, node=params)

        use_projection_weight = args.get('proj_w') is not None
        use_projection_bias = args.get('proj_b') is not None

        if use_projection_weight or use_projection_bias:
            raise NotImplementedError("LSTMP is not yet supported by kernel")

        args['i_state'] = output_gate_scratch.copy()
        return output_gate_scratch, args['i_state'], args['c_state']

    @classmethod
    def step_kernel_at(
            cls, params: LSTMNode,
            args: Mapping[str, np.ndarray],
            idx: int,
            input_tensor: np.ndarray,
            qrec: QRec = None,
            **kwargs
        ):

        int_dtype = qrec.cache.get("internal_dtype", np.float32)
        dyn_quant = qrec.cache.get("dyn_quant", False)
        del kwargs
        use_cifg = args.get('i_2_i_w') is None
        use_peephole = args.get('c_2_o_w') is not None
        use_layer_norm = args.get('f_norm') is not None

        # Initialize scratch buffers with bias for regular lstm or initialize with
        # zero for layer norm lstm.
        input_gate_scratch = None
        state_shape = (params.n_batches, params.n_states) if params.n_states > 1 else (params.n_states,)

        if not use_cifg:
            input_gate_scratch = np.zeros(state_shape).astype(args['i_b'].dtype)

        forget_gate_scratch    = np.zeros(state_shape).astype(args['f_b'].dtype)
        cell_scratch           = np.zeros(state_shape).astype(args['c_b'].dtype)
        output_gate_scratch    = np.zeros(state_shape).astype(args['o_b'].dtype)

        # These two sections could be combined by stacking the weights horizontally
        # and the input and state vertically

        # For each cell: compute input_weight * input if there is an input
        if idx < params.n_input_cells:
            if not use_cifg:
                input_gate_scratch += (input_tensor[idx] @ args['i_2_i_w'].T).astype(input_gate_scratch.dtype)
            # in = ScaleW * ScaleI
            forget_gate_scratch += (input_tensor[idx] @ args['i_2_f_w'].T).astype(forget_gate_scratch.dtype)
            cell_scratch        += (input_tensor[idx] @ args['i_2_c_w'].T).astype(cell_scratch.dtype)
            output_gate_scratch += (input_tensor[idx] @ args['i_2_o_w'].T).astype(output_gate_scratch.dtype)

            if dyn_quant:
                if not use_cifg:
                    input_gate_scratch = qrec.cache["mul_biases_q"]["i_2_i_w"].apply_scales(input_gate_scratch, axis=None)
                forget_gate_scratch    = qrec.cache["mul_biases_q"]["i_2_f_w"].apply_scales(forget_gate_scratch, axis=None)
                cell_scratch           = qrec.cache["mul_biases_q"]["i_2_c_w"].apply_scales(cell_scratch, axis=None)
                output_gate_scratch    = qrec.cache["mul_biases_q"]["i_2_o_w"].apply_scales(output_gate_scratch, axis=None)
            DiagCollector.record('i_gate_i', input_gate_scratch,  node=params)
            DiagCollector.record('f_gate_i', forget_gate_scratch, node=params)
            DiagCollector.record('c_gate_i', cell_scratch,        node=params)
            DiagCollector.record('o_gate_i', output_gate_scratch, node=params)

        # For each cell: compute recurrent_weight * output_state
        if not use_cifg:
            input_gate_scratch_state = (args['i_state'] @ args['r_2_i_w'].T).astype(args['i_state'].dtype)

        # in + ScaleRW * ScaleOState
        forget_gate_scratch_state = (args['i_state'] @ args['r_2_f_w'].T).astype(args['i_state'].dtype)
        cell_scratch_state        = (args['i_state'] @ args['r_2_c_w'].T).astype(args['i_state'].dtype)
        output_gate_scratch_state = (args['i_state'] @ args['r_2_o_w'].T).astype(args['i_state'].dtype)

        if dyn_quant:
            if not use_cifg:
                input_gate_scratch_state = qrec.cache["mul_biases_q"]["r_2_i_w"].apply_scales(input_gate_scratch_state, axis=None)
            forget_gate_scratch_state    = qrec.cache["mul_biases_q"]["r_2_f_w"].apply_scales(forget_gate_scratch_state, axis=None)
            cell_scratch_state           = qrec.cache["mul_biases_q"]["r_2_c_w"].apply_scales(cell_scratch_state, axis=None)
            output_gate_scratch_state    = qrec.cache["mul_biases_q"]["r_2_o_w"].apply_scales(output_gate_scratch_state, axis=None)
        DiagCollector.record('i_gate_r', input_gate_scratch_state,  node=params)
        DiagCollector.record('f_gate_r', forget_gate_scratch_state, node=params)
        DiagCollector.record('c_gate_r', cell_scratch_state,        node=params)
        DiagCollector.record('o_gate_r', output_gate_scratch_state, node=params)

        if not use_cifg:
            input_gate_scratch += args['i_b'].copy() + input_gate_scratch_state

        forget_gate_scratch += args['f_b'].copy() + forget_gate_scratch_state
        cell_scratch        += args['c_b'].copy() + cell_scratch_state
        output_gate_scratch += args['o_b'].copy() + output_gate_scratch_state
        DiagCollector.record('i_gate', input_gate_scratch,  node=params)
        DiagCollector.record('f_gate', forget_gate_scratch, node=params)
        DiagCollector.record('c_gate', cell_scratch,        node=params)
        DiagCollector.record('o_gate', output_gate_scratch, node=params)

        # For each cell: update input gate.
        if not use_cifg:
            if use_peephole:
                input_gate_scratch += args['c_2_i_w'] * args['c_state']
            if use_layer_norm:
                input_gate_scratch = mean_stddev_normalization(
                    input_gate_scratch)
                input_gate_scratch *= args['i_norm']
                input_gate_scratch += args['i_b']

            input_gate_scratch = np_fastsigmoid(input_gate_scratch.astype(int_dtype), dtype=int_dtype)
            # sigmoid at scale
            DiagCollector.record('i_gate_after_act',
                                 input_gate_scratch, node=params)

        # For each cell: update forget gate.
        if use_peephole:
            forget_gate_scratch += args['c_2_f_w'] * args['c_state']

        if use_layer_norm:
            forget_gate_scratch = mean_stddev_normalization(
                forget_gate_scratch)
            forget_gate_scratch *= args['f_norm']
            forget_gate_scratch += args['f_b']

        forget_gate_scratch = np_fastsigmoid(forget_gate_scratch.astype(int_dtype), dtype=int_dtype)
        DiagCollector.record('f_gate_after_act',
                             forget_gate_scratch, node=params)

        # For each cell: update the cell.
        args['c_state'] = (args['c_state'] * forget_gate_scratch).astype(args['c_state'].dtype)
        DiagCollector.record('cstate_cbar_f', args['c_state'], node=params)

        if use_layer_norm:
            cell_scratch = mean_stddev_normalization(cell_scratch)
            cell_scratch *= args['c_norm']
            cell_scratch += args['c_b']

        cell_scratch = np_fasttanh(cell_scratch.astype(int_dtype), dtype=int_dtype)
        DiagCollector.record('c_gate_after_act', cell_scratch, node=params)

        if use_cifg:
            forget_gate_scratch = 1.0 - forget_gate_scratch
            cstate_c_i = cell_scratch * forget_gate_scratch
        else:
            cstate_c_i = cell_scratch * input_gate_scratch

        DiagCollector.record('cstate_c_i', cstate_c_i, node=params)
        args['c_state'] += cstate_c_i
        DiagCollector.record('c_state_out', args['c_state'], node=params)

        if params.cell_clip > 0.0:
            args['c_state'] = abs_clip(args['c_state'], params.cell_clip)

        # For each cell: update the output gate.
        if use_peephole:
            output_gate_scratch += args['c_2_o_w'] * args['c_state']

        if use_layer_norm:
            output_gate_scratch = mean_stddev_normalization(
                output_gate_scratch)
            output_gate_scratch *= args['o_norm']
            output_gate_scratch += args['o_b']

        output_gate_scratch = np_fastsigmoid(output_gate_scratch.astype(int_dtype), dtype=int_dtype)
        DiagCollector.record('o_gate_after_act', output_gate_scratch, node=params)

        cell_scratch = np_fasttanh(args['c_state'].astype(int_dtype), dtype=int_dtype)
        output_gate_scratch *= cell_scratch
        DiagCollector.record('output', output_gate_scratch, node=params)

        use_projection_weight = args.get('proj_w') is not None
        use_projection_bias = args.get('proj_b') is not None

        if use_projection_weight or use_projection_bias:
            raise NotImplementedError("LSTMP is not yet supported by kernel")

        args['i_state'] = output_gate_scratch.astype(args['i_state'].dtype).copy()
        return output_gate_scratch.astype(args['i_state'].dtype), args['i_state'], args['c_state']
