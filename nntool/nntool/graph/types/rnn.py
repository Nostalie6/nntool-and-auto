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
import typing

import numpy as np

from nntool.graph.dim import Dim
from nntool.graph.types import (ConstantInputNode, NNEdge, NNNodeBase,
                                SensitiveToOrderMixin,
                                SingleInputAndOutputMixin)
from nntool.graph.types.base import cls_op_name, nargs
from nntool.graph.types.misc import CanCompressMixin
from nntool.quantization.compression.compress import (CompressedVal,
                                                      codes_and_compressed,
                                                      compress,
                                                      get_compressed_sizes)
from nntool.stats.ranges_utils import collect_stat
from nntool.utils.stats_funcs import plot_distribution

if typing.TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph


LOG = logging.getLogger(__name__)

#pylint: disable=abstract-method


class RNNNodeBase(NNNodeBase, SensitiveToOrderMixin, SingleInputAndOutputMixin, CanCompressMixin):
    """Base class for RNN nodes
    """

    INPUT_NAMES = []
    WEIGHTS_NAMES = []
    STATE_PARAMETERS = []

    def __init__(self, name, *args, n_batches=1, n_cells=None, n_states=None, n_inputs=None, n_input_cells=None, n_output_cells=None,
                 activation="tanh", revert=False, output_directions=False, output_h_state=False, **kwargs):
        super(RNNNodeBase, self).__init__(name, *args, **kwargs)
        self.activation = activation
        self.n_batches = 1 if n_batches is None else n_batches
        self.n_cells = n_cells
        self.n_states = n_states
        self.n_inputs = n_inputs
        self.n_input_cells = n_input_cells
        self.n_output_cells = n_output_cells
        self.at_options.valid_options['OUTPUT_H_STATE'] = int
        self.at_options.valid_options['RNN_USE_HARDACT'] = int
        self.at_options.valid_options['RNN_SAME_INOUT_SCALE'] = int
        self.at_options.valid_options['RNN_STATES_AS_INPUTS'] = int
        self.revert = revert
        self.always_reset_state = True
        if self.hard_act is None:
            self.hard_act = False
        if self.rnn_same_inout_scale is None:
            self.rnn_same_inout_scale = False
        if self.rnn_states_as_inputs is None:
            self.rnn_states_as_inputs = False
        self.output_h_state = output_h_state
        self.output_directions = output_directions
        self._grouped_codebook = None

    def __call__(self, *args, num_outputs=1, always_return_array=False, **kwargs):
        return super().__call__(
            *args,
            num_outputs=num_outputs + 1 if self.output_h_state else num_outputs,
            always_return_array=always_return_array,
            **kwargs)

    def compress_constants(
            self,
            G,
            bits: int = None,
            min_qsnr: int = None,
            force_sparse=False,
            allow_sparse=True,
            clustering_algo: str = "kmeans"):
        w_node = list(self.get_param_nodes(G, self.WEIGHTS_NAMES).values())[0]
        if G.quantization and w_node.name in G.quantization:
            qbits = G.quantization[w_node.name].out_qs[0].bits
        else:
            qbits = 8
        self.compress_weights_grouped(
            G, bits=bits, min_qsnr=min_qsnr,
            force_sparse=force_sparse, allow_sparse=allow_sparse, qbits=qbits,
            clustering_algo=clustering_algo)

    def compress_weights_grouped(
            self, G, bits=None, min_qsnr=None, force_sparse=False,
            allow_sparse=True, qbits=8, threshold=None, clustering_algo="kmeans"):
        w_nodes = self.get_param_nodes(G, self.WEIGHTS_NAMES).values()
        if G.quantization:
            org_weights = np.concatenate([G.quantization[w_node.name].out_qs[0].quantize(w_node.value).flatten() for w_node in w_nodes])
        else:
            qtype = None
            org_weights = np.concatenate([w_node.value.flatten() for w_node in w_nodes])
        name = f"{[node.name for node in w_nodes][0]}_group"
        compressed_grouped_weights = compress(
            name, org_weights, bits=bits, min_qsnr=min_qsnr, force_sparse=force_sparse,
            allow_sparse=allow_sparse, qbits=qbits, threshold=threshold, algo=clustering_algo
        )
        grouped_codebook = compressed_grouped_weights.codebook
        self.grouped_codebook = grouped_codebook
        for w_node in w_nodes:
            if G.quantization:
                qtype = G.quantization[w_node.name].out_qs[0]
                val = qtype.quantize(w_node.dqvalue)
            else:
                qtype = None
                val = w_node.dqvalue
            compressed_val, codes = codes_and_compressed(
                val.flatten(), grouped_codebook, val.shape)
            compressed_size, uncompressed_size, _, _ = get_compressed_sizes(
                val.size, codes, grouped_codebook, bits, qbits, compressed_grouped_weights.sparse, compressed_grouped_weights.sparse)
            w_node._compressed_value = CompressedVal(
                name,
                compressed_val,
                qbits,
                bits,
                grouped_codebook,
                uncompressed_size,
                compressed_size,
                compressed_grouped_weights.sparse,
                compressed_grouped_weights.sparse_idx,
                threshold,
                qtype,
                clustering_algo)
            w_node.use_compressed = True

    def plot_weights_distribution(self, quantized=False, graph=None, hist_bins=500, dequantize=False):
        w_nodes = self.get_param_nodes(graph, self.WEIGHTS_NAMES).values()
        values = np.array([])
        use_compressed = False
        for w_node in w_nodes:
            if quantized or dequantize:
                out_q = graph.quantization[w_node.name].out_qs[0]
                node_val = w_node.value_as(out_q)
                if dequantize:
                    node_val = out_q.dequantize(node_val)
            else:
                node_val = w_node.dqvalue
            values = np.append(values, node_val.flatten())
            use_compressed = use_compressed or w_node.is_compressed
        fig, ax = plot_distribution(values, self.name, hist_bins)
        if self.grouped_codebook is not None and use_compressed:
            ax.plot(self.grouped_codebook, np.zeros_like(self.grouped_codebook), "*", color="red", label="Cluster centroids")
        ax.legend(loc="upper right")
        return fig

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "activation", "n_cells", "n_states", "n_inputs", "n_input_cells", "n_output_cells"
        ]})
        super_attrs.update({k: getattr(self, k) for k in [
            "revert", "output_directions"
        ] if getattr(self, k)})
        return super_attrs

    def graph_qrec_label(self, qrec):
        label = super().graph_qrec_label(qrec)
        if qrec.cache.get("sameinstate_scale"):
            label.append("QrecT: Same InState Scale")
        if not qrec.cache.get("per_channel_quant"):
            label.append("QrecT: Per Layer Quantization")
        return label

    def graph_label(self):
        return super().graph_label() + [f'Cells {self.n_cells} States {self.n_states} Batches {self.n_batches}', f'Output H state: {self.output_h_state}']

    @property
    def graph_anon_label(self):
        return ["Filt"]

    def details_collector(self, stats, stat, details):
        for k in filter(lambda x: x.startswith('range_'), details):
            collect_stat(stat, k, details[k])

    def get_parameter_size(self):
        return 0

    def get_name_indexes(self):
        return {name: idx for idx, name in enumerate(self.INPUT_NAMES)}

    def get_param_node(self, G: "NNGraph", name):
        idx = self.INPUT_NAMES.index(name)
        return next([edge.from_node for edge in G.in_edges(
            self.name) if edge.to_idx == idx], None)

    def get_param(self, G, name):
        const_node = self.get_param_node(G, name)
        assert isinstance(
            const_node, ConstantInputNode), "parameter is not a constant"
        return const_node.value if const_node else None

    def get_params(self, G, names):
        idxes = [idx for idx, input_name
                 in enumerate(self.INPUT_NAMES)
                 if input_name in names]
        return {self.INPUT_NAMES[edge.to_idx]: edge.from_node.value
                for edge in G.in_edges(self.name) if edge.to_idx in idxes}

    def get_param_nodes(self, G, names):
        idxes = [idx for idx, input_name
                 in enumerate(self.INPUT_NAMES)
                 if input_name in names]
        return {self.INPUT_NAMES[edge.to_idx]: edge.from_node
                for edge in G.in_edges(self.name) if edge.to_idx in idxes}

    def set_param(self, G, name, value):
        const_node = self.get_param_node(G, name)
        assert isinstance(
            const_node, ConstantInputNode), "parameter is not a constant"
        const_node.value = value

    def get_output_size(self, in_dims, **kwargs):
        if self.output_directions:
            if self.n_batches > 1:
                out_dims = [Dim.unnamed([1, self.n_output_cells, self.n_batches, self.n_states])]
            else:
                out_dims = [Dim.unnamed([1, self.n_output_cells, self.n_states])]
        else:
            if self.n_batches > 1:
                out_dims = [Dim.unnamed([self.n_output_cells, self.n_batches, self.n_states])]
            else:
                out_dims = [Dim.unnamed([self.n_output_cells, self.n_states])]
        if self.output_h_state:
            if self.n_batches > 1:
                out_dims.append(Dim.unnamed([1, self.n_batches, self.n_states]))
            else:
                out_dims.append(Dim.unnamed([1, self.n_states]))
        return out_dims

    def set_states_as_inputs(self, G):
        """Set states of the RNN node as inputs of the graph.

            Args:
                G (NNGraph):
                    Graph which the node belongs to
        """
        constant_input_nodes = {self.INPUT_NAMES[edge.to_idx]: edge.from_node
                       for edge in G.in_edges(self.name)
                       if isinstance(edge.from_node, ConstantInputNode)}
        state_node_names = [
            name for name in self.INPUT_NAMES if "state" in name]
        for state_node_name in state_node_names:
            if state_node_name not in constant_input_nodes:
                # probably the state is already an input so go on
                continue
            state_node = constant_input_nodes[state_node_name]
            state_node_idx = self.INPUT_NAMES.index(state_node_name)
            step_idx = state_node.step_idx
            if G.quantization and G.quantization.get(self.name):
                copy_q = G.quantization[state_node.name]
            G.remove(state_node)
            state_node = G.add_input(name=state_node_name+"_"+self.name,
                                     dim=Dim(list(state_node.value.shape)))
            state_node.step_idx = step_idx
            G.add_edge(NNEdge(state_node, self, to_idx=state_node_idx))
            if G.quantization and G.quantization.get(self.name):
                G.quantization[state_node.name] = copy_q

        G.add_dimensions()
        self.rnn_states_as_inputs = True

    def set_h_state_as_output(self, G):
        """Set h state of the RNN node as output of the graph.

            Args:
                G (NNGraph):
                    Graph which the node belongs to
        """
        input_nodes = {self.INPUT_NAMES[edge.to_idx]: edge.from_node
                       for edge in G.in_edges(self.name)
                       if isinstance(edge.from_node, ConstantInputNode)}
        output_h_state = G.add_output()
        rnn_qrec = G.quantization and G.quantization.get(self.name)
        if rnn_qrec:
            if "h_state" in self.INPUT_NAMES:
                h_state_idx = self.INPUT_NAMES.index('h_state')
            elif "i_state" in self.INPUT_NAMES:
                h_state_idx = self.INPUT_NAMES.index('i_state')
            else:
                raise ValueError(f"neither 'h_state' or 'i_state' present in {self.name}")
            state_qrec = G.quantization[input_nodes[h_state_idx].name]
            in_q = rnn_qrec.in_qs[h_state_idx]
            rnn_qrec.out_qs.append(state_qrec.out_qs[0])
            # h_state_q = QRec.scaled(in_qs=[in_q], out_qs=[in_q])
            G.quantization[output_h_state.name] = state_qrec

        G.add_edge(NNEdge(self, output_h_state, from_idx=1))
        self.output_h_state = True
        G.add_dimensions()

    @property
    def output_h_state(self):
        if hasattr(self.at_options, 'output_h_state'):
            return self.at_options.output_h_state == 1
        return False

    @output_h_state.setter
    def output_h_state(self, val):
        self.at_options.output_h_state = 1 if val else 0

    @property
    def grouped_codebook(self):
        return self._grouped_codebook

    @grouped_codebook.setter
    def grouped_codebook(self, val):
        self._grouped_codebook = val

    @property
    def can_equalize(self):
        return False

    @property
    def hard_act(self):
        if hasattr(self.at_options, 'rnn_use_hardact'):
            return self.at_options.rnn_use_hardact == 1
        return False

    @hard_act.setter
    def hard_act(self, val):
        self.at_options.rnn_use_hardact = 1 if val else 0

    @property
    def rnn_same_inout_scale(self):
        if hasattr(self.at_options, 'rnn_same_inout_scale'):
            return self.at_options.rnn_same_inout_scale == 1
        return False

    @rnn_same_inout_scale.setter
    def rnn_same_inout_scale(self, val):
        self.at_options.rnn_same_inout_scale = 1 if val else 0

    @property
    def rnn_states_as_inputs(self):
        if hasattr(self.at_options, 'rnn_states_as_inputs'):
            return self.at_options.rnn_states_as_inputs == 1
        return False

    @rnn_states_as_inputs.setter
    def rnn_states_as_inputs(self, val):
        self.at_options.rnn_states_as_inputs = 1 if val else 0

    def compute_load(self):
        return self.in_dims[0].size() * 2

    def __str__(self):
        return "{}{} {}".format(
            ("Reversed " if self.revert else ""),
            self.activation,
            self.at_options
        )

RNN_INPUT_NAMES = [
    "input",
    "i_2_i_w",
    "r_2_i_w",
    "i_b",
    "i_state",
]


@cls_op_name('rnn')
@nargs(RNN_INPUT_NAMES)
class RNNNode(RNNNodeBase):

    INPUT_NAMES = RNN_INPUT_NAMES
    WEIGHTS_NAMES = INPUT_NAMES[1:3]

    STATE_PARAMETERS = ["i_state"]

    def get_parameter_size(self):
        return 0 # ((self.n_inputs + self.n_states) * (self.n_inputs + 1)) + self.n_states

GRU_INPUT_NAMES = [
    "input",
    "w_2_z_w",
    "w_2_r_w",
    "w_2_h_w",
    "r_2_z_w",
    "r_2_r_w",
    "r_2_h_w",
    "z_b",
    "r_b",
    "w_h_b",
    "r_h_b",
    "h_state",
]

@cls_op_name('gru')
@nargs(GRU_INPUT_NAMES)
class GRUNode(RNNNodeBase):

    INPUT_NAMES = GRU_INPUT_NAMES
    WEIGHTS_NAMES = INPUT_NAMES[1:7]

    STATE_PARAMETERS = ["h_state"]

    def __init__(self, *args, linear_before_reset=False, activation_zr=None, **kwargs) -> None:
        super(GRUNode, self).__init__(*args, **kwargs)
        self.activation_zr = "sigmoid" if activation_zr is None else activation_zr
        # self.at_options.valid_options['LINEAR_BEFORE_RESET'] = int
        self.linear_before_reset = linear_before_reset

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "activation_zr", "linear_before_reset"
        ] if getattr(self, k)})
        return super_attrs

    # @property
    # def linear_before_reset(self):
    #     if hasattr(self.at_options, 'linear_before_reset'):
    #         return self.at_options.linear_before_reset == 1
    #     return False

    # @linear_before_reset.setter
    # def linear_before_reset(self, val):
    #     self.at_options.linear_before_reset = 1 if val else 0

    def compute_load(self):
        in_dim = self.in_dims[0].shape[-1]
        state_dim = self.in_dims[GRU_INPUT_NAMES.index("h_state")].shape[-1]
        return 3 * (self.n_batches * self.n_input_cells * (in_dim * state_dim + state_dim) + self.n_cells * (state_dim * state_dim + state_dim))

    def get_parameter_size(self):
        return 0 # 3 * ((self.n_inputs + self.n_states) * (self.n_inputs + 1)) + self.n_states

    def __str__(self):
        return "{}{} {} {}{}".format(
            ("Reversed " if self.revert else ""),
            self.activation,
            self.activation_zr,
            "linear before reset " if self.linear_before_reset else "",
            self.at_options
        )
