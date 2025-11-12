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
from nntool.quantization.new_qrec import QRec

from nntool.graph.dim import Dim
from nntool.graph.types.base import NNEdge, cls_op_name, nargs


from .rnn import RNNNodeBase

LOG = logging.getLogger(__name__)

INPUT_NAMES = [
    "input",
    "i_2_i_w",
    "i_2_f_w",
    "i_2_c_w",
    "i_2_o_w",
    "r_2_i_w",
    "r_2_f_w",
    "r_2_c_w",
    "r_2_o_w",
    "c_2_i_w",
    "c_2_f_w",
    "c_2_o_w",
    "i_b",
    "f_b",
    "c_b",
    "o_b",
    "proj_w",
    "proj_b",
    "i_state",
    "c_state",
    "i_norm",
    "f_norm",
    "c_norm",
    "o_norm"
]

@cls_op_name('lstm')
@nargs(INPUT_NAMES)
class LSTMNode(RNNNodeBase):

    INPUT_NAMES = INPUT_NAMES
    WEIGHTS_NAMES = INPUT_NAMES[1:9]

    STATE_PARAMETERS = ["i_state", "c_state"]

    def __init__(self, name, *args, cell_clip=0.0, proj_clip=0.0, **kwargs):
        super(LSTMNode, self).__init__(name, *args, **kwargs)
        self.cell_clip = cell_clip
        self.proj_clip = proj_clip
        self.at_options.valid_options['LSTM_OUTPUT_C_STATE'] = int
        self.at_options.valid_options['OUTPUT_C_STATE'] = int

    def __call__(self, *args, num_outputs=1, always_return_array=False, **kwargs):
        return super().__call__(
            *args,
            num_outputs=num_outputs + 1 if self.output_c_state else num_outputs,
            always_return_array=always_return_array,
            **kwargs)

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "cell_clip", "proj_clip"
        ] if getattr(self, k)})
        return super_attrs

    def set_c_state_as_output(self, G):
        """Set c state of the LSTM node as output of the graph.

            Args:
                G (NNGraph):
                    Graph which the node belongs to
        """
        if self.output_c_state:
            return
        output_c_state = G.add_output()
        lstm_qrec = G.quantization and G.quantization.get(self.name)
        if lstm_qrec:
            c_state_idx = self.INPUT_NAMES.index('c_state')
            in_q = lstm_qrec.in_qs[c_state_idx]
            lstm_qrec.out_qs.append(in_q)
            c_state_q = QRec.scaled(in_qs=[in_q], out_qs=[in_q])
            G.quantization[output_c_state.name] = c_state_q

        G.add_edge(NNEdge(self, output_c_state, from_idx=1 if not self.output_h_state else 2))
        self.output_c_state = True
        G.add_dimensions()

    @property
    def output_c_state(self):
        if hasattr(self.at_options, 'output_c_state'):
            return self.at_options.output_c_state == 1
        return False

    @output_c_state.setter
    def output_c_state(self, val):
        self.at_options.output_c_state = 1 if val else 0

    def get_output_size(self, in_dims, **kwargs):
        output_dims = super(LSTMNode, self).get_output_size(in_dims)
        if self.output_c_state:
            if self.n_batches > 1:
                output_dims.append(Dim.unnamed([1, self.n_batches, self.n_states]))
            else:
                output_dims.append(Dim.unnamed([1, self.n_states]))
        return output_dims

    def __str__(self):
        return "Number of cells: {}/{}, {} Cell {} Prj {} {} {}".format(
            self.n_input_cells, self.n_cells,
            ("Reversed " if self.revert else ""),
            self.cell_clip,
            self.proj_clip,
            self.activation,
            self.at_options
        )

    def compute_load(self):
        in_dim = self.in_dims[self.INPUT_NAMES.index("input")].shape[-1]
        state_dim = self.in_dims[self.INPUT_NAMES.index("i_state")].shape[-1]
        return 4 * (self.n_batches * self.n_input_cells * (in_dim * state_dim + state_dim) + self.n_cells * (state_dim * state_dim + state_dim))

    def graph_label(self):
        return super().graph_label() + [f'Output C state: {self.output_c_state}']
