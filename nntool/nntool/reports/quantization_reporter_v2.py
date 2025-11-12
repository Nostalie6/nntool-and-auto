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

from nntool.graph.types import ConstantInputNode
from nntool.graph.types.fusions import FusionNodeBase
from nntool.utils.tabular import Tabular, TabularColumn
from nntool.utils.stats_funcs import qsnr

DEFAULT_ACC_BITS = 32


class QuantizationReporterV2():
    def __init__(self, step=None):
        self._step = step

    def emit_qs(self, qtypes, limit=True):
        if qtypes is None:
            return "N/A"
        if limit and len(qtypes) > 10:
            qtypes = qtypes[0:10]
            extra = " ..."
        else:
            extra = ""
        return (",".join([str(qtype) for qtype in qtypes])) + extra

    def emit_q_chan(self, qtype, chan):
        return qtype.str_by_chan(chan)

    def emit_ktype(self, qrecs):
        ktype = qrecs[0].ktype
        for qr in qrecs:
            if qr:
                ktype += " NE16 Im2Col" if qr.cache.get('ne16_im2col') else (" NE16" if qr.cache.get('ne16') else "")
        return ktype

    def report(self, G, quantization, nodes=None, step_start=None, step_stop=None):
        if nodes is None:
            nodes = G.nodes()
        nodes = sorted(nodes, key=lambda x: x.step_idx)
        if step_stop:
            nodes = nodes[:step_stop]
        if step_start:
            nodes = nodes[step_start:]
        table = Tabular()
        table.add_row([
            TabularColumn("Step"),
            TabularColumn("Name"),
            TabularColumn("Type"),
            TabularColumn("In"),
            TabularColumn("Out"),
            TabularColumn("QSNR for Constants"),
            TabularColumn("Min"),
            TabularColumn("Max"),
            TabularColumn("Std"),
            TabularColumn("Mean"),
        ])

        # TODO - Fix report for weights_q
        single = nodes[0].step_idx == nodes[-1].step_idx
        for node in nodes:
            step_idx = node.step_idx
            if node.step_idx < nodes[0].step_idx or node.step_idx > nodes[-1].step_idx:
                continue
            qrec = quantization.get(node.name) if quantization else None
            stat = quantization.stats.get(node.name) if quantization else None

            if qrec:
                qrecs = [qrec]
                if isinstance(node, FusionNodeBase):
                    qrecs += [G.quantization.get((node.name, n.name)) for n in node.contained_nodes()]
                ktype = self.emit_ktype(qrecs)
                if isinstance(node, ConstantInputNode):
                    ktype += (f" (COMPRESSED to {node.compressed_value.bits}bits with {node.compressed_value.clustering_algo})" if node.is_compressed else "")
            else:
                ktype = "IEEE32"

            row = [
                f"{step_idx}",
                node.name,
                ktype
            ]
            if qrec:
                if isinstance(node, ConstantInputNode):
                    row += [
                        "",
                        self.emit_qs(qrec.out_qs, limit=self._step is None),
                        f"{qsnr(qrec.out_qs[0].dequantize(node.value_as(qrec.out_qs[0])), node.dqvalue)}",
                    ]
                else:
                    row += [
                        self.emit_qs(qrec.in_qs, limit=self._step is None),
                        self.emit_qs(qrec.out_qs, limit=self._step is None),
                        ""
                    ]
            else:
                row += [
                    "None",
                    "None",
                    ""
                ]

            if isinstance(node, ConstantInputNode):
                row += [
                    f"{node.dqvalue.min():.4f}",
                    f"{node.dqvalue.max():.4f}",
                    f"{node.dqvalue.std():.4f}",
                    f"{node.dqvalue.mean():.4f}",
                ]
            elif stat:
                for k in ["min", "max", "std", "mean"]:
                    new_entry = [f"{float(s[k]):.4f}" if s[k] is not None else "None" for s in stat["range_out"] if k in s]
                    if new_entry:
                        row.append(", ".join(new_entry))
                    else:
                        row.append("")
            else:
                row += ["", "", "", ""]
            table.add_row(row)

            if qrec:
                if single and (isinstance(node, ConstantInputNode) and len(qrec.out_qs[0].scale) > 1):
                    qt = qrec.out_qs[0]
                    wnode = node
                    qvals = qt.dequantize(wnode.value_as(qt))
                    dqvals = wnode.dqvalue
                    for chan in range(len(qt.scale)):
                        qv = qvals.take(indices=chan, axis=qt.quantized_dimension)
                        dqv = dqvals.take(indices=chan, axis=qt.quantized_dimension)
                        row = [
                            f"Ch: {chan}", "", "", "",
                            self.emit_q_chan(qt, chan),
                            f"{qsnr(dqv, qv)}",
                            f"{dqv.min():.4f} [q: {qv.min():.4f}]",
                            f"{dqv.max():.4f} [q: {qv.max():.4f}]",
                            f"{dqv.std():.4f} [q: {qv.std():.4f}]",
                            f"{dqv.mean():.4f} [q: {qv.mean():.4f}]",
                        ]
                        table.add_row(row)

        return table
