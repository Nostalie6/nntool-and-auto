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

import logging
from collections import Counter
from collections.abc import MutableSet as MutableSetABC
from collections.abc import Sequence as SequenceABC
from copy import deepcopy
from dataclasses import dataclass
from functools import cmp_to_key, partial
from itertools import groupby
from operator import attrgetter, itemgetter
from typing import (TYPE_CHECKING, Any, Generator, Iterable, Mapping,
                    MutableMapping, Optional, Sequence, Set,
                    Tuple, TypeVar, Union)

from nntool.expressions.symbolic.symbol import Variable
from nntool.graph.matches.matchers.duplicate_operations import \
    MatchDuplicateOperations
from nntool.graph.matches.matchers.insert_copies import MatchInsertCopies
from nntool.graph.matches.matchers.remove_copies import MatchRemoveCopies
from nntool.graph.types import FusionNodeBase, NNEdge, NNNodeBase, QuantizeNode
from nntool.graph.types.base import InsensitiveToQuantizationMixin
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.graph.types.expression_fusion import ExpressionFusionNode
from nntool.graph.types.fusions import FusionInputNode, FusionOutputNode
from nntool.graph.types.input_output import InputNode, OutputNode
from nntool.graph.types.tensor_shape import ConcatNode, SplitNode
from nntool.quantization.handlers_helpers import (get_quantization_handlers,
                                                  match_handler)
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.quantization_set import QuantizationSet
from nntool.quantization.quantizer.qrec_to_stats import set_stats
from nntool.quantization.quantizer.quantizer_utils import get_most_precise
from nntool.quantization.quantizer_options import SCHEME_NAME_MAPPINGS
from nntool.quantization.quantizers.quantize import HandleQuantize
from nntool.quantization.range_provider import RangesMissingError, StatsRangeProvider
from nntool.quantization.unified_quantization_handler import \
    QuantizionHandlerBase
from nntool.quantization.verify_quantization import verify_quantization
from nntool.utils.graph import GraphView
from nntool.utils.transactional_dict import TransactionalDict

if TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph

LOG = logging.getLogger('nntool.' + __name__)


class IncompleteQuantizationException(Exception):
    pass


class InternalQuantizerError(Exception):
    pass


class CantContinueException(Exception):
    pass


class MissingStatsError(Exception):
    pass


def qs_to_str(qtype_list: Optional[Sequence[Optional[QType]]]):
    if qtype_list:
        return f'[{",".join([str(in_q) for in_q in qtype_list])}]'
    return "None"


@dataclass
class Visit:
    edge: NNEdge
    direction: str
    qtype: QType
    fusion: FusionNodeBase = None

    @property
    def edge_dir(self):
        return (self.edge, self.direction)


V = TypeVar("V")


class OrderedSet(MutableSetABC[V]):
    def __init__(self, init: Sequence[V] = None) -> None:
        self._set_order = []
        self._set_contents = set()
        if init:
            for elem in init:
                self.add(elem)

    def add(self, value: V):
        if value not in self._set_contents:
            self._set_order.append(value)
            self._set_contents.add(value)

    def discard(self, value: V):
        if value in self._set_contents:
            self._set_order.remove(value)
            self._set_contents.discard(value)

    def __contains__(self, x: V) -> bool:
        return self._set_contents.__contains__(x)

    def __iter__(self):
        return iter(self._set_order)

    def __len__(self):
        return len(self._set_contents)

    def __repr__(self):
        return f"OrderedSet({repr(self._set_order)})"


class VisitSequence(SequenceABC):
    def __init__(self, init: Iterable[Visit] = None, direction="down") -> None:
        super().__init__()
        self._direction = direction
        self._col = []
        if init:
            self.add_visits(init)

    def __getitem__(self, key: int) -> Visit:
        return self._col[key]  # @IgnoreException

    def __len__(self) -> int:
        return len(self._col)

    @staticmethod
    def _visit_key(value: Visit):
        visit_node = value.edge.to_node if value.direction == "down" else value.edge.from_node
        return visit_node.step_idx * 10 + 1 if value.direction == "up" else 0

    def add_visit(self, value: Visit, from_idx=0) -> None:
        this_visit_node = value.edge.to_node if value.direction == "down" else value.edge.from_node
        for idx, other in enumerate(self._col[from_idx:]):
            visit_node = other.edge.to_node if other.direction == "down" else other.edge.from_node
            if visit_node.step_idx < this_visit_node.step_idx:
                continue
            if visit_node == this_visit_node:
                if value.direction == other.direction:
                    pos = idx+from_idx
                    self._col[pos] = value
                elif value.direction == "down":
                    pos = idx+from_idx
                    self._col.insert(pos, value)
                else:
                    pos = idx+from_idx + 1
                    self._col.insert(pos, value)
            else:
                pos = idx+from_idx
                self._col.insert(pos, value)
            return pos

        pos = len(self._col)
        self._col.append(value)
        return pos

    def add_visits(self, values: Sequence[Visit]) -> None:
        values = sorted(values, key=VisitSequence._visit_key)
        from_idx = 0
        for val in values:
            from_idx = self.add_visit(val, from_idx=from_idx)

    def pop(self) -> Visit:
        return self._col.pop(0 if self._direction == "down" else -1)

    def __str__(self) -> str:
        return "\n".join(str(elem) for elem in self)

# generator to yield the quantiztion conflicts in the graph


def get_qrec(qset: QuantizationSet, extra: Mapping[NNNodeBase, QRec], node: NNNodeBase):
    if extra and node in extra:
        return extra[node]
    try:
        return qset[node.name]
    except KeyError as ex:
        raise InternalQuantizerError from ex


def _yield_conflicts(G: "NNGraph", qset: QuantizationSet, node: NNNodeBase,
                     extra: Mapping[NNNodeBase, QRec] = None):
    qrec = get_qrec(qset, extra, node)
    if not qrec:
        raise InternalQuantizerError(f"{node.name} has no quantization record")
    if qrec.in_qs is None or qrec.out_qs is None:
        raise InternalQuantizerError(
            f"{node.name} has a quantization record but in_qs and/or out_qs are not set")
    if isinstance(node, OutputNode):
        return
    # traverse all edges out
    out_edge_groups = G.indexed_out_edges(node.name)
    if len(out_edge_groups) != len(qrec.out_qs):
        raise InternalQuantizerError(f"{node.name} number of out edge groups {len(out_edge_groups)} "
                                     f"does not match number of out_qs {len(qrec.out_qs)}")

    for from_idx, edge_group in enumerate(out_edge_groups):
        in_qtype = qrec.out_qs[from_idx]
        if not edge_group:
            continue
        if not in_qtype:
            raise InternalQuantizerError(
                f"{node.name} has no quantization set on out edge {from_idx}")
        out_qtypes = [
            get_qrec(qset, extra, edge.to_node).in_qs[edge.to_idx] for edge in edge_group]
        out_qtypes_set = set(out_qtypes)
        # check that all qtypes on the in_edges connected to this output are the same
        # If they are no conflict
        if len(out_qtypes_set) == 1 and out_qtypes[0] == in_qtype:
            continue
        out_qtypes_set = set()
        # filter the out qtypes to yield just the conflicting ones one by one
        for group_idx, out_qtype in enumerate(out_qtypes):
            if out_qtype in out_qtypes_set or out_qtype == in_qtype:
                continue
            out_qtypes_set.add(out_qtype)
            to_pairs = tuple(edge_group[i] for i in range(group_idx, len(
                edge_group)) if out_qtypes[i] == out_qtype)
            yield (
                ((node, from_idx), in_qtype),  # the from pair and qtype
                (
                    # the list of to pairs - filter all the input edges that have this qtype
                    to_pairs,
                    # the common to_qtype
                    out_qtype
                ))


def debug_log(msg, node=None, direction=None, node_limit=None, direction_limit=None):
    if node_limit is not None and (node.name if node else node) not in node_limit:
        return
    if direction_limit is not None and direction not in direction_limit:
        return
    LOG.info(msg)


def debug_print(msg, node=None, direction=None, node_limit=None, direction_limit=None):
    if node_limit is not None and (node.name if node else node) not in node_limit:
        return
    if direction_limit is not None and direction not in direction_limit:
        return
    print(msg)


def debug_pass(msg, node=None, direction=None):
    pass


class QuantizerV3():
    def __init__(self,
                 G: "NNGraph",
                 stats: Mapping[Union[str, Tuple[str, str]], Mapping] = None,
                 graph_options: Mapping[str, Any] = None,
                 node_options: Mapping[str, Mapping[str, Any]] = None,
                 qset: QuantizationSet = None,
                 enable_expression_expansion=True,
                 trace: str = None,
                 node_limit: Sequence[str] = None,
                 direction_limit: Sequence[str] = None) -> None:
        self._G = G
        if not graph_options.get('scheme'):
            graph_options['scheme'] = ['SQ8']
        self._graph_options = graph_options or {}
        self._node_options = node_options or {}
        self._stats = stats or {}
        self._handlers = get_quantization_handlers()
        self._elimination_mode = False
        if qset:
            self._qset = qset
            self._wrapped_stats = StatsRangeProvider(
                self._G,
                self._qset,
                self._stats,
                self._graph_options,
                self._node_options)
        else:
            self._qset = None
            self._wrapped_stats = None
        self._sorted_cache = {}
        self._graph_update = {}
        self._enable_expression_expansion = enable_expression_expansion
        if trace == "log":
            self.debug = staticmethod(
                partial(debug_log, node_limit=node_limit, direction_limit=direction_limit))
        elif trace == "print":
            self.debug = staticmethod(
                partial(debug_print, node_limit=node_limit, direction_limit=direction_limit))
        else:
            self.debug = staticmethod(debug_pass)

    @staticmethod
    def validate_schemes(schemes):
        if isinstance(schemes, str):
            schemes = [schemes]
        for idx, scheme in enumerate(schemes):
            if scheme.upper() in SCHEME_NAME_MAPPINGS.values():
                schemes[idx] = scheme.upper()
            else:
                scheme = scheme.lower()
                if scheme not in SCHEME_NAME_MAPPINGS:
                    raise ValueError(f'invalid scheme name {scheme}')
                schemes[idx] = SCHEME_NAME_MAPPINGS[scheme.lower()]
        return schemes

    @staticmethod
    def from_graph(G: "NNGraph", stats=None, graph_options=None,
                   node_options=None, read_existing_options=True,
                   enable_expression_expansion=True,
                   trace: str = None,
                   node_limit: Sequence[str] = None,
                   direction_limit: Sequence[str] = None):
        if G.quantization and read_existing_options:
            return QuantizerV3.from_quantized_graph(G, stats=stats, graph_options=graph_options,
                                                    node_options=node_options, trace=trace,
                                                    node_limit=node_limit, direction_limit=direction_limit)
        return QuantizerV3(G, stats=stats, graph_options=graph_options, node_options=node_options,
                           enable_expression_expansion=enable_expression_expansion,
                           trace=trace, node_limit=node_limit, direction_limit=direction_limit)

    @staticmethod
    def from_quantized_graph(G: "NNGraph", stats=None, graph_options=None, node_options=None,
                             enable_expression_expansion=True,
                             trace: str = None,
                             node_limit: Sequence[str] = None,
                             direction_limit: Sequence[str] = None):
        if not G.quantization:
            raise ValueError('expecting quantized graph')
        new_graph_options = G.quantization.graph_options or {}
        new_node_options = G.quantization.node_options or {}
        if graph_options is not None:
            new_graph_options.update(graph_options)
        if node_options is not None:
            for nid, options in node_options.items():
                new_node_options.setdefault(nid, {}).update(options)
        if stats is None:
            stats = G.quantization.stats

        stats, new_graph_options, new_node_options = set_stats(
            G,
            current_stats=stats,
            current_graph_options=new_graph_options,
            current_node_options=new_node_options)

        return QuantizerV3(G, stats, new_graph_options, new_node_options, qset=G.quantization,
                           enable_expression_expansion=enable_expression_expansion,
                           trace=trace, node_limit=node_limit, direction_limit=direction_limit)

    def get_options(self,
                    node: NNNodeBase,
                    fusion: FusionNodeBase = None,
                    handler: QuantizionHandlerBase = None):

        nid = (fusion.name, node.name) if fusion else node.name
        if handler is not None:
            opts = handler.get_default_options()
            opts.update({k: v for k, v in self._graph_options.items()
                         if k in opts if v is not None})
        else:
            opts = self._graph_options.copy()

        # options set of fusion container propagate to inner nodes
        if fusion:
            node_options = self._node_options.get(fusion.name, {})
            opts.update({k: v for k, v in node_options.items()
                        if (handler is None or k in opts) and (v is not None)})
        node_options = self._node_options.get(nid, {})
        opts.update(node_options)

        opts['set_on_node'] = list(node_options.keys())
        return opts

    @staticmethod
    def set_qtypes(
            cur_g: GraphView,
            qtypes: MutableMapping[Tuple[NNNodeBase, int], QType],
            node: NNNodeBase,
            qrec: QRec):
        for idx, bundle in enumerate(cur_g.indexed_out_edges(node)):
            for edge in bundle:
                qtypes[edge.to_pair] = qrec.out_qs[idx]

    def get_sorted_fusion_in_outs(
            self,
            node: FusionNodeBase) -> Tuple[
                Sequence[FusionInputNode],
                Sequence[FusionOutputNode]]:
        sorted_nodes = self._sorted_cache.get(node)
        if not sorted_nodes:
            sorted_in_nodes = sorted(node.subgraph.nodes(
                node_classes=FusionInputNode), key=attrgetter('idx'))
            sorted_out_nodes = sorted(node.subgraph.nodes(
                node_classes=FusionOutputNode), key=attrgetter('idx'))
            sorted_nodes = self._sorted_cache[node] = (
                sorted_in_nodes, sorted_out_nodes)
        return sorted_nodes

    def get_qrec(
            self,
            curgraph: GraphView,
            node: NNNodeBase,
            in_qs,
            out_qs,
            backwards,
            direction="down",
            fusion=None,
            fusion_parent=False,
            **kwargs):

        if fusion and isinstance(node, (FusionInputNode, FusionOutputNode)):
            if direction == "down":
                return QRec(in_qs=[in_qs[0]], out_qs=[in_qs[0]], ktype="*")
            return QRec(in_qs=[out_qs[0]], out_qs=[out_qs[0]], ktype="*")

        kwargs.update({
            "G": self._G,
            "opts": self.get_options(node, fusion=fusion),
            "all_stats": self._wrapped_stats,
            "fusion": fusion,
            "cur_G": curgraph,
            "graph_update": self._graph_update,
            "backwards": backwards,
            'v3_quant': True
        })

        if fusion_parent:
            kwargs['out_qs'] = out_qs
        else:
            kwargs['force_out_qs'] = out_qs

        scheme_priority = kwargs['opts']['scheme']
        if isinstance(scheme_priority, str):
            scheme_priority = [scheme_priority]
        set_in_qs = in_qs
        set_out_qs = out_qs
        tried = []
        if direction == "down":
            relax_order = ["out", "in"]
        else:
            relax_order = ["in", "out"]

        while True:
            # select a handler
            handler = match_handler(curgraph, self._handlers, node, scheme_priority, kwargs.get('opts'),
                                    in_qs_constraint=set_in_qs, out_qs_constraint=set_out_qs, **kwargs)
            while True:
                if handler is None:
                    # if no handler found relax constraints
                    while relax_order:
                        relax = relax_order.pop(0)
                        if relax == "out" and set_out_qs:
                            del kwargs['out_qs' if fusion_parent else 'force_out_qs']
                            set_out_qs = None
                            break
                        elif relax == "in" and set_in_qs:
                            set_in_qs = None
                            break
                    else:
                        raise CantContinueException(
                            f'unable to find quantizer for {node.name}:{node.op_name}, '
                            f'in_qs: {qs_to_str(in_qs)}, out_qs: {qs_to_str(out_qs)}, '
                            f'set_in_qs: {qs_to_str(set_in_qs)}, set_out_qs: {qs_to_str(set_out_qs)}, '
                            f'schemes {scheme_priority}, '
                            f'tried: {",".join(tried) if tried else "nothing"}, '
                            f'{direction}')
                    break
                else:
                    # try handler
                    kwargs['opts'] = self.get_options(
                        node, fusion=fusion, handler=handler)
                    tried.append(
                        f"{handler.__class__.__name__} {repr(kwargs['opts'])}")
                    node_stats = self._wrapped_stats.get(
                        (fusion.name, node.name) if fusion else node.name)
                    if node_stats is None and handler.NEEDS_STATS:
                        raise MissingStatsError(f'handler {handler.__class__.__name__} for node: '
                                                f'{node.name} requires activation stats to be present')
                    if set_in_qs is None:  # use default input quantization
                        use_in_qs = ([] if isinstance(node, (InputNode, ConstantInputNode))
                                    else handler.get_in_qs_from_stats(node, node_stats, in_qs, **kwargs))

                    else:
                        use_in_qs = set_in_qs
                    qrec = handler.quantize(
                        node, use_in_qs, stats=node_stats, **kwargs)
                    if not qrec:
                        handler = None
                        continue  # try to relax constaints further
                    return qrec

    def get_qtypes_at_edges(self,
                            qrecs: MutableMapping[Union[str, Tuple[str, str]], QRec],
                            edges: Sequence[NNEdge],
                            forced_outputs: MutableMapping[Tuple[Union[str, Tuple[str, str]], int], QType]):
        res = []
        for edge in edges:
            forced_output = forced_outputs.get(
                (edge.from_node.name, edge.from_idx))
            if forced_output:
                res.append(forced_output)
            else:
                res.append(qrecs[edge.to_node.name].in_qs[edge.to_idx])
        return res

    @staticmethod
    def get_in_qs(
            curgraph: GraphView,
            qrecs: MutableMapping[Union[str, Tuple[str, str]], QRec],
            forced_outputs: MutableMapping[Tuple[Union[str, Tuple[str, str]], int], QType],
            node: NNNodeBase,
            fusion: FusionNodeBase = None) -> Sequence[QType]:

        in_edges = curgraph.indexed_in_edges(node)
        in_qs = [None] * len(in_edges)
        for in_idx, edge in enumerate(in_edges):
            if edge is None:
                in_qs[in_idx] = False
                continue
            nid = (fusion.name, edge.from_node.name) if fusion else edge.from_node.name
            fnid = (nid, edge.from_idx)
            if forced_outputs and fnid in forced_outputs:
                in_qs[in_idx] = forced_outputs[fnid]
            else:
                in_qrec = qrecs.get(nid)
                if in_qrec:
                    in_qs[in_idx] = in_qrec.out_qs[edge.from_idx]
                else:
                    raise IncompleteQuantizationException()
        return in_qs

    def resolve_out_q_conflict(self,
                               node,
                               qtypes,
                               out_idx,
                               fusion):
        stat = self._stats.get(
            (fusion.name, node.name) if fusion else node.name)
        if stat:
            stat = stat.get('range_out', [])
        if stat:
            stat = stat[out_idx]
        return get_most_precise(qtypes, stat)

    def get_out_qs(
            self,
            curgraph: GraphView,
            qrecs: MutableMapping[Union[str, Tuple[str, str]], QRec],
            forced_outputs: MutableMapping[Tuple[Union[str, Tuple[str, str]], int], QType],
            node: NNNodeBase,
            fusion: FusionNodeBase = None) -> Sequence[QType]:
        out_qs = self.get_possible_out_qs(
            curgraph, qrecs, forced_outputs, node, fusion)
        out_qs = [out_q.pop() if len(out_q) == 1 else self.resolve_out_q_conflict(node, out_q, out_idx, fusion)
                  for out_idx, out_q in enumerate(out_qs)]
        return out_qs

    def get_possible_out_qs(
            self,
            curgraph: GraphView,
            qrecs: MutableMapping[Union[str, Tuple[str, str]], QRec],
            forced_outputs: MutableMapping[Tuple[Union[str, Tuple[str, str]], int], QType],
            node: NNNodeBase,
            fusion: FusionNodeBase = None) -> Sequence[QType]:
        out_bundles = curgraph.indexed_out_edges(node)
        out_qs = self.get_possible_out_q(
            qrecs, forced_outputs, node, fusion, out_bundles)
        return out_qs

    @staticmethod
    def get_possible_out_q(
            qrecs: MutableMapping[Union[str, Tuple[str, str]], QRec],
            forced_outputs: MutableMapping[Tuple[Union[str, Tuple[str, str]], int], QType],
            node: NNNodeBase,
            fusion: NNNodeBase,
            out_bundles: Sequence[Sequence[NNEdge]]) -> Sequence[Set[QType]]:
        out_qs = [None] * len(out_bundles)
        node_nid = (fusion.name, node.name) if fusion else node.name
        for out_idx, bundle in enumerate(out_bundles):
            if (node_nid, out_idx) in forced_outputs:
                out_qs[out_idx] = {forced_outputs[node_nid, out_idx]}
            else:
                out_q_set = OrderedSet()
                out_qs[out_idx] = out_q_set
                for edge in bundle:
                    nid = (fusion.name,
                           edge.to_node.name) if fusion else edge.to_node.name
                    qrec = qrecs.get(nid)
                    if qrec:
                        out_q_set.add(qrec.in_qs[edge.to_idx])
            if not out_qs[out_idx]:
                raise IncompleteQuantizationException()
        return out_qs

    @staticmethod
    def get_in_qs_fusion(
            qrecs: MutableMapping[Union[str, Tuple[str, str]], QRec],
            fusion: NNNodeBase,
            sorted_in_nodes: Sequence[NNNodeBase]) -> Sequence[QType]:
        set_in_qs = [OrderedSet(qrecs[(fusion.name, sub_edge.to_node.name)].in_qs[sub_edge.to_idx]
                                for sub_edge in fusion.subgraph.out_edges(fi_node)
                                if (fusion.name, sub_edge.to_node.name) in qrecs)
                     for fi_node in sorted_in_nodes]
        in_qs = [None] * len(set_in_qs)
        for in_idx, in_q in enumerate(set_in_qs):
            if len(in_q) != 1:
                raise CantContinueException(
                    f"visiting fusion {fusion.name} in_q on input {in_idx} has a conflict {in_q}")
            in_qs[in_idx] = in_q.pop()
        return in_qs

    @staticmethod
    def get_out_qs_fusion(
            qrecs: MutableMapping[Union[str, Tuple[str, str]], QRec],
            fusion: NNNodeBase,
            sorted_out_nodes: Sequence[NNNodeBase]) -> Sequence[QType]:
        out_qs = [qrecs[(fusion.name, edge.from_node.name)].out_qs[edge.from_idx]
                  for fo_node in sorted_out_nodes
                  for edge in fusion.subgraph.in_edges(fo_node)]
        return out_qs

    def visit_expression_up(
            self,
            curgraph: GraphView,
            edge: NNEdge,
            qtype: QType,
            qrecs: TransactionalDict[Union[str, Tuple[str, str]], QRec],
            expression_mappings: MutableMapping[NNNodeBase, MutableMapping],
            fusion: FusionNodeBase = None,
            forced_outputs=None) -> VisitSequence:

        # Visit expression node at out edge
        # expressions can always absorb quantization changes so here we add an extra edge on expressions where there is an output conflict
        # These edges are added to the graph at the end of quantizer elimination
        # A mapping is maintained of the new output edges in the qrec cache

        assert fusion is None

        if forced_outputs is None:
            forced_outputs = {}

        node, idx = edge.from_pair
        self.debug(f'start up {node.name}:{idx}', node=node, direction='up')
        cur_qrec = self._qset.get(node.name)

        # qtype priority is new qtype, overridden qtype, qrec qtype
        in_qs = self.get_in_qs(curgraph, qrecs, forced_outputs, node, fusion)
        possible_out_qs = self.get_possible_out_qs(
            curgraph, qrecs, forced_outputs, node, fusion)
        out_qs = [out_q.pop() if out_q else None for out_q in possible_out_qs]

        edge_bundles = curgraph.indexed_out_edges(node)
        # edges in this output
        cur_edges = edge_bundles[idx]

        # store the modified func col in cur_qrec so that it is fresh between up and down
        # elimination passes
        extra = expression_mappings.get(node)
        if not extra:
            func_col = node.func_col
            edge_mappings = None
        else:
            func_col = extra['func_col']
            edge_mappings = extra['edge_mappings']

        if len(cur_edges) > 1:
            # get the current qtypes (all the same although this is not assumed)
            fo_qtypes = self.get_qtypes_at_edges(
                qrecs, cur_edges, forced_outputs)
            fo_qtypes[cur_edges.index(edge)] = qtype

            if len(set(fo_qtypes)) > 1:  # This should only ever be 1 or 2
                out_symbol_name = node.output_symbols[idx]
                # make a copy of the expression since it will be modified
                func_col = deepcopy(func_col)

                # for each original edge mapping stores tuple (old_sym_name, none or new_sym_name, inter_sym_name, qtype, edges)
                if edge_mappings is None:
                    cur_qrec.cache['edge_mappings'] = edge_mappings = [
                        False] * len(edge_bundles)
                else:
                    # remap all the other outputs on the freshly copied function
                    for fo_idx, edge_mapping in enumerate(edge_mappings):
                        if not edge_mapping:
                            continue
                        if edge_mapping[0] == out_symbol_name:
                            continue
                        if edge_mapping[1] is None:
                            # If created the inter symbol always has the name inter_[symname]
                            func_col.move_out_to_inter(
                                node.output_symbols[fo_idx])
                        else:
                            func_col.add_output_from(
                                edge_mapping[1], edge_mapping[2])

                # if mapping was previously set, set all the mapped edges to None to reuse them
                if edge_mappings[idx]:
                    for i in range(len(edge_mappings) - 1, idx, -1):
                        edge_mapping = edge_mappings[i]
                        if edge_mapping[1] is None:
                            break
                        if edge_mapping[0] == edge_mappings[idx][0]:
                            edge_mappings[i] = None

                # create a new intermedia symbol name if necessary (if there is already one it will be returned)
                inter_symbol_name, inter_func = func_col.move_out_to_inter(
                    out_symbol_name)

                # Keep the most common qtype on the existing symbol name
                most_common_qtype = Counter(fo_qtypes).most_common(1)[0][0]
                qtype_map = {
                    most_common_qtype: idx
                }

                # reset/initialise the base mapping for this edge
                edge_mappings[idx] = (
                    out_symbol_name, None, inter_symbol_name, most_common_qtype, [])

                # update the stats on the intermediate symbol
                stat = self._stats.get(node.name)
                if stat:
                    expr_stats = stat['expression']
                    expr_stats[inter_symbol_name] = expr_stats[inter_func.name]

                for fo_qtype, fo_edge in zip(fo_qtypes, cur_edges):
                    if fo_qtype in qtype_map:
                        assigned_idx = qtype_map[fo_qtype]
                        edge_mappings[assigned_idx][4].append(fo_edge)
                    else:
                        try:
                            empty_index = edge_mappings.index(None)
                        except ValueError:
                            empty_index = len(edge_mappings)
                            edge_mappings.append(None)

                        new_out_name = f'{node.name}_out_{empty_index}'
                        func_col.add_output_from(
                            new_out_name, inter_symbol_name)
                        edge_mappings[empty_index] = (out_symbol_name, new_out_name,
                                                      inter_symbol_name, fo_qtype, [fo_edge])
                        qtype_map[fo_qtype] = empty_index

                # remove holes
                for i in range(len(edge_mappings) - 1, -1, -1):
                    if edge_mappings[i] is None:
                        del edge_mappings[i]
                    # reached base mappings hence no more gaps
                    elif not edge_mappings[i] or not edge_mappings[i][1]:
                        break
        else:
            out_qs[idx] = qtype

        out_edge_bundles = curgraph.indexed_out_edges(node)
        if edge_mappings:
            extra = [None] * (len(edge_mappings) - len(out_qs))
            out_qs.extend(extra)
            out_edge_bundles.extend(extra)
            for fo_idx, edge_mapping in enumerate(edge_mappings):
                if not edge_mapping:
                    assert out_qs[fo_idx]
                    continue
                out_qs[fo_idx] = edge_mapping[3]
                out_edge_bundles[fo_idx] = edge_mapping[-1]

        if edge_mappings:
            extra = {
                'func_col': func_col,
                'edge_mappings': edge_mappings
            }
            expression_mappings[node] = extra
        else:
            extra = {}

        try:
            qrecs[node.name] = new_qrec = self.get_qrec(
                fusion.subgraph if fusion else curgraph,
                node,
                in_qs,
                out_qs,
                backwards=True,
                direction="up",
                **extra)
        except CantContinueException as ex:
            raise InternalQuantizerError from ex

        new_qrec.cache.update(extra)

        self.debug(f'set {node.name}:{idx} up {new_qrec}',
                   node=node, direction='up')

        old_out_qs = cur_qrec.out_qs

        to_visit = VisitSequence()
        for old_q_out, new_q_out, out_edges in zip(
                old_out_qs, new_qrec.out_qs, out_edge_bundles):
            if old_q_out and old_q_out == new_q_out:  # old_q_out is None if length is less
                continue
            to_visit.add_visits(
                Visit(out_edge, "down", new_q_out)
                for out_edge in out_edges if out_edge != edge)

        # expression will always absorb so no point looking at inputs
        return to_visit

    def visit_up(
            self,
            curgraph: GraphView,
            edge: NNEdge,
            qtype: QType,
            qrecs: TransactionalDict[Union[str, Tuple[str, str]], QRec],
            expression_mappings: MutableMapping[NNNodeBase, MutableMapping],
            fusion: FusionNodeBase = None,
            forced_outputs=None) -> VisitSequence:

        # Visit node at out edge

        node, idx = edge.from_pair
        if self._enable_expression_expansion and isinstance(node, ExpressionFusionNode) and not fusion:
            return self.visit_expression_up(
                curgraph, edge, qtype, qrecs, expression_mappings,
                fusion=fusion, forced_outputs=forced_outputs)
        self.debug(f'start up {node.name}:{idx}', node=node, direction='up')
        nid = (fusion.name, node.name) if fusion else node.name
        cur_qrec = qrecs[nid]

        # qtype priority is new qtype, overridden qtype, qrec qtype
        in_qs = self.get_in_qs(curgraph, qrecs, forced_outputs, node, fusion)
        out_qs = self.get_out_qs(curgraph, qrecs, forced_outputs, node, fusion)
        out_qs[idx] = qtype

        qrecs.checkpoint()

        fusion_parent = isinstance(
            node, FusionNodeBase) and node.quantize_internals
        if fusion_parent:
            # visit internal up then visit parent
            self.debug(f'enter fusion up {node.name}',
                       node=node, direction='up')
            to_visit = VisitSequence()
            sorted_in_nodes, sorted_out_nodes = self.get_sorted_fusion_in_outs(
                node)

            # Only need to visit the node that is on the output that we are moving up on
            out_node = sorted_out_nodes[idx]
            sub_edge = node.subgraph.in_edges(out_node)[0]
            # Set the qrec on the FusionOutputNode that we want to change
            qrecs[(node.name, out_node.name)] = QRec(
                in_qs=[out_qs[out_node.idx]],
                out_qs=[out_qs[out_node.idx]],
                ktype="*")
            to_visit.add_visit(
                Visit(sub_edge, "up", out_qs[out_node.idx], fusion=node))

            try:
                self.visit(to_visit, qrecs,
                           expression_mappings, forced_outputs)
                out_qs = self.get_out_qs_fusion(qrecs, node, sorted_out_nodes)
                if qtype != out_qs[idx]:
                    raise CantContinueException(
                        f"visiting fusion {node.name} outq {qtype} did not match {out_qs[idx]} on output {idx}")
                set_in_qs = self.get_in_qs_fusion(qrecs, node, sorted_in_nodes)
            except CantContinueException:
                qrecs.rollback()
                self.debug(f'exit fusion up {node.name} failed',
                           node=node, direction='up')
                return VisitSequence()

            self.debug(f'exit fusion up {node.name} success',
                       node=node, direction='up')
        else:
            set_in_qs = in_qs

        try:
            qrecs[nid] = new_qrec = self.get_qrec(
                fusion.subgraph if fusion else curgraph,
                node,
                set_in_qs,
                out_qs,
                backwards=True,
                direction="up",
                fusion=fusion,
                fusion_parent=fusion_parent)
            if new_qrec.out_qs[idx] != qtype:
                raise CantContinueException(
                    f"visiting node {node.name} forced outq {qtype} did not match quantizer outq {new_qrec.out_qs[idx]} on output {idx}")
        except CantContinueException as ex:
            qrecs.rollback()
            self.debug(f'can\'t continue up at {node.name} {ex}',
                       node=node, direction='up')
            if fusion:
                raise ex
            return VisitSequence()

        if forced_outputs is not None:
            forced_outputs[(nid, idx)] = qtype

        self.debug(f'set {node.name}:{idx} up {new_qrec}',
                   node=node, direction='up')

        to_visit = VisitSequence()
        for out_idx, (old_q_out, new_q_out, out_edges) in enumerate(zip(
                cur_qrec.out_qs, new_qrec.out_qs, curgraph.indexed_out_edges(node))):
            if out_idx == idx:  # edge is the one we are visiting.
                continue
            if old_q_out == new_q_out:  # qtype is correct
                continue
            # if the edge is a fusion output then we need to explore it to set the new output qtype
            to_visit.add_visits(
                Visit(out_edge, "down", new_q_out, fusion=fusion)
                for out_edge in out_edges
                if out_edge != edge or isinstance(edge.to_node, FusionOutputNode))

        for old_q_in, new_q_in, in_edge in zip(
                in_qs, new_qrec.in_qs, curgraph.indexed_in_edges(node)):
            if in_edge is None or old_q_in == new_q_in:
                continue
            self.debug(f"propagate up {in_edge}", node=node, direction='up')
            # Need to set qtypes here since it will still have old value
            to_visit.add_visit(Visit(in_edge, "up", new_q_in,
                                     fusion=fusion))

        qrecs.commit()
        return to_visit

    def visit_down(
            self,
            curgraph: GraphView,
            edge: NNEdge,
            qtype: QType,
            qrecs: TransactionalDict[Union[str, Tuple[str, str]], QRec],
            expression_mappings: MutableMapping[NNNodeBase, MutableMapping],
            fusion: FusionNodeBase = None,
            forced_outputs=None) -> VisitSequence:

        # Visit edge in downwards direction

        node, idx = edge.to_pair
        self.debug(f'start down {node.name}:{idx} {qtype}',
                   node=node, direction='down')

        nid = (fusion.name, node.name) if fusion else node.name

        try:
            in_qs = self.get_in_qs(
                curgraph, qrecs, forced_outputs, node, fusion)
        except IncompleteQuantizationException:
            return VisitSequence()

        cur_qrec = qrecs.get(nid)

        if self._elimination_mode and not fusion:
            out_qs = self.get_out_qs(
                curgraph, qrecs, forced_outputs, node, fusion)
        else:
            out_qs = None

        qrecs.checkpoint()

        fusion_parent = isinstance(
            node, FusionNodeBase) and node.quantize_internals
        if fusion_parent:
            # visit internal down then visit parent
            self.debug(f'enter fusion down {node.name}',
                       node=node, direction='down')
            to_visit = VisitSequence()

            sorted_in_nodes, sorted_out_nodes = self.get_sorted_fusion_in_outs(
                node)
            limit_nodes_to_visit = set()
            for fi_node in sorted_in_nodes:
                qrecs[(node.name, fi_node.name)] = QRec(
                    in_qs=[], out_qs=[in_qs[fi_node.idx]], ktype="*")
                for sub_edge in node.subgraph.out_edges(fi_node):
                    if sub_edge.to_node not in limit_nodes_to_visit:
                        to_visit.add_visit(
                            Visit(sub_edge, "down", in_qs[fi_node.idx], fusion=node))
                        limit_nodes_to_visit.add(sub_edge.to_node)

            fusion_forced_outputs = {}
            if out_qs:
                # output of fusion is forced
                for fo_node in sorted_out_nodes:
                    fusion_forced_outputs[(
                        (node.name, fo_node.name), 0)] = out_qs[fo_node.idx]

            try:
                self.visit(to_visit, qrecs, expression_mappings,
                           fusion_forced_outputs)
                set_in_qs = self.get_in_qs_fusion(qrecs, node, sorted_in_nodes)
                if set_in_qs[idx] != qtype and self._elimination_mode:
                    raise CantContinueException(
                        f"visiting fusion {node.name} in_q on input {idx} has a conflict")
            except CantContinueException as exc:
                if not self._elimination_mode:
                    raise InternalQuantizerError(
                        f"failed to find qrec for {node.name} {node.op_name}") from exc
                self.debug(f'exit fusion down {node.name} failed',
                           node=node, direction='down')
                qrecs.rollback()
                return VisitSequence()

            out_qs = self.get_out_qs_fusion(qrecs, node, sorted_out_nodes)
            self.debug(f'exit fusion down {node.name} success in_qs {set_in_qs} out_qs {out_qs}',
                       node=node, direction='down')
        else:
            set_in_qs = in_qs

        try:
            new_qrec = qrecs[nid] = self.get_qrec(
                fusion.subgraph if fusion else curgraph,
                node,
                set_in_qs,
                out_qs,
                backwards=False,
                direction="down",
                fusion=fusion,
                fusion_parent=fusion_parent)
        except CantContinueException as exc:
            if self._elimination_mode and not fusion:
                self.debug(f'can\'t continue down at {node.name} {exc}',
                           node=node, direction='up')
                qrecs.rollback()
                return VisitSequence()
            else:
                raise InternalQuantizerError(
                    f"failed to find qrec for {node.name} {node.op_name}") from exc

        if new_qrec.in_qs[idx] != qtype:
            if self._elimination_mode and not fusion:
                qrecs.rollback()
                return VisitSequence()

        if forced_outputs is not None and not fusion:
            for out_idx, out_q in enumerate(new_qrec.out_qs):
                cur_q = forced_outputs.get((nid, out_idx))
                if cur_q and cur_q != out_q:
                    qrecs.rollback()
                    return VisitSequence()

        self.debug(f'set {node.name}:{idx} down {new_qrec}',
                   node=node, direction='down')

        to_visit = VisitSequence()

        for old_q_in, new_q_in, in_edge in zip(
                in_qs, new_qrec.in_qs, curgraph.indexed_in_edges(node)):

            if in_edge is None or old_q_in == new_q_in:  # current and old qtype are the same
                continue

            # propagate immediately to constant to save time
            if isinstance(in_edge.from_node, ConstantInputNode) and len(curgraph.out_edges(in_edge.from_node)) == 1:
                qrecs[in_edge.from_node.name] = self.get_qrec(
                    curgraph, in_edge.from_node, [new_q_in], [new_q_in], backwards=True)
            # if in a fusion or eliminating we need to propagate this qtype up
            # in elimination mode this cannot be the edge we are travelling down on
            # since excluded by tests above
            elif fusion or self._elimination_mode:
                to_visit.add_visit(
                    Visit(in_edge, "up", new_q_in, fusion=fusion))
            # else leave qtypes unchanged so quantizer inserted

        old_out_qs = cur_qrec.out_qs if cur_qrec and not fusion else [
            None] * len(node.out_dims)

        for out_idx, (old_q_out, new_q_out, out_edges) in enumerate(zip(
                old_out_qs, new_qrec.out_qs, curgraph.indexed_out_edges(node))):
            if old_q_out == new_q_out:
                continue
            if forced_outputs is not None:
                forced_outputs[(nid, out_idx)] = new_q_out
            for out_edge in out_edges:
                down_qrec = qrecs.get(out_edge.to_node.name)
                # don't visit edges that already have a good qrec
                if (down_qrec and down_qrec.in_qs[out_edge.to_idx] == new_q_out):
                    continue
                to_visit.add_visit(
                    Visit(out_edge, "down", new_q_out, fusion=fusion))

        qrecs.commit()

        return to_visit

    def visit(
            self,
            to_visit: VisitSequence,
            qrecs: TransactionalDict[Union[str, Tuple[str, str]], QRec],
            expression_mappings: MutableMapping[NNNodeBase, MutableMapping],
            forced_outputs=None):
        visited = set()
        while to_visit:
            self.debug(f"visit_length {len(to_visit)}")
            visit = to_visit.pop()
            if visit.edge_dir in visited:
                continue
            visited.add(visit.edge_dir)
            curgraph = visit.fusion.subgraph if visit.fusion else self._G
            if visit.direction == "up":
                if forced_outputs is not None and visit.edge.from_pair in forced_outputs and not isinstance(visit.edge.from_node, ExpressionFusionNode):
                    continue
                more_to_visit = self.visit_up(
                    curgraph, visit.edge, visit.qtype, qrecs, expression_mappings,
                    fusion=visit.fusion,
                    forced_outputs=forced_outputs)
            else:
                more_to_visit = self.visit_down(
                    curgraph, visit.edge, visit.qtype, qrecs, expression_mappings,
                    fusion=visit.fusion,
                    forced_outputs=forced_outputs)
            to_visit.add_visits(more_to_visit)

    @property
    def all_constant_quantizers(self):
        if not self._G:
            return None
        return (node for node in self._G.nodes(node_classes=QuantizeNode)
                if len(self._G.in_edges(node)) == 1 and
                isinstance(self._G.in_edges(node)[0].from_node, (ConstantInputNode, InputNode)))

    def compute_balance(self, node: QuantizeNode, changed_qrecs, G: "NNGraph" = None, qset: QuantizationSet = None):
        if G is None:
            G = self._G
        if qset is None:
            qset = self._qset
        extra = {G[nid]: qrec for nid, qrec in changed_qrecs.items()
                 if isinstance(nid, str)}

        nodes = list(extra)
        input_nodes = OrderedSet(
            edge.from_node for node in nodes for edge in G.in_edges(node))
        extra_nodes = input_nodes - OrderedSet(nodes)
        nodes = list(extra_nodes) + nodes
        # MUST YIELD A CONFLICT!!!!
        conflicts = [conflict
                     for node in nodes if not self._enable_expression_expansion or not isinstance(node, ExpressionFusionNode)
                     for conflict in _yield_conflicts(G, qset, node, extra=extra)
                     if conflict]
        if self._enable_expression_expansion:
            expr_conflicts = [node for node in nodes
                              if isinstance(node, ExpressionFusionNode) and
                              node in extra and
                              'edge_mappings' in extra[node].cache]
        else:
            expr_conflicts = []
        qnodes_removed = [node for node, qrec in extra.items()
                          if isinstance(node, QuantizeNode) and qrec.in_qs[0] == qrec.out_qs[0]]
        num_conflicts = len(conflicts)
        num_qnodes_removed = len(qnodes_removed)
        self.debug(
            f"compute_balance conflicts {num_conflicts} qnodes removed {num_qnodes_removed}: {conflicts}", node=node)
        return num_conflicts - num_qnodes_removed, conflicts, qnodes_removed, expr_conflicts

    def add_expression_outputs(self, expressions: Sequence[ExpressionFusionNode],
                               G: "NNGraph" = None, qset: QuantizationSet = None):
        if G is None:
            G = self._G
        if qset is None:
            qset = self._qset
        for node in expressions:
            qrec = qset[node.name]

            func_col = qrec.cache['func_col']
            edge_mappings = qrec.cache['edge_mappings']
            output_symbols = [None] * len(edge_mappings)
            # if the expression is all float, stats can be absent
            stats = self._stats.get(node.name)
            if stats and stats['range_out']:
                out_stats = stats['range_out']
                out_stats.append(
                    [None] * (len(edge_mappings) - len(stats['range_out'])))
            else:
                out_stats = None

            for out_idx, edge_mapping in enumerate(edge_mappings):
                # edge mapping stores tuple (old_sym_name, none or new_sym_name, inter_sym_name, qtype, edges)
                if not edge_mapping:
                    output_symbols[out_idx] = node.output_symbols[out_idx]
                    continue
                if edge_mapping[1]:
                    if out_stats:
                        out_stats[out_idx] = out_stats[output_symbols.index(
                            edge_mapping[0])]
                    output_symbols[out_idx] = edge_mapping[1]
                    for edge in edge_mapping[4]:
                        G.remove_edge(edge)
                        G.add_edge(NNEdge.from_pairs(
                            (node, out_idx), edge.to_pair))
                else:
                    output_symbols[out_idx] = edge_mapping[0]
            node.func_col = func_col
            node.output_symbols = output_symbols
            del qrec.cache['func_col']
            del qrec.cache['edge_mappings']

    def remove_duplicate_expression_outputs(self, expressions: Sequence[ExpressionFusionNode],
                                            G: "NNGraph" = None, qset: QuantizationSet = None):
        if G is None:
            G = self._G
        if qset is None:
            qset = self._qset
        for node in expressions:
            qrec = qset[node.name]
            visit = False
            for _, grouped in groupby([(idx, out_q) for idx, out_q in enumerate(qrec.out_qs)], key=itemgetter(1)):
                grouped = list(grouped)
                if len(grouped) <= 1:
                    continue
                edge_idxes, _ = zip(*grouped)
                func_col = node.func_col
                symbol_names = [node.output_symbols[idx] for idx in edge_idxes]
                assignments = [func_col.get_by_varname(
                    sym_name) for sym_name in symbol_names]
                for symbol, grouped_assigments in groupby(assignments, key=itemgetter(1)):
                    grouped_assigments = list(grouped_assigments)
                    if len(grouped_assigments) <= 1:
                        continue
                    if not isinstance(symbol, Variable) and symbol.name.startswith('inter'):
                        continue
                    visit = True
                    var_syms, _ = zip(*grouped_assigments)
                    var_sym_names = sorted([(node.output_symbols.index(
                        sym.name), sym.name) for sym in var_syms], key=itemgetter(0))
                    out_edges = G.indexed_out_edges(node)
                    keep_idx, _ = var_sym_names[0]
                    for edge_idx, var_sym_name in reversed(var_sym_names[1:]):
                        func_col.remove_assigment(var_sym_name)
                        for edge in out_edges[edge_idx]:
                            G.remove_edge(edge)
                            G.add_edge(edge.clone(from_idx=keep_idx))
                        for bundle in out_edges[edge_idx+1:]:
                            for edge in bundle:
                                G.remove_edge(edge)
                                G.add_edge(edge.clone(
                                    from_idx=edge.from_idx - 1))
                        del node.output_symbols[edge_idx]
                        del qrec.out_qs[edge_idx]
            if visit:
                edge = G.indexed_in_edges(node)[0]
                # force outputs to current settings and visit down
                qrecs = TransactionalDict(init=self._qset, no_copy=True)
                qrecs.checkpoint()
                self.visit(VisitSequence(
                    [Visit(edge, "down", qrec.in_qs[0])]), qrecs, {}, {})
                qrecs.commit()

    def explore_insensitive_down(self, edge: NNEdge, qnode_direction):
        explore_node = edge.to_node
        if qnode_direction == "down" and isinstance(explore_node, QuantizeNode):
            return [edge]
        res = []
        if isinstance(explore_node, InsensitiveToQuantizationMixin):
            for out_edge in self._G.out_edges(explore_node):
                res.extend(self.explore_insensitive_down(out_edge, qnode_direction))
        return res

    def explore_insensitive_up(self, edge: NNEdge, qnode_direction):
        res = []
        explore_node = edge.from_node
        if qnode_direction == "up" and isinstance(explore_node, QuantizeNode):
            return [edge]
        if isinstance(explore_node, InsensitiveToQuantizationMixin):
            for out_edge in self._G.out_edges(explore_node):
                if out_edge == edge:
                    continue
                res.extend(self.explore_insensitive_down(out_edge, qnode_direction))
            for in_edge in self._G.in_edges(explore_node):
                res.extend(self.explore_insensitive_up(in_edge, qnode_direction))
        else:
            for out_edge in self._G.indexed_out_edges(explore_node)[edge.from_idx]:
                if out_edge == edge:
                    continue
                res.extend(self.explore_insensitive_down(out_edge, qnode_direction))
        return res

    def find_top_border_quantize_node_edges(self, node: NNNodeBase):
        # find all quantize nodes that are connected to node via its outputs
        # via all insensitive to quantization nodes on input edges
        # N N
        #  V
        res = []
        for edge in self._G.out_edges(node):
            res.extend(self.explore_insensitive_down(edge, "up"))
        return res

    def find_bottom_border_quantize_node_edges(self, node: NNNodeBase):
        # find all quantize nodes that are connected to node via its input
        # via all insensitive to quantization nodes on output edges
        #  A
        # N N
        res = []
        for edge in self._G.in_edges(node):
            res.extend(self.explore_insensitive_up(edge, "down"))
        return res

    def eliminate_quantizers(self,
                             quantizers: Union[QuantizeNode, Sequence[QuantizeNode],
                                               Generator[QuantizeNode, None, None]] = None,
                             continue_mode: Optional[bool] = None):
        if not quantizers:
            quantizers = self._G.nodes(node_classes=QuantizeNode)
            if continue_mode is None:
                continue_mode = True
        elif isinstance(quantizers, NNNodeBase):
            quantizers = [quantizers]

        def cmp_func(q1: QuantizeNode, q2: QuantizeNode):
            edge1 = self._G.in_edges(q1)[0]
            edge2 = self._G.in_edges(q2)[0]
            # Try to push most precise up through a shared edge or split
            if ((edge1.from_node == edge2.from_node) and
                    (edge1.from_idx == edge2.from_idx or isinstance(edge1.from_node, SplitNode))):
                return -1 if get_most_precise([q1.to_qtype, q2.to_qtype], None) == q1 else 1
            # Try to push least precise up from a concat
            elif ((edge1.to_node == edge2.to_node) and
                    isinstance(edge1.from_node, ConcatNode)):
                return -1 if get_most_precise([q1.from_qtype, q2.from_qtype], None) == q2 else 1
            else:
                # Otherwise handle bottom of graph first
                return -1 if q1.step_idx > q2.step_idx else 1

        self._elimination_mode = True
        forced = {}
        while True:
            if not quantizers:
                quantizers = self._G.nodes(node_classes=QuantizeNode)
                if continue_mode is None:
                    continue_mode = True
            eliminated = False
            skip = set()

            for node in sorted(quantizers, key=cmp_to_key(cmp_func)):
                qrecs = TransactionalDict(init=self._qset, no_copy=True)
                if node in skip:
                    continue
                self.debug(
                    f"try to eliminate quantize node {node.name}", node=node)
                qrec = qrecs.get(node.name)
                if not qrec:
                    raise InternalQuantizerError(
                        f"no qrec found for {node.name} inserted: {node.inserted_by_quantizer}")
                # Try to eliminate the qnode up by propagating the quantization on its output
                # upwards
                in_edges = self._G.in_edges(node)
                self.debug(
                    f">>> ELIMINATE UP {node.name}", node=node)
                to_visit = VisitSequence((Visit(edge, "up", qrec.out_qs[0])
                                          for edge in in_edges), direction="up")
                forced_up = forced.copy()
                expressions_mappings_up = {}
                qrecs.checkpoint()
                qrecs[node.name] = QRec(in_qs=[qrec.out_qs[0]], out_qs=[
                                        qrec.out_qs[0]], ktype=qrec.ktype)
                # TODO - Include this but check interaction with expression output absorbtion - c.f. test_expr_new2
                # # add all other quantize nodes that are outputs of this connected InsensitiveToQuantization space
                # for other_qnode_edge in self.find_bottom_border_quantize_node_edges(node):
                #     other_qnode = other_qnode_edge.to_node
                #     other_qrec = qrecs[other_qnode.name]
                #     qrecs[node.name] = QRec(in_qs=[other_qrec.out_qs[0]], out_qs=[
                #                             other_qrec.out_qs[0]], ktype=other_qrec.ktype)
                #     to_visit.add_visit(Visit(other_qnode_edge, "up", other_qrec.out_qs[0]))

                self.visit(
                    to_visit, qrecs, expressions_mappings_up, forced_outputs=forced_up)
                changed_up = qrecs.get_changed()
                qrecs.rollback()

                # Try to eliminate the qnode down by propagating the quantization on its input
                # downwards. Don't do this if it is a constant since it should always absorb
                # the quantization change. len(in_edges) != 1 is a network structure problem.
                if len(in_edges) != 1 or not isinstance(in_edges[0].from_node, ConstantInputNode):
                    self.debug(
                        f">>> ELIMINATE DOWN {node.name}", node=node)
                    to_visit = VisitSequence(Visit(edge, "down", qrec.in_qs[0])
                                             for edge in self._G.out_edges(node))

                    forced_down = forced.copy()
                    expressions_mappings_down = {}
                    qrecs.checkpoint()
                    qrecs[node.name] = QRec(in_qs=[qrec.in_qs[0]], out_qs=[
                                            qrec.in_qs[0]], ktype=qrec.ktype)
                    # add all other quantize nodes that are inputs into this connected InsensitiveToQuantization space
                    # This does not affect expression absorbtion and is important for finding the best solution for a concat
                    # (or potentially multiple concats/splits/etc) where all inputs have a quantizer on them
                    for other_qnode_edge in self.find_top_border_quantize_node_edges(node):
                        other_qnode = other_qnode_edge.from_node
                        other_qrec = qrecs[other_qnode.name]
                        qrecs[node.name] = QRec(in_qs=[other_qrec.in_qs[0]], out_qs=[
                                                other_qrec.in_qs[0]], ktype=other_qrec.ktype)
                        to_visit.add_visits(
                            Visit(edge, "down", other_qrec.in_qs[0]) for edge in self._G.out_edges(other_qnode)
                        )

                    self.visit(
                        to_visit, qrecs, expressions_mappings_down, forced_outputs=forced_down)
                    changed_down = qrecs.get_changed()
                    qrecs.rollback()
                else:
                    changed_down = {}

                up_balance, up_conflicts, up_qnodes_removed, up_expr = self.compute_balance(
                    node, changed_up)
                down_balance, down_conflicts, down_qnodes_removed, down_expr = self.compute_balance(
                    node, changed_down)

                self.debug(
                    f"<<< RESULT {node.name} up:{up_balance} down:{down_balance}", node=node)
                if down_balance >= 0 and up_balance >= 0:
                    continue
                eliminated = True
                if up_balance <= down_balance:
                    apply_qrecs, apply_conflicts, apply_remove, apply_expr, forced = changed_up, up_conflicts, up_qnodes_removed, up_expr, forced_up
                else:
                    apply_qrecs, apply_conflicts, apply_remove, apply_expr, forced = changed_down, down_conflicts, down_qnodes_removed, down_expr, forced_down

                self.apply_qrecs(apply_qrecs)
                self.resolve_conflicts(apply_conflicts)
                if self._enable_expression_expansion and apply_expr:
                    self.add_expression_outputs(apply_expr)
                    self._G.add_dimensions()
                for qnode in apply_remove:
                    self._G.remove_and_reconnect(qnode, edge_class=NNEdge)
                # skip touched nodes this pass
                skip.update(set(apply_remove))
                # TODO - Could be removed - in for safety for now to cause test failure
                res = verify_quantization(self._G)
                assert(not res)
            if not eliminated or not continue_mode:
                break
            quantizers = None
        self._G.add_dimensions()
        if self._enable_expression_expansion:
            self.remove_duplicate_expression_outputs(
                self._G.nodes(node_classes=ExpressionFusionNode))

    def yield_conflicts(self, G: "NNGraph" = None, qset: QuantizationSet = None, nodes: Sequence[NNNodeBase] = None):
        if G is None:
            G = self._G
        if qset is None:
            qset = self._qset
        if nodes is None:
            nodes = G.nodes()
        for node in nodes:
            yield from _yield_conflicts(G, qset, node)

    def check_quant_nodes(self):
        qrecs = self._qset
        for node in self._G.nodes(node_classes=QuantizeNode):
            qrec = qrecs[node.name]
            assert qrec.in_qs[0] == node.from_qtype, f'error {node.name} {qrec.in_qs[0]} => {node.from_qtype}'
            assert qrec.out_qs[0] == node.to_qtype, f'error {node.name} {qrec.out_qs[0]} => {node.to_qtype}'

    def find_stats_up(self, node: NNNodeBase, out_idx):
        stats = self._stats.get(node.name)
        if stats and stats.get('range_out') and len(stats['range_out']) > out_idx:
            return stats['range_out'][out_idx]
        if isinstance(node, (InsensitiveToQuantizationMixin, ConcatNode, SplitNode)) and not isinstance(node, (InputNode, ConstantInputNode)):
            in_edge = self._G.in_edges(node)[0]
            return self.find_stats_up(*in_edge.from_pair)
        return None

    def resolve_conflicts(self, conflicts):
        for (in_pair, in_qtype), (out_edges, out_qtype) in conflicts:
            qnode = QuantizeNode(self._G.unique_name(f'{in_pair[0].name}_qout{in_pair[1]}'),
                                 from_qtype=in_qtype,
                                 to_qtype=out_qtype,
                                 inserted_by_quantizer=True)
            qnode.in_dims = in_pair[0].in_dims.copy()
            qnode.out_dims = in_pair[0].in_dims.copy()
            self._G.remove_edges(out_edges)
            self._G.add_edge(NNEdge.from_pairs(in_pair, (qnode, 0)))
            for out_edge in out_edges:
                self._G.add_edge(NNEdge.from_pairs(
                    (qnode, 0), out_edge.to_pair))
            self._qset[qnode.name] = qrec = HandleQuantize.quantize(
                qnode, [in_qtype], None)
            assert qrec.in_qs[0] == in_qtype and qrec.out_qs[0] == out_qtype
            stats_in = self.find_stats_up(*in_pair)
            if stats_in:
                self._stats[qnode.name] = {'range_in': [
                    stats_in], 'range_out': [stats_in]}

    def apply_qrecs(self, qrecs: TransactionalDict[Union[str, Tuple[str, str]], QRec], qset=None):
        if qset is None:
            qset = self._qset
        for nid, qrec in qrecs.items():
            if isinstance(nid, str):
                node = self._G[nid]
                if isinstance(node, QuantizeNode):
                    node.from_qtype = qrec.in_qs[0]
                    node.to_qtype = qrec.out_qs[0]
            qset[nid] = qrec

    def topo_visit(self, edge: NNEdge, stats_map: MutableMapping[NNEdge, Mapping]):
        in_edges = self._G.indexed_in_edges(edge.to_node)
        if not all(edge in stats_map for edge in in_edges):
            return
        node = edge.to_node
        stats_in = [stats_map[edge] for edge in in_edges]
        if not self._stats.get(node.name):
            if isinstance(node, InsensitiveToQuantizationMixin) and all(stat_in for stat_in in stats_in):
                if isinstance(node, ConcatNode):
                    out_stat_min = min(stat['min'] for stat in stats_in if stat and 'min' in stat)
                    out_stat_max = max(stat['max'] for stat in stats_in if stat and 'max' in stat)
                    stats_out = [{'min': out_stat_min, 'max': out_stat_max}]
                    self._stats[node.name] = {'range_in': stats_in, 'range_out': stats_out}
                elif isinstance(node, SplitNode):
                    stats_out = [stats_in[0]] * len(self._G.indexed_out_edges(node))
                    self._stats[node.name] = {'range_in': stats_in, 'range_out': stats_out}
                else:
                    stats_out = [stats_in[0]]
                    self._stats[node.name] = {'range_in': stats_in, 'range_out': stats_out}
            else:
                stats_out = [None] * len(self._G.indexed_out_edges(node))
        else:
            stats_out = self._stats[node.name]['range_out']
        for bundle in self._G.indexed_out_edges(node):
            for edge in bundle:
                if len(stats_out) <= edge.from_idx:
                    continue
                stats_map[edge] = stats_out[edge.from_idx]
                self.topo_visit(edge, stats_map)

    def propagate_stats(self):
        stats_map = {}
        for edge, stat in [(edge, self._stats.get(node.name))
                           for node in self._G.nodes(node_classes=(InputNode, ConstantInputNode))
                           for edge in self._G.out_edges(node)]:
            if not stat:
                continue
            stats_map[edge] = stat['range_out'][0]
            self.topo_visit(edge, stats_map)

    def initialize_quantization(self):
        self._elimination_mode = False
        self._qset = QuantizationSet()
        # wrap the stats for clipping
        if self._stats:
            self.propagate_stats()

        self._wrapped_stats = StatsRangeProvider(
            self._G,
            self._qset,
            self._stats,
            self._graph_options,
            self._node_options)

        for node in self._G.nodes(node_classes=QuantizeNode):
            if node.inserted_by_quantizer:
                self._G.remove_and_reconnect(node, edge_class=NNEdge)

        # Discover default quantization for all inputs
        input_qtypes = {}
        to_visit = VisitSequence()
        qrecs = TransactionalDict()
        for node in self._G.nodes(node_classes=(ConstantInputNode, InputNode)):
            # get starting qtypes
            qrec = qrecs[node.name] = self.get_qrec(
                self._G,
                node,
                None,
                None,
                False)
            qtype = input_qtypes[node.name] = qrec.out_qs[0]
            # setup starting edges
            to_visit.add_visits(Visit(edge, "down", qtype)
                                for edge in self._G.out_edges(node))

        self.visit(to_visit, qrecs, {}, {})
        self.apply_qrecs(qrecs)
        self.resolve_conflicts(self.yield_conflicts())
        self._G.add_dimensions()

    def update_graph_quantization(self):
        self._qset.stats = self._stats
        scheme_priority = self._graph_options['scheme']
        if isinstance(scheme_priority, str):
            scheme_priority = [scheme_priority]
        self._qset.scheme_priority = scheme_priority
        self._qset.schemes_present = OrderedSet(
            self._qset[k].ktype for k in self._qset) - {'*'}
        self._qset.graph_options = self._graph_options
        self._qset.node_options = self._node_options
        self._G.quantization = self._qset

    def postprocess(self, no_adjust=False, no_fusions=False):
        if not no_adjust and (self._G.needs_adjust() or self._graph_update.get('requires_adjust')):
            self._G.adjust_order()
        if not no_fusions:
            MatchRemoveCopies().match(self._G)
            MatchDuplicateOperations(
                limit_to_dest_classes=QuantizeNode).match(self._G)
            MatchInsertCopies().match(self._G)
            self._G.add_dimensions()
        self._graph_update = {}

    def quantize(self, no_adjust=False, no_fusions=False):
        self.initialize_quantization()
        self.update_graph_quantization()
        self.eliminate_quantizers()
        self.postprocess(no_adjust=no_adjust, no_fusions=no_fusions)

    def visit_node(self, node, qtypes):
        raise NotImplementedError()
        # first_in_edge = self._G.indexed_in_edges(node.name)[0]
        # if (node, 0) in qtypes:
        #     in_edge_qtype = qtypes[(node, 0)]
        # else:
        #     in_edge_qtype = self._G.quantization[node.name].in_qs[0]
        # to_visit = VisitSequence(
        #     [Visit(first_in_edge, "down", in_edge_qtype)])
        # actions = self.visit(to_visit, qtypes)
        # actions.execute(self._qset)
        # self._G.add_dimensions()
