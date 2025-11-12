# Copyright (C) 2020, 2022  GreenWaves Technologies, SAS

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

import fcntl
import importlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import zipimport
from copy import deepcopy
from functools import reduce
from glob import glob
from io import StringIO
from itertools import groupby
from select import select
from typing import (Any, Callable, Generator, Literal, Mapping, Sequence, Optional,
                    Tuple, Type, Union)

import deprecation
import numpy as np
from IPython.display import display
from serial import Serial
from setuptools._distutils.ccompiler import new_compiler
from tqdm import tqdm

from nntool.execution.graph_executer import GraphExecuter
from nntool.execution.quantization_mode import QuantizationMode
from nntool.generation.autotiler_options import DEFAULT_GEN_OPTS
from nntool.generation.code_generator import CodeGenerator
from nntool.generation.default_template import (basic_kernel_header_template,
                                                basic_kernel_source_template,
                                                default_template,
                                                header_template)
from nntool.generation.gen_project.utils import (gen_project, get_kernels_path,
                                                 make_script)
from nntool.generation.gen_utils import write_empty
from nntool.generation.input_tensor_descriptor import InputTensorDescriptor
from nntool.generation.naming_convension import DefaultNamingConvension
from nntool.graph.completed_process import CompletedProcess
from nntool.graph.dim import Dim
from nntool.graph.manipulations.adjust_order import adjust_order, needs_adjust
from nntool.graph.manipulations.balance_filter import (
    balance_all_filters, balance_filter_with_constants)
from nntool.graph.manipulations.dimensions import add_dimensions
from nntool.graph.manipulations.dump import dump_graph
from nntool.graph.manipulations.fuse_operations import fuse_operations
from nntool.graph.manipulations.liveness import calculate_liveness
from nntool.graph.manipulations.per_patch_split import (
    get_filter_node, get_input_size, get_overlap,
    substitute_nodes_with_patches)
from nntool.graph.matches.fusions import fusions as do_fusions
from nntool.graph.matches.matches import get_fusions
from nntool.graph.nngraph_state import NNGraphState
from nntool.graph.types import (ActivationFusionNodeBase, BilinearResizerNode,
                                BroadcastableNodeBase, CanCompressMixin,
                                ConcatNode, ConstantInputNode,
                                DemosaicAndDownsampleNode, DSPNodeBase,
                                ExpressionFusionNode, FilterFusionNodeBase,
                                FusionNodeBase, InputNNNodeBase, InputNode,
                                IRFFT2DPreprocessingNode, ISPNodeBase,
                                MatMulOpFusionNode, MFCCPreprocessingNode,
                                MultiplicativeBiasNodeBase,
                                NearestNeighborResizerNode, NNEdge, NNNodeBase,
                                NNNodeRef, OutputNode, PaddedAddFusionNode,
                                ReshapeNode, ResizerNodeBase,
                                RFFT2DPreprocessingNode, RNNNodeBase,
                                SplitNode, SSDDetectorNode, WhiteBalanceNode)
from nntool.importer.importer import create_graph
from nntool.interpreter.settings import DEFAULT_NNTOOL_SETTINGS
from nntool.quantization.new_qrec import QRec
from nntool.quantization.quantization_set import QuantizationSet
from nntool.quantization.quantizer.new_quantizer import NewQuantizer
from nntool.quantization.quantizer.quantizer_v3 import QuantizerV3
from nntool.quantization.quantizer_options import SCHEME_NAME_MAPPINGS
from nntool.reports.draw_graph_reporter import DrawGraphReporter
from nntool.reports.graph_reporter import (GraphReporter,
                                           get_graph_memory_usage,
                                           plot_graph_sizes)
from nntool.reports.quantization_reporter_v2 import QuantizationReporterV2
from nntool.stats.activation_ranges_collector import ActivationRangesCollector
from nntool.stats.stats_dict import StatsDict
from nntool.utils.at_env_paths import *
from nntool.utils.at_tensor_loader import (at_map_tensors,
                                           at_tensor_loader_from_files,
                                           at_tensor_loader_int)
from nntool.utils.graph import Graph, Node
from nntool.utils.graph_utils.merge_graphs import merge_graphs
from nntool.utils.json_serializable import JsonSerializableStateDecoder
from nntool.utils.memory_devices import MemoryConfiguration
from nntool.utils.operator_coverage import help_onnx, help_tflite
from nntool.utils.random_iter import RandomIter
from nntool.utils.stats_funcs import (cos_similarity, hist_compare_tensors,
                                      plot_stats_const_nodes, qsnr)
from nntool.utils.tabular import TextTableRenderer

LOG = logging.getLogger(__name__)

DEFAULT_QUANTIZER_VERSION = 3


def non_block_read(output):
    file_descr = output.fileno()
    retval = fcntl.fcntl(file_descr, fcntl.F_GETFL)
    fcntl.fcntl(file_descr, fcntl.F_SETFL, retval | os.O_NONBLOCK)
    try:
        return output.read()
    except:
        return ""


def run_process(
        proc_args,
        directory,
        print_output,
        serial_port=None):

    process = subprocess.Popen(proc_args,
                               text=True,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE,
                               cwd=directory)
    output = []
    serial_output = []
    error = []
    rest_serial = ""
    newline = '\n'
    if serial_port:
        serial_port = Serial(
            serial_port.get('port', '/dev/ttyUSB1'),
            serial_port.get('baudrate', 115200),
            rts_cts=serial_port.get('flow_control')
        )
    while True:
        retcode = process.poll()
        if process.stdout and process.stderr:
            readable, _, _ = select(
                [process.stdout, process.stderr], [], [], 500)
            for stream, buffer in [(process.stdout, output), (process.stderr, error)]:
                if stream in readable:
                    lines = non_block_read(stream)
                    if lines:
                        lines = lines.split(sep=newline)
                        if print_output:
                            print(*lines, sep='\r\n', end='')
                        buffer.extend(lines)
        if serial_port and serial_port.in_waiting:
            serial_lines = rest_serial + \
                serial_port.read(serial_port.in_waiting).decode("utf-8")
            keep_last = not serial_lines.endswith('\n')
            serial_lines = serial_lines.split(sep=newline)
            if keep_last:
                rest_serial = serial_lines[-1]
                serial_lines = serial_lines[:-1]
            else:
                rest_serial = ""
            serial_output.extend(serial_lines)
            if print_output:
                print(*serial_lines, sep='\r\n', end='')

        if retcode is not None:
            break
    if serial_port and serial_port.in_waiting or rest_serial:
        if serial_port.in_waiting:
            serial_lines = (
                rest_serial + serial_port.read(serial_port.in_waiting).decode("utf-8")).split('\n')
        else:
            serial_lines = [rest_serial]
        serial_output.append(serial_lines)
        if print_output:
            print(serial_lines, sep='\r\n', end='')
    if serial_output:
        output.extend(serial_output)

    output = "\n".join(output)
    error = "\n".join(error)
    return retcode, output, error

class NNGraph(Graph):
    quantizer_version = DEFAULT_QUANTIZER_VERSION

    def __init__(self,
                 model=None,
                 name=None,
                 filename=None,
                 build_settings=None,
                 old_dsp_lib=True):

        self._stats_collector = None
        attrs = {
            'model': model,
            'node_options': {},

            'quantization': None,
            'has_quantized_parameters': False,
            'graphname': name,
            'graph_state': NNGraphState(),
            'filename': filename,
            'build_settings': build_settings,
            'old_dsp_lib': old_dsp_lib,
        }

        if old_dsp_lib:
            print(
"Warning: old_dsp_lib is enabled and will be deprecated in the future. \
If this code is new set it to False already: your_graph.old_dsp_lib = False \
or add the old_dsp_lib=False option to NNGraph() (NNGraph.load_graph()) call.")

        super().__init__(**attrs)

    @staticmethod
    def load_graph(filepath_or_model: Union[str, Any],
                   load_quantization=False,
                   remove_quantize_ops=True,
                   use_hard_sigmoid=False,
                   use_hard_tanh=False,
                   fold_batchnorm=True,
                   rescale_perchannel=True,
                   graph_quantization_options=None,
                   node_quantization_options=None,
                   ranges_dict=None,
                   use_v3_quantizer=None,
                   fusions=None,
                   old_dsp_lib=False,
                   raise_import_errors=True,
                   use_onnx_names=False,
                   **opts) -> 'NNGraph':
        """ Load a graph into NNTool returning an NNGraph instance.

        Parameters
        ----------
            filepath_or_model (Union[str, Any]):
                Absolute path to file or ONNX ModelProto
            load_quantization (bool, optional):
                Load quantization information in graph. In TFLite graphs this
                loads the tensor quantization information. In ONNX graphs exported from the NNCF compression
                and quantization framework this enables interpretation of the NNCF LinearQuantize operators.
                Defaults to False.
            remove_quantize_ops (bool, optional):
                Remove quantize operators from graph. Defaults to True.
            use_hard_sigmoid (bool, optional):
                Force use of hard sigmoids for sigmoid operations. Defaults to False.
            use_hard_tanh (bool, optional):
                Force use of hard tanh for tanh operations. Defaults to False.
            fold_batchnorm (bool, optional):
                Fold batchnorm during import. Defaults to True.
            rescale_perchannel (bool, optional):
                Rescale all filter tensors to per channel quantized
                weights when importing TFLITE quantized graphs. Defaults to True.
            graph_quantization_options (dict, optional):
                Graph quantization options used for checking graph quantization after load with
                load_quantization set.
            Node_quantization_options (dict, optional):
                Node quantization options used for checking graph quantization after load with
                load_quantization set.
            ranges_dict (Union[str, dict], optional):
                Dictionary of ranges for quantization in case of NNCF quantization not specified for some nodes.
                Defaults to None.
            use_v3_quantizer (Bool, optional):
                Use v3 quantizer on load
            fusions (list, optional):
                Apply these fusions just after loading the graph, before running the quantizer, example: ["scaled_match_group"]
            old_dsp_lib (bool, optional):
                Enable the old DSP library. Defaults to False.
            raise_import_errors (bool, optional):
                If True, it will raise an error if some structures are not supported in the Gapflow
                (e.g. padding node with no mode != 'constant'). (default: True)
            use_onnx_names:
                Use ONNX graph input and output names instead of numbering inputs and outputs 

        Returns
        -------
            NNGraph: Loaded graph

        Examples
        --------
            >>> G = NNGraph.load_graph("path/to/graph.onnx")
            If tflite model and it is already quantized:
            >>> G = NNGraph.load_graph("path/to/graph.tflite", load_quantization=True)

        """

        if use_v3_quantizer is None:
            use_v3_quantizer = NNGraph.quantizer_version == 3

        if isinstance(filepath_or_model, str):
            if filepath_or_model.startswith('~'):
                filepath_or_model = os.path.expanduser(filepath_or_model)
            if filepath_or_model.endswith('.json'):
                with open(filepath_or_model, encoding="utf-8") as fp:
                    history = json.load(fp, cls=JsonSerializableStateDecoder)
                nntool = importlib.import_module(
                    'nntool.interpreter.nntool_shell').NNToolShell()
                nntool.graph_history = history
                nntool.replay_history()
                return nntool.G

        if ranges_dict is None:
            ranges_dict = {}
        elif isinstance(ranges_dict, str):
            with open(ranges_dict) as f:
                ranges_dict = json.load(f)

        opts.update({
            'load_quantization': load_quantization,
            'remove_quantize_ops': remove_quantize_ops,
            'use_hard_sigmoid': use_hard_sigmoid,
            'use_hard_tanh': use_hard_tanh,
            'fold_batchnorm': fold_batchnorm,
            'rescale_perchannel': rescale_perchannel,
            'ranges_dict': ranges_dict,
            'graph_quantization_options': graph_quantization_options,
            'node_quantization_options': node_quantization_options,
            'use_v3_quantizer': use_v3_quantizer,
            'fusions': fusions,
            'old_dsp_lib': old_dsp_lib,
            'raise_import_errors': raise_import_errors,
            'use_onnx_names': use_onnx_names
        })
        return create_graph(filepath_or_model, opts=opts)

    INVALID_CHARS = re.compile(r'[^A-Za-z0-9_]')

    @staticmethod
    def valid_c_identifier(val: str) -> str:
        return NNGraph.INVALID_CHARS.sub('_', val)

    @property
    def _edge_class(self):
        return NNEdge

    @property
    def old_dsp_lib(self) -> str:
        return self._attr['old_dsp_lib']

    @old_dsp_lib.setter
    def old_dsp_lib(self, val: bool):
        self._attr['old_dsp_lib'] = val

    @property
    def name(self) -> str:
        """Returns the name of the graph potentially modified to be a valid C identifier

        Returns
        -------
            str:
                The graph name
        """
        if self._attr['graphname'] is None:
            if self._attr['filename'] is None:
                return 'Unknown'
            base, _ = os.path.splitext(
                os.path.basename(self._attr['filename']))
            # avoid name clash with make model
            if base == "model":
                base = "_model"
            return self.valid_c_identifier(base)
        return self.valid_c_identifier(self._attr['graphname'])

    @name.setter
    def name(self, val: str):
        """Sets the name of the graph

        Parameters
        ----------
            val: str
                The name of the graph
        """
        self._attr['graphname'] = val

    @property
    def settings(self) -> dict:
        """NNTool shell settings relating to autotiler model creation

        Returns
        -------
            dict:
                Map of settings
        """
        settings = self._attr.get('build_settings', {})
        if not settings:
            return settings

        def settings_filter(item):
            k, v = item
            k = k.lower()
            if k in DEFAULT_NNTOOL_SETTINGS:
                return v != DEFAULT_NNTOOL_SETTINGS[k]
            if k in DEFAULT_GEN_OPTS:
                return v != DEFAULT_GEN_OPTS[k]
            return False
        return dict(filter(settings_filter, settings.items()))

    @settings.setter
    def settings(self, val: str):
        """NNTool shell settings relating to autotiler model creation

        Parameters
        ----------
            val: str
                Tsettings to point to
        """
        self._attr['build_settings'] = val

    @property
    def model(self):
        """The original model that generated the NNTool graph

        Returns
        -------
            Any:
                The model file (TFLite or ONNX graph descriptor)
        """
        return self._attr['model']

    @property
    def num_inputs(self) -> int:
        """Current number of inputs

        Returns
        -------
            int:
                Number of inputs
        """
        return len(self.nodes(node_classes=InputNode))

    @property
    def num_outputs(self) -> int:
        """Current number of outputs

        Returns
        -------
            int:
                Number of outputs
        """
        return len(self.nodes(node_classes=OutputNode))

    @property
    def num_constants(self) -> int:
        """Current number of constant inputs

        Returns
        -------
            int:
                Number of constant inputs
        """
        return len(self.nodes(node_classes=ConstantInputNode))

    @property
    def node_options(self) -> dict:
        return self._attr['node_options']

    @property
    def quantization(self) -> Union[QuantizationSet, None]:
        """Current graph Quantization

        Returns
        -------
            Union[QuantizationSet, None]:
                quantization set
        """
        return self._attr['quantization']

    @quantization.setter
    def quantization(self, val: Union[QuantizationSet, None]):
        """Sets or clears the quantization

        Parameters
        ----------
            val: Union[QuantizationSet, None]
                quantization set
        """
        self._attr['quantization'] = val

    @property
    def has_quantized_parameters(self) -> bool:
        """Graph was imported with quantized parameters

        Returns
        -------
            bool:
                quantized parameters or not
        """
        return self._attr['has_quantized_parameters']

    @has_quantized_parameters.setter
    def has_quantized_parameters(self, val: bool):
        """Graph was imported with quantized parameters

        Parameters
        ----------
            val: bool
                quantized parameters or not
        """
        self._attr['has_quantized_parameters'] = val

    @property
    def graph_state(self) -> NNGraphState:
        return self._attr['graph_state']

    @property
    def filename(self) -> str:
        """Filename that graph was loaded from (if any)

        Returns
        -------
            str:
                Filename
        """
        return self._attr['filename']

    @property
    def inputs_dim(self) -> list:
        return [in_node.in_dims[0].shape for in_node in self.input_nodes()]

    @property
    def outputs_dim(self) -> list:
        return [out_node.out_dims[0].shape for out_node in self.output_nodes()]

    @property
    def has_ssd_postprocess(self) -> bool:
        """Graph has SSD detector nodes

        Returns
        -------
            bool:
                True if present
        """
        return self.has_node_type(SSDDetectorNode)

    @property
    def has_resizer(self) -> bool:
        """Graph has resizer nodes

        Returns
        -------
            bool:
                True if present
        """
        return self.has_node_type(ResizerNodeBase)

    @property
    def has_expressions(self) -> bool:
        """Graph has compiled expressions

        Returns
        -------
            bool:
                True if present
        """
        if self.has_node_type(ExpressionFusionNode):
            return True
        if any(node.subgraph.nodes(node_classes=ExpressionFusionNode)
               for node in self.nodes(node_classes=FusionNodeBase) if node.quantize_internals):
            return True
        return False

    @property
    def has_dsp(self) -> bool:
        """Graph has DSP nodes

        Returns
        -------
            bool:
                True if present
        """
        return self.has_node_type(DSPNodeBase)

    @property
    def has_isp(self) -> bool:
        """Graph has ISP nodes

        Returns
        -------
            bool:
                True if present
        """
        return self.has_node_type(ISPNodeBase)

    @property
    def all_custom_activation_nids(self) -> Sequence[Tuple[str, str]]:
        """Node identifiers (the keys used in the quantization dictionary) for the custom activation nodes in the graph

        NIDs are in the form of a tuple (parent_node_name, child_node_name) for fusions"""
        return [
            (parent_node.name, exp_node.name) for parent_node, exp_nodes in filter(
                lambda x: x[1],
                [(node, node.subgraph.nodes(node_classes=ExpressionFusionNode)) for node in self.nodes(node_classes=FusionNodeBase) if node.quantize_internals])
            for exp_node in exp_nodes]

    @property
    def all_custom_activations(self) -> Sequence[ExpressionFusionNode]:
        """All the custom activation nodes in the graph"""
        return [
            exp_node for exp_nodes in filter(
                bool,
                [node.subgraph.nodes(node_classes=ExpressionFusionNode) for node in self.nodes(node_classes=FusionNodeBase) if node.quantize_internals])
            for exp_node in exp_nodes]

    @property
    def all_expressions(self) -> Sequence[ExpressionFusionNode]:
        """All the expression nodes in the graph

        Returns
        -------
            Sequence[ExpressionFusionParameters]:
                List of nodes
        """
        return self.nodes(node_classes=ExpressionFusionNode)

    @property
    def all_constants(self) -> Sequence[ConstantInputNode]:
        """All the constant nodes in the graph

        Returns
        -------
            Sequence[ConstantInputParameters]:
                List of nodes
        """
        return self.nodes(node_classes=ConstantInputNode)

    @property
    def nodes_by_step_idx(self) -> Sequence[NNNodeBase]:
        """All the nodes in the graph ordered by execution order

        Returns
        -------
            Sequence[Parameters]:
                List of nodes
        """
        return [step['node'] for step in self.graph_state.steps]

    @property
    def nodes_by_step_idx_with_fusions(self) -> Sequence[NNNodeBase]:
        """Nodes ordered by execution order but also including internal nodes
        for fusions

        Returns
        -------
            Sequence[Parameters]:
                List of nodes
        """
        nodes = []
        for step in self.graph_state.steps:
            node = step['node']
            if isinstance(node, (FilterFusionNodeBase, ActivationFusionNodeBase,
                                 PaddedAddFusionNode, MatMulOpFusionNode)):
                nodes.extend(node.contained_nodes())
            nodes.append(node)
        return nodes

    @property
    def total_ops(self) -> int:
        """Estimated total operations in the graph

        Returns
        -------
            int:
                Number of operations
        """
        tot_ops = 0
        for node in self.nodes():
            ops = node.compute_load()
            tot_ops += ops if ops else 0
        return tot_ops

    @property
    def total_memory_usage(self) -> Tuple[int, int]:
        """Graph memory usage

        If the graph is quantized then the parameter size will be in bytes otherwise it will be a count of items

        Returns
        -------
            Tuple[int, int]:
                Maximum memory usage (in items), Parameter size (in bytes or items)
        """
        return get_graph_memory_usage(self.graph_state.steps, self.graph_state.liveness, self.quantization)

    @property
    def total_constants_mem(self) -> int:
        return self.total_memory_usage[1]

    def has_rnn(self, ktype: str = None, ne16: bool = False) -> bool:
        """Graph has RNN nodes

        Parameters
        ----------
            ktype: str, optional
                kernel type to match or all. Defaults to None.
            ne16: bool, optional
                match nodes that will map to ne16 kernels. Defaults to False.

        Returns
        -------
            bool:
                True if present
        """
        nodes = self.nodes(node_classes=RNNNodeBase)
        if not nodes:
            return False
        if ktype is not None and not any(self.quantization[node.name].ktype == ktype for node in nodes):
            return False
        if ne16 and not any(self.quantization[node.name].cache.get('ne16') for node in nodes):
            return False
        return True

    def has_node_type(self, node_type: NNNodeBase) -> bool:
        """Returns True if graph contains node type

        Parameters
        ----------
            node_type: Parameters
                Node class

        Returns
        -------
            bool:
                True if present
        """
        return any(isinstance(node, node_type) for node in self.nodes())

    def inputs_and_constants(self) -> Generator[Node, None, None]:
        """Iterate over all inputs and constants

        Returns
        -------
            Generator[Node]:
                a generator for all nodes
        """
        return sorted(self.nodes(node_classes=InputNNNodeBase), key=lambda x: x.index, reverse=False)

    def input_nodes(self) -> Generator[InputNode, None, None]:
        """Iterate over all inputs

        Returns
        -------
            Generator[Node]:
                a generator for all nodes
        """
        return sorted(self.nodes(node_classes=InputNode), key=lambda x: x.index, reverse=False)

    def output_nodes(self) -> Generator[OutputNode, None, None]:
        """Iterate over all outputs

        Returns
        -------
            Generator[Node]: a generator for all nodes
        """
        return sorted(self.nodes(node_classes=OutputNode), key=lambda x: x.index, reverse=False)

    def nodes(self, node_classes: Node = None, sort=False) -> Sequence[Node]:
        """Select nodes in the graph filtering by node class.

        Parameters
        ----------
            node_classes: Node, optional
                Node classes to filter. Defaults to None.
            sort: bool, optional
                Sort nodes by step idx. Defaults to False.

        Returns
        -------
            Sequence[Node]:
                List of nodes.
        """
        return super().nodes(node_classes=node_classes, sort=sort)

    def merge(
        self,
        other: "NNGraph",
        position: Literal["start", "end"]=None,
        links: Sequence[Tuple[Union[str, NNNodeBase], Union[str, NNNodeBase]]]=None,
        ignore_quantization: bool = False,
        test_sizes: bool = True):
        """ Merge NNGraph other into this graph

        Merge attaches the inputs and outputs of separate graphs to produce one combined graph.
        The input and output nodes that are connected can be inferred or specified directly. If links
        is not specified then the merge process tries to infer the connections using first the shapes
        and then the sizes of the input nodes in this graph and in the output nodes of the other graph
        if position is start or the output nodes of this graph and the input nodes of the other graph
        if position is end. position must be specified if links is not. size matching can be disabled
        with the test_sizes option.

        If links are specified they should be a sequence of tuples of input of output node in this graph
        and input or output node in other graph. Node names or nodes can be used.

        Quantization information is copied if both graphs contain it. If only one graph is quantized an
        exception is thrown unless ignore_quantization is set. If it is set then quantization information
        is deleted.

        If a node name in other graph is the same as one in this graph. If it is an input or output named
        input_# or output_# its number will be incremented until there is no conflict. Otherwise a
        number will be added to the node name old_name_# starting from 0 until there is no conflict
        (using the normal :py:method:`unique_name` method).

        Args:
            other (NNGraph): Graph to merge
            position (Literal[&quot;start&quot;, &quot;end&quot;], optional):
                Merge at start or end. If None then links must be provided. Defaults to None.
            links (Sequence[Tuple[Union[str, NNNodeBase], Union[str, NNNodeBase]]], optional):
                Sequence of input or output nodes or node names in g1 to merge with
                input or output nodes or node names in g2. Defaults to None.
            ignore_quantization (bool, optional): Don't report error if graph is quantized. Defaults to False.
            test_sizes (bool): Test sizes as well as shapes to infer connections. Defaults to True.


        """
        merge_graphs(self, other, position=position, links=links, ignore_quantization=ignore_quantization, test_sizes=test_sizes)

    def add_input(self, dim: Union[Dim, Tuple[int]], name: str = None, **kwargs) -> NNNodeRef:
        """ Create an input node. If a name is not supplied then one will be automatically chosen.

        Parameters
        ----------
            dim: Union[Dim, Tuple[int]]
                Input dimension
            name: str, optional
                Node name. Defaults to None.

        Returns
        -------
            NNNodeRef:
                Reference to created node in graph
        """
        if name is None:
            idx = self.num_inputs + 1
            while f"input_{idx}" in self:
                idx += 1
            name = f"input_{idx}"
        else:
            idx = self.num_inputs + 1

        node = InputNode(self.unique_name(name), dims=dim, index=idx-1, **kwargs)
        self.add_node(node)
        return NNNodeRef(self, node, 0)

    def add_constant(self, dim: Union[Dim, Tuple[int]] = None,
                     name: str = None,
                     value: np.ndarray = None,
                     is_mutated=False,
                     is_intermediate=False,
                     short_name: str = None) -> NNNodeRef:
        """Creates a constant node

        Parameters
        ----------
            dim: Union[Dim, Tuple[int]], optional
                Dimension of constant if not supplied then a value must be. Defaults to None.
            name: str, optional
                Optional name. A unique one will be created if None. Defaults to None.
            value: np.ndarray, optional
                Numpy array with value. Defaults to None.
            is_mutated: bool, optional
                Constant is both an input and an output. Defaults to False.
            is_intermediate: bool, optional
                Constant is marked as intermediate at import. Defaults to False.
            short_name: str, optional
                Preferred short name for model generation. Defaults to None.

        Returns
        -------
            NNNodeRef:
                A reference to the Node in the Graph
        """
        node_name = name if name else self.unique_name(
            f"constant_{self.num_constants}")
        node = ConstantInputNode(node_name, dims=dim,
                                 value=value,
                                 is_intermediate=is_intermediate,
                                 is_mutated=is_mutated,
                                 short_name=short_name)
        self.add_node(node)
        return NNNodeRef(self, node, 0)

    def add_output(self, name=None, not_used=False, **kwargs) -> OutputNode:
        """Create an output node. If a name is not supplied then one will be automatically chosen.

        Parameters
        ----------
            name: str, optional
                Node name. Defaults to None.

        Returns
        -------
            OutputNode:
                OutputParameters Created node
        """

        if name is None:
            idx = self.num_outputs + 1
            while f"output_{idx}" in self:
                idx += 1
            name = f"output_{idx}"
        else:
            idx = self.num_outputs + 1
        node = OutputNode(self.unique_name(name), index=idx-1, not_used=not_used, **kwargs)
        self.add_node(node)
        return node

    def insert_output(self, from_node, from_idx=0, **kwargs) -> OutputNode:
        """Create an output node using the add_output API and connects it to the
        provided from_node.

        Parameters
        ----------
            from_node: NNNodeBase, str
                Node from which create the output
            from_idx: int
                Index of the from_node outputs from which create an output (default: 0)

        Returns
        -------
            OutputNode:
                OutputParameters Created node
        """
        out_node = self.add_output(**kwargs)
        self.add_edge(NNEdge(from_node, out_node, from_idx=from_idx))
        from_node_q = self.quantization and self.quantization.get(from_node.name)
        if from_node_q:
            oqrec = deepcopy(from_node_q)
            oqrec.out_qs = [from_node_q.out_qs[from_idx]]
            oqrec.in_qs = oqrec.out_qs
            self.quantization[out_node.name] = oqrec
        self.add_dimensions()
        return out_node

    def nodes_iterator(self, yield_fusions=True):
        """Yields a tuple of length 4 with the step idx and parameters of each node. Optionally
        when in a fusion yields tuples containing the fusion internal step id and node for each internal
        node.

        Parameters
        ----------
            yield_fusions: bool, optional
                Whether to yield fusion nodes. Defaults to True.

        Yields:
            [Tuple[int, Parameters, Optional[int], Optional[Parameters]]]:
                Tuple containing (node_idx, node, fusion_idx, fusion_node)
        """
        for step_idx, step in enumerate(self.graph_state.steps):
            node = step['node']
            if yield_fusions:
                if isinstance(node, (FusionNodeBase)) and not isinstance(node, ExpressionFusionNode):
                    for fusion_idx, fnode in enumerate(node.contained_nodes()):
                        yield (step_idx, node, fusion_idx, fnode)
            yield (step_idx, node, None, None)

    def get_valid_node_option(self, name: str) -> Any:
        """ Shortcut to get an option on a node

        Parameters
        ----------
            name: str or int
                name or index of the node to inspect

        Returns
        -------
            Sequence[str]:
                Valid options for the node
        """
        if name not in self:
            raise KeyError(f'node {name} not found in graph')
        node = self[name]

        node_options = node.at_options
        opts = []
        for opt in node_options.valid_options:
            opts.append(opt)
        return opts

    def get_node_option(self, name: str, option_name: str) -> Any:
        """ Shortcut to get an option on a node

        Parameters
        ----------
            name: str
                Name of the node to get
            option_name: str
                Node option name

        Raises
        ------
            KeyError: Node not found
            ValueError: Option not valid for node

        Returns
        -------
            Any:
                Value of option
        """
        if name not in self:
            raise KeyError(f'node {name} not found in graph')
        node = self[name]

        node_options = node.at_options
        if option_name not in node_options.valid_options:
            raise ValueError(
                f"{option_name} is not a valid option for node {name}")
        return getattr(node_options, option_name)

    def set_node_option(self, name: str, option_name: str, value: Any = None):
        """ Shortcut to set nodeoptions. Equivalent to the node option command.

        Parameters
        ----------
            name: str
                Name of the node to set
            option_name: str
                Name of the node option
            value: Any, optional
                The value of the option. If None the option will be cleared. Defaults to None.

        Raises
        ------
            KeyError: Node name is not found
            ValueError: Option is not valid for the node
            ValueError: Value is not of correct type
        """
        if name not in self:
            raise KeyError(f'node {name} not found in graph')
        node = self[name]

        if not isinstance(option_name, str):
            raise ValueError('expecting string as option name')
        option_name = option_name.upper()

        node_options = node.at_options
        if option_name not in node_options.valid_options:
            raise ValueError(
                f"{option_name} is not a valid option for node {name}")
        option_type = node_options.valid_options[option_name]
        if value is not None and not isinstance(value, option_type):
            raise ValueError(
                f"{option_name} expects an argument of type {option_type.__name__}")
        if option_name in ["RNN_STATES_AS_INPUTS", "LSTM_OUTPUT_C_STATE"] and value:
            if option_name == "RNN_STATES_AS_INPUTS":
                node.set_states_as_inputs(self)
            elif option_name in ["LSTM_OUTPUT_C_STATE", "OUTPUT_C_STATE"]:
                node.set_c_state_as_output(self)
        else:
            setattr(node_options, option_name, value)
        self.node_options[node.name] = node_options

    def adjust_order(
        self,
        reshape_weights=True,
        no_postprocess=False,
        debug_function: Callable = None,
        steps: int = None,
        single_step=False
    ):
        """Adjusts tensor order to match selected kernels

        Parameters
        ----------
            reshape_weights: bool, optional
                Whether weights should be modified to remove transposes. Defaults to True.
            no_postprocess: bool, optional
                Whether post processing such as transpose elimination is run. Defaults to False.
            debug_function: Callable, optional
                Function to be called after each transpose elimination step. Defaults to None.
            steps: int, optional
                Number of elimination steps to run. Defaults to None.
            single_step: bool, optional
                Execute only one transpose elimination step in each cycle. Defaults to False.
        """
        adjust_order(self, reshape_weights=reshape_weights,
                     postprocess=not no_postprocess, debug_function=debug_function,
                     steps=steps, single_step=single_step)
        LOG.info("adjusted order")

    def needs_adjust(self):
        """ Checks if all nodes' tensor order matches an available kernel

        Returns
        -------
            bool: Graph requires adjust order to be run
        """
        return needs_adjust(self)

    @staticmethod
    def get_fusions():
        """Returns a dictionary of all the fusion/graph optimization pass names and descriptions

        Returns
        -------
            Dict[str, str]: Names and descriptions of graph optimisation passes
        """
        return get_fusions()

    def fusions(
            self,
            *match_names,
            no_postprocess: bool = False,
            exclude_match_names: Sequence[str] = None,
            nodes: Union[NNNodeBase, str, int, Sequence[Union[NNNodeBase, str, int]]] = None,
            options: Mapping[str, Any] = None,
            debug_func: Callable[[str, bool], None] = None):
        """Run matchers on the graph

        The scale8 match group has the name scaled_match_group
        The pow2 match group has the name pow2_match_group
        get_fusions() can be used to retrieve a dictionary of available fusions

        Parameters
        ----------
            match_names: str
                Names of matches to apply
            no_postprocess: bool, optional
                Do not execute postprocessing such as transpose elimination. Defaults to False.
            exclude_match_names: Sequence[str], optional
                Do no run these match names if in a match group or added by other matches
            nodes: Union[NNNodeBase, str, int]
                Some matches are able to be limited to one or more nodes.
            options: Mapping[str, Any], optional
                Dictionary of options to pass to the matcher. Defaults to None.
            debug_func: Callable[[str, bool], None], optional
                Function called after each fusion with name of match run and boolean indicating if
                it modified the graph.
        """
        if isinstance(exclude_match_names, str):
            exclude_match_names = [exclude_match_names]
        if options is None:
            options = {}
        if nodes is not None:
            if isinstance(nodes, (int, NNNodeBase, str)):
                nodes = (nodes,)
            nodes = tuple(
                (node if isinstance(node, str) else
                 (node.name if isinstance(node, NNNodeBase) else self[node].name))
                for node in nodes)
            options['node_names'] = nodes

        do_fusions(self, *match_names, no_postprocess=no_postprocess,
                exclude_match_names=exclude_match_names, options=options,
                debug_func=debug_func)

    def try_add_dimensions(self):
        node_or_steps, ok = add_dimensions(self, try_mode=True)
        if not ok:
            print(f"Something went wrong with node {node_or_steps.name}")
            return node_or_steps
        self.graph_state.steps = node_or_steps
        self.graph_state.liveness = calculate_liveness(self, self.graph_state.steps)
        return None

    def add_dimensions(
        self,
        quiet=False
    ):
        """Add dimensions to the graph and calculate execution order and liveness

        Parameters
        ----------
            quiet: bool, optional
                Do not log progress. Defaults to False.
        """
        if not quiet:
            LOG.info("update graph dimensions")
        self.graph_state.steps = add_dimensions(self)
        if not quiet:
            LOG.debug("calculate liveness")
        self.graph_state.liveness = calculate_liveness(
            self,
            self.graph_state.steps)

    def add_node_before_input(
        self,
        input_node: NNNodeBase,
        new_node: NNNodeBase,
        new_input_dim,
    ):
        """
        Utility function to insert a node in front of an input.
        NOTE: the user needs to provide the new input shape and the output dimension of new_node
        needs to match the input_node input dimension.

        Parameters
        ----------
            input_node: NNNodeBase
                Graph Node before which nntool will insert the new_node
            new_node: NNNodeBase
                Node to insert before the input_node
            new_input_dim: list or Dim
                Dimension of the new input (which will be attached to new_node)

        Examples
        --------
        >>> # G is a graph with CHW in with shape (1, 10, 5)
        >>> # we want to have the input in CWH order so we insert a transpose node
        >>> transpose = TransposeNode(f"trans_in", transpose=[0, 2, 1])
        >>> G.add_node_before_input(G[0], transpose, (1, 5, 10))
        >>> # fix the order to avoid the possible new graph modifications change the new input shape
        >>> G[0].fixed_order = True
        
        """
        self.replace_node(input_node, new_node)
        new_input = self.add_input(new_input_dim, input_node.name)
        self.add_edge(NNEdge(new_input.name, new_node, to_idx=0))
        self.add_dimensions()

    def insert_dsp_preprocessing(
        self,
        input_node: Node,
        dsp_node_type: str,
        dsp_node_name: str = "dsp_node",
        config_dict: Mapping[str, Any] = None,
        new_input_size: int = None,
        dsp_node: Node = None
    ):
        """Inserts a DSP preprocessing node before one of the input_node provided

        Parameters
        ----------
            input_node: NNNodeBase
                Graph Node before which nntool will insert the DSP preprocessing
            dsp_node_type: str
                Type of DSP operation ("mfcc" or "fft")
            dsp_node_name: str
                Name of the node insrted (default: "dsp_node")
            config_dict: Mapping[str, Any]
                Dictionary with configuration for LUT generation, i.e.::

                    config = {
                        "window": "hanning",        # Window numpy function
                        "pad_type": "center",       # How to apply padding if frame_size < n_fft
                        "n_fft": 512,               # Number of FFT bins
                        "n_frames": 401,            # Number of frames (it must match the graph input size)
                        "frame_size": 512,          # Number of samples in each frame
                        "window_size": 400,         # Number of samples for the window function (if < frame_size the window will be center padded)
                        "frame_step": 160,          # Number of samples between two consecutive frames
                        "sample_rate": 16000,       # Samplerate
                        "magsquared": True,         # If True, the spectrogram is calculated as np.abs(rfft) ** 2, else np.abs(rfft)
                        "n_fbanks": 128,            # Number of Mel Filterbanks (ignored when dsp_node_type=="fft")
                        "fbank_type": "librosa",    # Algorithm used to generate the Mel Filters
                        "mel_filterbanks_file": None, # Path to melfilters .npy array provided by user, in this case fbank_type will be ignored
                        "n_dct": 0,                 # Number of DCT bins in case of Mfcc preprocessing
                        "dct_type": 2,              # DCT algorithm type
                        "fmin": 0.0,                # Fmin used to calculate the Mel Filters
                        "fmax": None,               # Fmax used to calculate the Mel Filters
                        "log_type": "natural",       # Logarithm type ("None", "db" or "natural"), None will output melspectrogram
                        "log_offset": 1e-6          # Offset applied before log function
                    }
            new_input_size: int
                If provided it will be used as input size for the DSP preprocessing node, otherwise it will be calculated from the config_dict
            dsp_node: Node
                If provided it will be used as DSP preprocessing node, otherwise it will be created from the dsp_node_type and config_dict

        """
        if not dsp_node:
            if dsp_node_type in ["mfcc", "rfft", "fft"]:
                if new_input_size is None:
                    assert "frame_step" in config_dict and dsp_node_type != "ifft", "Provide frame_step in the config dictionary"
                    assert "frame_size" in config_dict, "Provide frame_size in the config dictionary"
                    new_input_size = config_dict["frame_step"] * \
                        (config_dict["n_frames"] - 1) + \
                        config_dict["frame_size"]
                if dsp_node_type == "mfcc":
                    dsp_node = MFCCPreprocessingNode(
                        dsp_node_name, **config_dict)
                    win_lut, fft_twiddles, swaptable, rfft_twiddles = dsp_node.gen_fft_twiddles()
                    melfilt_coeff_sparse_node, melfilt_sparsity_node = dsp_node.gen_melfilter()
                    if config_dict.get("n_dct"):
                        dct_mat = dsp_node.gen_dct_matrix()
                    dsp_node = dsp_node(
                        None,
                        win_lut(self) if win_lut else win_lut,
                        fft_twiddles(self),
                        swaptable(self),
                        rfft_twiddles(self),
                        melfilt_sparsity_node(self),
                        melfilt_coeff_sparse_node(self),
                        dct_mat(self) if config_dict.get("n_dct") else None,
                    )
                elif dsp_node_type == "fft":
                    dsp_node = RFFT2DPreprocessingNode(
                        dsp_node_name, **config_dict)
                    win_lut, fft_twiddles, swaptable, rfft_twiddles = dsp_node.gen_fft_twiddles()
                    dsp_node = dsp_node(
                        None,
                        win_lut(self) if win_lut else win_lut,
                        fft_twiddles(self),
                        swaptable(self),
                        rfft_twiddles(self)
                    )
            elif dsp_node_type in ["ifft", "irfft"]:
                dsp_node = IRFFT2DPreprocessingNode(
                    dsp_node_name, **config_dict)
                win_lut, fft_twiddles, swaptable, rfft_twiddles = dsp_node.gen_fft_twiddles()
                dsp_node = dsp_node(
                    None,
                    win_lut(self) if win_lut else win_lut,
                    fft_twiddles(self),
                    swaptable(self),
                    rfft_twiddles(self))
            else:
                raise ValueError(
                    f"{dsp_node_type} dsp_type not supported: only 'mfcc' or 'fft'")
#pylint: disable=no-member
        dsp_out_dims = dsp_node.get_output_size(
            input_node.get_output_size(None))[0]

        input_out_edges = self.out_edges(input_node)
        if len(input_out_edges) > 0:
            input_node_edge = input_out_edges[0]
            nn_in_dims = input_node_edge.to_node.in_dims[0]
            #new_input_node = InputNode(input_node.name, dims=(new_input_size, ))
            self.replace_node(input_node, dsp_node)
            new_input = self.add_input((new_input_size, ), input_node.name)
            self.add_edge(NNEdge(new_input.node, dsp_node, to_idx=0))

            if len(dsp_out_dims) < len(nn_in_dims):
                if np.prod(dsp_out_dims.shape) != np.prod(nn_in_dims.shape):
                    raise ValueError(
                        f"cannot attach DSP preprocessing with {dsp_out_dims.shape} output shape to NN with input shape of {nn_in_dims.shape}")
                reshape_node = ReshapeNode(
                    dsp_node_name + "_out_reshape", old_shape=dsp_out_dims.shape, shape=nn_in_dims.shape)
                self.insert_node_after(
                    dsp_node, reshape_node, edge_class=NNEdge)
            # self.replace_node(input_node, new_input_node)
        else:
            # no output edges to input = single node graph
            self.add_edge(NNEdge(input_node, dsp_node, to_idx=0))
            self.add_output()(dsp_node)
        self.add_dimensions()

    def _insert_isp(self, input_node, isp_node, new_in_dim):
        out_edges = self.out_edges(input_node.name)
        self.add_node(isp_node)
        self.add_edge(NNEdge(input_node, isp_node))
        if len(out_edges) > 0:
            # qrec updated to reflect isp
            input_qrec = self.quantization and self.quantization.get(
                input_node.name)
            if input_qrec:
                isp_qrec = deepcopy(input_qrec)
                isp_qrec.in_qs = isp_qrec.out_qs
                isp_qrec.out_qs = [deepcopy(isp_qrec.out_qs[0])] * len(out_edges)
                self.quantization[isp_node.name] = isp_qrec
            for out_edge in out_edges:
                to_node = out_edge.to_node
                to_idx = out_edge.to_idx
                isp_node.in_dims = [new_in_dim.clone()]
                input_node.dims = new_in_dim

                self.remove_edge(out_edge)
                self.add_edge(NNEdge(isp_node, to_node, to_idx=to_idx))
        else:
            to_node = self.add_output()
            to_idx = 0
            self.add_edge(NNEdge(isp_node, to_node, to_idx=to_idx))
        self.add_dimensions()

    def insert_resizer(
            self,
            input_node: Node,
            from_shape: tuple,
            resize_op: str = "bilinear",
            name_hints: str = "chw",
            spatial_axes: tuple = (0, 1)
    ) -> ResizerNodeBase:
        """Inserts a resize node before one of the input_node provided that resizes the new input from the given shape to the one existing in the input

        Parameters
        ----------
            input_node: NNNodeBase
                Graph Node before which nntool will insert the Resizer
            from_shape: tuple
                resize from this shape: (h, w)
            resize_op: str
                Type of Resize operation (default: "bilinear", available: "bilinear", "nearest")
            name_hints: str 
                DEPRECATED (Use spatial_axes instead)
            spatial_axes: tuple
                Axes in which to apply the resize, default (0, 1)
        """
        if isinstance(input_node, str):
            input_node = self[input_node]
        old_in_dim = input_node.in_dims[0]
        new_in_dim = old_in_dim.clone()

        new_in_dim.shape[spatial_axes[0]] = from_shape[0]
        new_in_dim.shape[spatial_axes[1]] = from_shape[1]

        if resize_op == 'bilinear':
            resize_node = BilinearResizerNode(
                input_node.name + "_resizer", new_shape=(old_in_dim.h, old_in_dim.w), spatial_axes=spatial_axes)
        elif resize_op == 'nearest':
            resize_node = NearestNeighborResizerNode(
                input_node.name + "_resizer", new_shape=(old_in_dim.h, old_in_dim.w), spatial_axes=spatial_axes)
        else:
            raise ValueError("invalid resize operation")
        self._insert_isp(input_node, resize_node, new_in_dim)
        return resize_node

    def insert_demosaic(
        self,
        input_node,
        isp_node_type: str = "demosaic_and_downsample",
        spatial_axes: tuple = (0, 1),
        channel_axis: int = 2,
        demosaic_pixel_order: str = "RGGB",
    ) -> ISPNodeBase:
        """Inserts a resize node before one of the input_node provided that resizes the new input from the given shape to the one existing in the input

        Parameters
        ----------
            input_node: NNNodeBase
                Graph Node before which nntool will insert the ISP Node
            isp_node_type: str
                Type of ISP operation (Available: "demosaic_and_downsample")
            spatial_axes: tuple
                Axes in which to apply the resize, default (0, 1). It depends on the input order
            channel_axis: int
                Axis corresponding to the channel dimension, default 2
            demosaic_pixel_order: str
                Pixel order to demosaic
        """
        if isinstance(input_node, str):
            input_node = self[input_node]
        old_in_dim = input_node.in_dims[0]
        new_in_dim = old_in_dim.clone()
        if len(new_in_dim.shape) != 3:
            raise ValueError("Cannot connect an ISP node to a node that does not have 3 dimensions")

        new_in_dim.shape[spatial_axes[0]] = old_in_dim.shape[spatial_axes[0]] * 2
        new_in_dim.shape[spatial_axes[1]] = old_in_dim.shape[spatial_axes[1]] * 2
        new_in_dim.shape[channel_axis] = 1

        if isp_node_type == "demosaic_and_downsample":
            isp_node = DemosaicAndDownsampleNode(
                f"{input_node.name}_demosaic",
                pixel_order=demosaic_pixel_order
            )
        else:
            raise NotImplementedError("Only demosaic_and_downsample and white_balance isp_node_type are available")

        self._insert_isp(input_node, isp_node, new_in_dim)
        return isp_node

    def insert_isp(
        self,
        input_node,
        isp_node_type: str,
        spatial_axes: tuple = (0, 1),
        channel_axis: int = 2,
        percentile: float = 0,
        from_shape: tuple = None,
        demosaic_pixel_order: str = "RGGB",
    ) -> ISPNodeBase:
        """Inserts an ISP node before one of the input_node provided

        Parameters
        ----------
            input_node: NNNodeBase
                Graph Node before which nntool will insert the ISP Node
            isp_node_type: str
                Type of ISP operation (Available: "demosaic_and_downsample", "white_balance", "bilinear_resize", "nearest_resize")
            spatial_axes: tuple
                Axes in which to apply the resize, default (0, 1). It depends on the input order
            channel_axis: int
                Axis corresponding to the channel dimension, default 2
            percentile: float
                if isp_node_type="white_balance": Percentile of WhiteBalanceNode
            from_shape: tuple
                if isp_node_type="bilinear_resize" or "nearest_resize": resize from this shape: (h, w)
            demosaic_pixel_order: str
                Pixel order to demosaic
        """
        if isinstance(input_node, str):
            input_node = self[input_node]
        old_in_dim = input_node.in_dims[0]
        new_in_dim = old_in_dim.clone()
        if len(new_in_dim.shape) != 3 and isp_node_type in ("demosaic_and_downsample", "white_balance"):
            raise ValueError("Cannot connect a demosaic_and_downsample or white_balance Node to an input that does not have 3 dimensions")

        if isp_node_type == "demosaic_and_downsample":
            new_in_dim.shape[spatial_axes[0]] = old_in_dim.shape[spatial_axes[0]] * 2
            new_in_dim.shape[spatial_axes[1]] = old_in_dim.shape[spatial_axes[1]] * 2
            new_in_dim.shape[channel_axis] = 1
            isp_node = DemosaicAndDownsampleNode(
                f"{input_node.name}_demosaic",
                pixel_order=demosaic_pixel_order
            )
        elif isp_node_type == "white_balance":
            isp_node = WhiteBalanceNode(f"{input_node.name}_white_balance", percentile=percentile)
        elif isp_node_type in ("bilinear_resize", "nearest_resize"):
            assert from_shape is not None
            new_in_dim.shape[spatial_axes[0]] = from_shape[0]
            new_in_dim.shape[spatial_axes[1]] = from_shape[1]

            if isp_node_type == 'bilinear_resize':
                isp_node = BilinearResizerNode(
                    f"{input_node.name}_resizer", new_shape=(old_in_dim.h, old_in_dim.w), spatial_axes=spatial_axes)
            elif isp_node_type == 'nearest_resize':
                isp_node = NearestNeighborResizerNode(
                    f"{input_node.name}_resizer", new_shape=(old_in_dim.h, old_in_dim.w), spatial_axes=spatial_axes)
            else:
                raise ValueError("invalid resize operation")
        else:
            raise NotImplementedError("Only demosaic_and_downsample and white_balance isp_node_type are available")

        self._insert_isp(input_node, isp_node, new_in_dim)
        return isp_node

    @classmethod
    def build_mfcc_graph(
        cls,
        graph_name: str,
        input_dim: tuple,
        mfcc_node_name: str,
        # Mfcc Options
        n_frames=None,
        frame_size=None,
        frame_step=None,
        n_fft=None,
        window="hanning",
        power=2,
        preemp_factor=0.0,
        sample_rate=16000,
        fmin=None,
        fmax=None,
        log_type="natural",
        n_fbanks=None,
        librosa_norm="slaney",
        mel_filterbanks_file=None,
        fbank_type=None,
        quant_norm=5,
        log_offset=0,
        n_dct=None,
        dct_type=2,
        dct_norm="ortho",
        window_size=None,
        window_pad="center",
        pad_type="right",
        log_clipval=0.0,
        **kwargs,
    ):
        """
        Builds a graph for computing Mel-frequency cepstral coefficients (MFCC).

        Parameters
        ----------
            graph_name: str
                The name of the created graph.
            input_dim: tuple
                The input dimension of the graph.
            mfcc_node_name: str
                The name of the MFCC node in the graph.
            n_frames: int, optional
                The number of frames. Defaults to None.
            frame_size: int, optional
                The size of each frame. Defaults to None.
            frame_step: int, optional
                The step size between frames. Defaults to None.
            n_fft: int, optional
                The number of FFT points. Defaults to None.
            window: str, optional
                The window function to be applied. Defaults to "hanning".
            power: int, optional
                The power to raise the spectrogram. Defaults to 2.
            preemp_factor: float, optional
                The pre-emphasis factor. Defaults to 0.0.
            sample_rate: int, optional
                The sample rate of the audio. Defaults to 16000.
            fmin: int, optional
                The minimum frequency. Defaults to None.
            fmax: int, optional
                The maximum frequency. Defaults to None.
            log_type: str, optional
                The type of logarithm to apply. Defaults to "natural".
            n_fbanks: int, optional
                The number of Mel filterbanks. Defaults to None.
            librosa_norm: str, optional
                The normalization type for Librosa. Defaults to "slaney".
            mel_filterbanks_file: str, optional
                The file containing precomputed Mel filterbanks. Defaults to None.
            fbank_type: str, optional
                The type of filterbank. Defaults to None.
            quant_norm: int, optional
                The quantization normalization factor. Defaults to 5.
            log_offset: int, optional
                The offset to add before taking the logarithm. Defaults to 0.
            n_dct: int, optional
                The number of DCT coefficients. Defaults to None.
            dct_type: int, optional
                The type of DCT transform. Defaults to 2.
            dct_norm: str, optional
                The normalization type for DCT. Defaults to None.
            window_size: int, optional
                The size of the window. Defaults to None.
            pad_type: str, optional
                The type of padding. Defaults to "right".
            log_clipval: float, optional
                The clipping value for logarithm. Defaults to 0.0.
            kwargs: dict, optional
                Additional arguments to pass to the NNGraph constructor.

        Returns
        -------
            NNGraph
                The constructed graph for computing MFCC.
        """
        graph = cls(name=graph_name, **kwargs)
        inp = graph.add_input(input_dim)
        config_dict = {
            "n_frames": n_frames,
            "frame_size": frame_size,
            "frame_step": frame_step,
            "n_fft": n_fft,
            "window": window,
            "power": power,
            "preemp_factor": preemp_factor,
            "sample_rate": sample_rate,
            "fmin": fmin,
            "fmax": fmax,
            "log_type": log_type,
            "n_fbanks": n_fbanks,
            "librosa_norm": librosa_norm,
            "mel_filterbanks_file": mel_filterbanks_file,
            "fbank_type": fbank_type,
            "quant_norm": quant_norm,
            "log_offset": log_offset,
            "n_dct": n_dct,
            "dct_type": dct_type,
            "dct_norm": dct_norm,
            "window_size": window_size,
            "window_pad": window_pad,
            "pad_type": pad_type,
            "log_clipval": log_clipval
        }
        graph.insert_dsp_preprocessing(
            inp, "mfcc", mfcc_node_name, config_dict, new_input_size=input_dim)
        return graph

    @classmethod
    def build_rfft_graph(
        cls,
        graph_name: str,
        input_dim: tuple,
        rfft_node_name: str,
        n_frames=None,
        n_fft=None,
        frame_size=None,
        frame_step=None,
        preemp_factor=0.0,
        power=2,
        window="hanning",
        window_size=None,
        pad_type="right",
        window_pad="center",
        **kwargs,
    ):
        """
        Builds a graph for performing real-valued Fast Fourier Transform (RFFT) on the input data.

        Parameters
        ----------
            graph_name: str
                The name of the created graph.
            input_dim: tuple
                The input dimension of the graph.
            rfft_node_name: str
                The name of the RFFT node in the graph.
            n_frames: int, optional
                The number of frames. Defaults to None.
            n_fft: int, optional
                The number of FFT points. Defaults to None.
            frame_size: int, optional
                The frame size. Defaults to None.
            frame_step: int, optional
                The frame step. Defaults to None.
            preemp_factor: float, optional
                The preemphasis factor. Defaults to 0.0.
            power: int, optional
                The power of the spectrogram. Defaults to 2.
            window: str, optional
                The window function. Defaults to "hanning".
            window_size: int, optional
                The window size. Defaults to None.
            pad_type: str, optional
                The padding type. Defaults to "right".
            kwargs: dict, optional
                Additional arguments to pass to the NNGraph constructor.

        Returns
        -------
            NNGraph
                The built graph.
        """
        graph = cls(name=graph_name, **kwargs)
        inp = graph.add_input(input_dim)
        config_dict = {
            "n_frames": n_frames,
            "frame_size": frame_size,
            "frame_step": frame_step,
            "n_fft": n_fft,
            "window": window,
            "power": power,
            "preemp_factor": preemp_factor,
            "window_size": window_size,
            "window_pad": window_pad,
            "pad_type": pad_type,
        }
        graph.insert_dsp_preprocessing(
            inp, "fft", rfft_node_name, config_dict, new_input_size=input_dim)
        return graph

    @classmethod
    def build_irfft_graph(
        cls,
        graph_name: str,
        input_dim: tuple,
        irfft_node_name: str,
        n_frames=None,
        n_fft=None,
        window_size=None,
        window=None,
        **kwargs,
    ):
        """
        Builds a graph for inverse real-valued Fast Fourier Transform (IRFFT) operation.

        Parameters
        ----------
            graph_name: str
                The name of the created graph.
            input_dim: tuple
                The input dimension of the graph.
            irfft_node_name: str
                The name of the IRFFT node in the graph.
            n_frames: int, optional
                The number of frames. Defaults to None.
            n_fft: int, optional
                The size of the FFT. Defaults to None.
            window_size: int, optional
                The size of the window. Defaults to None.
            window: str, optional
                The type of window. Defaults to None.
            kwargs: dict, optional
                Additional arguments to pass to the NNGraph constructor.

        Returns
        -------
            NNGraph:
                The constructed graph for IRFFT operation.
        """
        graph = cls(name=graph_name, **kwargs)
        inp = graph.add_input(input_dim)
        config_dict = {
            "n_frames": n_frames,
            "n_fft": n_fft,
            "window": window,
            "window_size": window_size,
        }
        graph.insert_dsp_preprocessing(
            inp, "ifft", irfft_node_name, config_dict, new_input_size=n_fft)
        return graph

    @classmethod
    def build_resize_graph(
        cls,
        graph_name: str,
        input_dim: tuple,
        resize_type: str = "bilinear",
        from_shape: tuple = None,
        spatial_axes: tuple = (0, 1),
        **kwargs
    ):
        """
        Builds a resize graph using the specified parameters.

        Parameters
        ----------
            graph_name: str
                The name of the created graph.
            input_dim: tuple
                The dimensions of the input tensor.
            resize_type: str, optional
                The type of resizing operation to perform. Defaults to "bilinear".
            from_shape: tuple, optional
                The shape to resize from. Defaults to None.
            spatial_axes: tuple, optional
                The spatial axes along which to resize. Defaults to (0, 1).
            kwargs: dict, optional
                Additional arguments to pass to the NNGraph constructor.

        Returns
        -------
            NNGraph:
                The resize graph.
        """
        graph = cls(name=graph_name, **kwargs)
        inp = graph.add_input(input_dim)
        graph.insert_resizer(inp, resize_op=resize_type,
                             from_shape=from_shape, spatial_axes=spatial_axes)
        return graph

    @classmethod
    def build_single_node_graph(
        cls,
        graph_name: str,
        input_dim: tuple,
        node: Node,
        **kwargs
    ):
        """
        Builds a graph with a single node.

        Parameters
        ----------
            graph_name: str
                The name of the graph.
            input_dim: tuple
                The dimensions of the input.
            node: Node
                The node to be added to the graph.
            **kwargs:
                Aditional graph keyword arguments.

        Returns
        -------
            NNGraph:
                The built graph.
        """
        graph = cls(name=graph_name, **kwargs)
        inp_ref = graph.add_input(input_dim)
        single_node_ref = node(inp_ref)
        graph.add_output()(single_node_ref)
        graph.add_dimensions()
        return graph

    def collect_statistics(
        self,
        input_tensors_iterator: Union[Sequence[Sequence[np.ndarray]],
                                      Sequence[np.ndarray],
                                      Sequence[Mapping[str, np.ndarray]],
                                      Mapping[str, np.ndarray]],
        fake_input=False,
        reinit_stats=False,
        rnn_reset: Literal['always', 'first'] = None
    ) -> StatsDict:
        """Collect tensor statistics for quantization

        Parameters
        ----------
            input_tensors_iterator: Union[Sequence[Sequence[np.ndarray]],
                                      Sequence[np.ndarray],
                                      Sequence[Mapping[str, np.ndarray]],
                                      Mapping[str, np.ndarray]]

                A sequence of inputs to the graph to use for statistics collection. The can be
                just a list or a generator. Can also be provided as a mapping from string to
                np.ndarray.
                
                If there is only one input it can be specified without a sequence or mapping.
                If there is more than one input then they can either be specified as a sequence
                in the order of the inputs returned by :py:meth:`nntool.api.NNGraph.input_nodes` method
                or a mapping of node name property to input tensor.

                The inputs can be specified in a way that the graph is executed multiple times.
                If input_size is the size of a corresponding input to the graph, the corresponding
                tensor must have a flattened shape that is either one times the input_size or a
                iteration count (that is the same for all tensors > 1 input_size) times its size.
                In this case the input will be strided by input_size.

                Inputs can also be wrapped in descriptor classes such as :py:class:`nntool.api.utils.StridedInputDescriptor`
                or :py:class:`nntool.api.utils.RNNCopyStateDescriptor`. See the documentation for
                these classes to see how they are used.
            fake_input: bool, optional
                Try to ignore numeric errors where possible
            reinit_stats: bool, optional
                Reinitialize the previously collected statistics, otherwise continue the collection
            rnn_reset: Literal['always', 'first'], optional
                Control RNN state on RNN nodes that have not exported their state inputs and outputs. Equivalent of
                nntool.api.utilts.model_settings rnn_reset parameter. Controls how rnn state is managed across multiple
                iterations of the network. If rnn_reset is set to always then the RNN state will be reset to to the input
                value at each iteration of the model. If set to first then the RNN state will be reset on the first iteration
                on each input and maintained for subsequent iterations on that input.
                rnn_reset takes precidence over the :py:obj:`nntool.api.types.RNNNodeBase.always_reset_state property.

        Returns
        -------
            StatsDict:
                Mapping of statistics for each node's inputs and outputs statistics
        """
        if self._stats_collector is None or reinit_stats:
            self._stats_collector = ActivationRangesCollector()
        if isinstance(input_tensors_iterator, Mapping):
            input_tensors_iterator = [input_tensors_iterator]
        for input_tensors in input_tensors_iterator:
            if isinstance(input_tensors, np.ndarray):
                input_tensors = [input_tensors]
            if not isinstance(input_tensors, (Sequence, Mapping)):
                raise ValueError("each input to graph should be a sequence of tensors or a mapping of input name to tensor")
            if isinstance(input_tensors, Mapping):
                input_tensors = [input_tensors.get(node.name) for node in self.input_nodes()]
            self._stats_collector.collect_stats(
                self, input_tensors, fake_input=fake_input, rnn_reset=rnn_reset)
        return self._stats_collector.stats

    @staticmethod
    def qsnrs(
            tensors1: Sequence[Sequence[np.ndarray]],
            tensors2: Sequence[Sequence[np.ndarray]],
            idx: int = 0) -> Sequence[float]:
        """Convenience method to calculate the QSNR between two sets of output tensors from the execute method

        Parameters
        ----------
            tensors1: Sequence[Sequence[np.ndarray]]
                Output from execute
            tensors2: Sequence[Sequence[np.ndarray]]
                Output from execute
            idx: int, optional
                Output index. Defaults to 0.

        Returns
        -------
            Sequence[float]:
                QSNRs
        """
        if idx is None:
            return tuple([tuple([qsnr(t1__, t2__)
                                 if (t1__ is not None and t2__ is not None) else None
                                 for t1__, t2__ in zip(t1_, t2_)])
                          if (t1_ is not None and t2_ is not None) else (None)
                          for t1_, t2_ in zip(tensors1, tensors2)])
        return tuple([qsnr(t1[idx], t2[idx])
                      if (t1 is not None and t2 is not None and
                          len(t1) > idx and len(t2) > idx and
                          t1[idx] is not None and t2[idx] is not None) else None
                      for t1, t2 in zip(tensors1, tensors2)])

    def dict_qsnrs(
            self,
            tensors1: Sequence[Sequence[np.ndarray]],
            tensors2: Sequence[Sequence[np.ndarray]],
            idx: int = 0) -> Mapping[str, float]:
        """Calculate the QSNR between two sets of output tensors from the execute method of the current graph.
            The output is a dictionary with node names -> output qsnrs

        Parameters
        ----------
            tensors1: Sequence[Sequence[np.ndarray]
                Output from execute
            tensors2: Sequence[Sequence[np.ndarray]
                Output from execute
            idx: int, optional
                Output index. Defaults to 0.

        Returns
        -------
            Mapping[str, float]:
                Node name -> QSNRs
        """
        return {self[i].name: q for i, q in enumerate(self.qsnrs(tensors1, tensors2, idx))}

    @staticmethod
    def cos_sim(
            tensors1: Sequence[Sequence[np.ndarray]],
            tensors2: Sequence[Sequence[np.ndarray]],
            idx: int = 0) -> Sequence[float]:
        """Convenience method to calculate the Cosine similarity between two sets of output tensors from
            the execute method

        Parameters
        ----------
            tensors1: Sequence[Sequence[np.ndarray]
                Output from execute
            tensors2: Sequence[Sequence[np.ndarray]
                Output from execute
            idx: int, optional
                Output index. Defaults to 0.

        Returns
        -------
            Sequence[float]:
                Cosine similarity
        """
        if idx is None:
            return tuple([tuple([cos_similarity(t1__, t2__)
                                 if (t1__ is not None and t2__ is not None) else None
                                 for t1__, t2__ in zip(t1_, t2_)])
                          if (t1_ is not None and t2_ is not None) else (None)
                          for t1_, t2_ in zip(tensors1, tensors2)])
        return tuple([cos_similarity(t1[idx], t2[idx])
                      if (len(t1) > idx and len(t2) > idx and
                          t1[idx] is not None and t2[idx] is not None) else None
                      for t1, t2 in zip(tensors1, tensors2)])

    def dict_cos_sim(
            self,
            tensors1: Sequence[Sequence[np.ndarray]],
            tensors2: Sequence[Sequence[np.ndarray]],
            idx: int = 0) -> Mapping[str, float]:
        """Calculate the Cosine similarity between two sets of output tensors from the execute method of the current graph.
            The output is a dictionary with node names -> output qsnrs

        Parameters
        ----------
            tensors1: Sequence[Sequence[np.ndarray]]
                Output from execute
            tensors2: Sequence[Sequence[np.ndarray]]
                Output from execute
            idx: int, optional
                Output index. Defaults to 0.

        Returns
        -------
            Mapping[str, float]:
                Node name -> Cosine similarity
        """
        return {self[i].name: q for i, q in enumerate(self.cos_sim(tensors1, tensors2, idx))}

    @staticmethod
    def hist_compare_tensors(
            tensors1: Sequence[Sequence[np.ndarray]],
            tensors2: Sequence[Sequence[np.ndarray]]) -> None:
        """Convenience method to plot the histogram of the two sets of tensors overlapped

        Parameters
        ----------
            tensors1: Sequence[Sequence[np.ndarray]]
                Output from execute
            tensors2: Sequence[Sequence[np.ndarray]]
                Output from execute

        """
        hist_compare_tensors(tensors1, tensors2)

    def set_all_inputs_and_outputs_fixed_order(self):
        """ Set all input and output nodes to have fixed order.

        The transpose elimination process will propagate tensor order changes to input and output
        nodes by default. This sets the :py:attr:`InputOutputNNNodeBase.fixed_order` property on
        all output and input nodes (this can be set individually by referencing the node. For example:
        graph['node_name'].fixed_order = True) making sure that there order is not modified by the
        elimination of transposes and keeping transpose operations in place to modify their order
        if necessary.

        """
        for node in self.input_nodes():
            node.fixed_order = True
        for node in self.output_nodes():
            node.fixed_order = True

    def quantize(
        self,
        statistics: Mapping[Union[str, Tuple[str, str]], Mapping] = None,
        schemes: Sequence[str] = None,
        graph_options: Mapping[str, Any] = None,
        node_options: Mapping[Union[str, Tuple[str, str]],
                              Mapping[str, Any]] = None,
        read_existing_options=True,
        no_postprocess=False,
        no_fusions=False,
        use_v3=None,
        no_elimination=False,
        enable_expression_expansion=True,
        trace: str = None,
        node_limit: Sequence[str] = None,
        direction_limit: Sequence[str] = None
    ) -> None:
        """Quantize the graph

        Parameters
        ----------
            statistics: Mapping[Union[str, Tuple[str, str]], Mapping], optional
                Statistics collected by the NNGraph.collect_statistics method.
            schemes: Sequence[], optional
                Sequence of schemes "scaled", "pow2", or "float" to use in priority order.
                If None use scaled. Defaults to None.
            graph_options: Mapping[str, Any], optional
                Quantization options to set for the whole graph.
                Defaults to None.
            node_options: Mapping[Union[str, Tuple[str, str]], Mapping[str, Any]], optional
                Quantization options to set for specific nodes. The map key should be the node name or if the
                node is inside a fusion then a tuple of the fusion name and the node name. Defaults to None.
            read_existing_options: bool, optional
                Incorporate existing quantization options and schemes in the graph (if quantization is present).
                Leaving this as True and just supplying graph_option, node_options and/or schemes is the
                equivalent of the nntool qtune command
            no_postprocess: bool, optional
                If True skip running implied adjust after quantize (mostly used for debugging)
            no_fusions: bool, optional
                If True skip running implied fusions after quantize (mostly used for debugging)
        """

        if graph_options is None:
            graph_options = {}
        if node_options is None:
            node_options = {}

        if use_v3 is None:
            use_v3 = NNGraph.quantizer_version == 3

        if use_v3:
            if schemes:
                schemes = QuantizerV3.validate_schemes(schemes)
                graph_options['scheme'] = schemes

            elif graph_options.get('scheme'):
                graph_options['scheme'] = QuantizerV3.validate_schemes(
                    graph_options['scheme'])

            for _, node_option in node_options.items():
                if 'scheme' not in node_option:
                    continue
                node_option['scheme'] = QuantizerV3.validate_schemes(
                    node_option['scheme'])

            quantizer = QuantizerV3.from_graph(
                self,
                stats=statistics,
                graph_options=graph_options,
                node_options=node_options,
                read_existing_options=read_existing_options,
                trace=trace,
                node_limit=node_limit,
                direction_limit=direction_limit,
                enable_expression_expansion=enable_expression_expansion
            )
            quantizer.initialize_quantization()
            quantizer.update_graph_quantization()
            if not no_elimination:
                quantizer.eliminate_quantizers()
            quantizer.postprocess(
                no_adjust=no_postprocess, no_fusions=no_fusions)
        else:
            if self.quantization and read_existing_options:
                quantizer = NewQuantizer.from_quantized_graph(self)
            else:
                quantizer = NewQuantizer(self)

            if schemes:
                for scheme in schemes:
                    scheme = scheme.lower()
                    if scheme not in SCHEME_NAME_MAPPINGS:
                        raise ValueError(f'invalid scheme name {scheme}')
                    quantizer.schemes.append(SCHEME_NAME_MAPPINGS[scheme])

            if graph_options is not None and "scheme" in graph_options and graph_options["scheme"]:
                graph_scheme = graph_options["scheme"]
                if graph_scheme in SCHEME_NAME_MAPPINGS:
                    graph_scheme = SCHEME_NAME_MAPPINGS[graph_scheme]
                if graph_scheme not in quantizer.schemes:
                    quantizer.schemes.append(graph_scheme)

            if 'SQ8' not in quantizer.schemes:
                quantizer.schemes.append('SQ8')

            quantizer.update_options(graph_options, node_options)
            if statistics is not None:
                quantizer.set_stats(statistics)
            quantizer.quantize(no_postprocess=no_postprocess,
                               no_fusions=no_fusions)

    def fake_quantize(
        self,
        gen: np.random.Generator = None,
        schemes: Sequence[str] = None,
        graph_options: Mapping[str, Any] = None,
        node_options: Mapping[Union[str, Tuple[str, str]],
                              Mapping[str, Any]] = None,
        read_existing_options=True,
        no_postprocess=False,
        no_fusions=False,
        use_v3=None
    ) -> None:
        """Quantize the graph with statistics collected giving the Graph random inputs (useful for testing)

        Parameters
        ----------
            gen: np.random.Generator, optional
                Random generator for the input data
            schemes: Sequence[], optional
                Sequence of schemes "scaled", "pow2", or "float" to use in priority order.
                If None use scaled. Defaults to None.
            graph_options: Mapping[str, Any], optional
                Quantization options to set for the whole graph.
                Defaults to None.
            node_options: Mapping[Union[str, Tuple[str, str]], Mapping[str, Any]], optional
                Quantization options to set for specific nodes. The map key should be the node name or if the
                node is inside a fusion then a tuple of the fusion name and the node name. Defaults to None.
            read_existing_options: bool, optional
                Incorporate existing quantization options and schemes in the graph (if quantization is present).
                Leaving this as True and just supplying graph_option, node_options and/or schemes is the
                equivalent of the nntool qtune command
            no_postprocess: bool, optional
                If True skip running implied adjust after quantize (mostly used for debugging)
            no_fusions: bool, optional
                If True skip running implied fusions after quantize (mostly used for debugging)
        """
        if use_v3 is None:
            use_v3 = NNGraph.quantizer_version == 3
        err = np.geterr()
        np.seterr(all="ignore")
        stats = self.collect_statistics(
            RandomIter.fake(self, gen), fake_input=True)
        self.quantize(
            statistics=stats,
            schemes=schemes,
            graph_options=graph_options,
            node_options=node_options,
            read_existing_options=read_existing_options,
            no_postprocess=no_postprocess,
            no_fusions=no_fusions,
            use_v3=use_v3)
        np.seterr(**err)

    def execute(
            self,
            input_tensors: Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]],
            quantize=False,
            dequantize=False,
            fake_quantize=False,
            output_fusion_tensors=False,
            check_quantization=True,
            execution_stats=None,
            zero_ops_threshold=None,
            details=None,
            output_dict=False,
            progress=False,
            graph_outputs=False,
            rnn_reset: Optional[Literal['always', 'first']]=None
    ) -> Sequence[Sequence[np.ndarray]]:
        """Runs inference on the graph

        Parameters
        ----------
            input_tensors: Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]]
                Numpy arrays containing inputs (which should be normalized and in float)
                If there is only one input it can be specified without a sequence or mapping.
                If there is more than one input then they can either be specified as a sequence
                in the order of the inputs returned by :py:meth:`input_nodes` method. Alternatively
                the inputs can be provided as a mapping by input name.

                The inputs can be specified in a way that the graph is executed multiple times.
                In this case inputs must have a flattened shape that is either one times their
                size or a common iteration count times their size. In this case the input will
                be strided by the size of the input.

                Inputs can also be wrapped in descriptor classes such as :py:class:`nntool.api.utils.StridedInputDescriptor`
                or :py:class:`nntool.api.utils.RNNCopyStateDescriptor`. See the documentation for
                these classes to see how they are used.
            quantize: bool, optional
                Run the graph using quantization parameters. Defaults to False.
            dequantize: bool, optional
                Dequantize outputs. Implies quantize. Defaults to False.
            fake_quantize: bool, optional
                The input of layers are fake quantized (quantized and then dequantized) before the
                execution of a layer, but the layer is executed in float. This forces the error induced
                by quantization to be included in the float calculation.
            output_fusion_tensors: bool, optional
                Output outputs from nodes that have been fused. Defaults to False.
            check_quantization: bool, optional
                Run a check that quantization is consistent before executing. Defaults to True.
            execution_stats: list, optional
                Collect various execution statistics in this list
            details: list, optional
                Collect various internal operation tensors
            zero_ops_threshold: float, optional
                Collect statistics on sparse operations in execution_stats dictionary (which must be supplied). Sparse
                operations are ones where one or both operand is below this threshold.
            output_dict: bool, optional
                If True return a dictionary of node name to output tensor list instead of a list of lists. Defaults to False.
            progress: bool, optional
                If True displays a progress bar (jupyter compatible)
            graph_outputs: bool, optional
                If True the graph outputs of successive iterations of the graph are collected and outputed as a second result.
                If the iteration count is more than one then an extra leading dimension of the iteration count will be added.
            rnn_reset: Literal['always', 'first'], optional
                Control RNN state on RNN nodes that have not exported their state inputs and outputs. Equivalent of
                nntool.api.utilts.model_settings rnn_reset parameter. Controls how rnn state is managed across multiple
                iterations of the network.
                If rnn_reset is set to always then the RNN state will be reset to to the input
                value at each iteration of the model. If set to first then the RNN state will be reset on the first iteration
                on each input and maintained for subsequent iterations on that input.
                rnn_reset takes precidence over the :py:obj:`nntool.api.types.RNNNodeBase.always_reset_state property.

        Raises
        ------
            ValueError: Incorrect parameters

        Returns
        -------
            Sequence[Sequence[np.ndarray]]:
                List of lists of outputs of each node in the graph. If output_fusion_tensors
                is True this will also include the output of nodes contained inside fusions
                (except fused expressions)
        """
        if zero_ops_threshold is not None and execution_stats is None:
            raise ValueError(
                'if zero_ops_threshold is set then execution_stats must also be set')
        dequantize_outputs = None
        if dequantize:
            quantize = True
        if quantize:
            if fake_quantize:
                raise ValueError(
                    "fake_quantize cannot be combined with quantize or dequantize options")
            if check_quantization and (self.quantization is None or not self.quantization.verify_quantization(self)):
                raise ValueError('graph is not quantized')
            if dequantize:
                qmode = QuantizationMode.all_dequantize()
                dequantize_outputs = True
            else:
                qmode = QuantizationMode.all()
        elif fake_quantize:
            qmode = QuantizationMode.all_float_quantize_dequantize()
        else:
            qmode = QuantizationMode.none()
        if isinstance(input_tensors, np.ndarray):
            input_tensors = [input_tensors]
        elif isinstance(input_tensors, Mapping):
            input_tensors = [input_tensors.get(node.name) for node in self.input_nodes()]
        if len(input_tensors) != len(self.input_nodes()):
            inps = ",".join(f"{node.name}[{node.out_dims[0].shape}" for node in self.input_nodes())
            raise ValueError(f'Got {len(input_tensors)} input tensors '
                             f'expecting {len(self.input_nodes())} - {inps}')
        num_iterations = InputTensorDescriptor.get_num_iterations_from_inputs(self, input_tensors)
        iteration = 0
        all_outputs = {}
        iter_range = range(num_iterations)
        if progress:
            iter_range = tqdm(iter_range)
        # used by kernels to maintain state between iterations
        # key is node instance
        kernel_states = {}
        for iteration in iter_range:
            iter_inputs = InputTensorDescriptor.get_all_inputs(self, input_tensors, iteration)
            executer = GraphExecuter(self, self.quantization)
            kwargs = {'all_details': details, 'kernel_states': kernel_states}
            if dequantize_outputs:
                kwargs['dequantize_outputs'] = True
            if execution_stats is not None:
                kwargs['execution_stats'] = execution_stats
                if zero_ops_threshold is not None:
                    kwargs['zero_ops_threshold'] = zero_ops_threshold
            res = executer.execute(iter_inputs, qmode=qmode, append_fusion_output=output_fusion_tensors,
                                   output_dict=output_dict, rnn_reset=rnn_reset, **kwargs)
            InputTensorDescriptor.set_all_outputs(self, input_tensors, res)
            if graph_outputs:
                for node in self.output_nodes():
                    if node.not_used:
                        continue
                    if output_dict:
                        outp = res[node.name][0]
                    else:
                        outp = res[node.step_idx][0]
                    all_outputs.setdefault(node.name, []).append(outp)
            iteration += 1
        if graph_outputs:
            all_outputs = {name: (all_outs[0] if len(res)==1 else np.stack(all_outs))
                           for name,all_outs in all_outputs.items()}
            return res, all_outputs
        return res

    def balance_filters(
        self,
        step_idx: int = None,
        precision_threshold=0.20
    ):
        """Experimental filter balancing routines

        Parameters
        ----------
            step_idx: int, optional
                Step to balance. Defaults to None.
            precision_threshold: float, optional
                Precision threshold. Defaults to 0.20.

        Raises
        ------
            ValueError: Bad parameters
            NotImplementedError: Bad graph structure
        """
        if step_idx is not None:
            if step_idx > len(self.graph_state.steps) or step_idx < 0:
                raise ValueError("step idx out of range")
            pnode = self.graph_state.steps[step_idx]['node']
            if isinstance(pnode, FilterFusionNodeBase):
                fnode = pnode.contained_filters()
                if len(fnode) > 1:
                    raise NotImplementedError(
                        "fusions with more than one contained filter is not supported")
                fnode = fnode[0]
                node = fnode
            else:
                node = pnode
                fnode = None
            if not isinstance(node, MultiplicativeBiasNodeBase):
                raise ValueError(
                    "weights can only be balanced on nodes that support multiplicative bias")
            balance_filter_with_constants(
                self, pnode, fnode=fnode, precision_threshold=precision_threshold)
        else:
            balance_all_filters(self, precision_threshold=precision_threshold)

    @deprecation.deprecated(details="Use NNGraph.gen_at_model instead")
    def generate(self,
                 anonymise: bool = False,
                 gen_model: bool = True,
                 gen_expressions: bool = True,
                 template_file: str = "",
                 write_constants: bool = False,
                 settings: Mapping[str, Any] = None) -> Mapping[str, str]:
        """
        Generate files needed to compile and run the Autotiler

        Parameters
        ----------
            anonymise: bool, optional
                generate anonymized model
            gen_model: bool, DEPRECATED -> always True
                write the at model code string to the returned dictionary
            gen_expressions: bool, DEPRECATED -> always True
                write the expressions code string to the returned dictionary
            template_file: str: DEPRECATED -> always using the default template
                template at model
            write_constants: bool: False
                write to files the generated code (including tensors constants)
            settings: Mapping[str, Any], optional
                Generator settings. Defaults to None. If none is inherited from nntool.graph.settings.

        Return:
            Mapping[str, Any]:
                dictionary containing the generated string and paths (if write_constants otherwise only strings):
                code string keys: ['model', 'info_header', 'basic_kernels', 'basic_kernels_header']
                paths keys: ['model_path', 'tensors_dir', 'basic_kernels_path', 'basic_kernels_header_path']
        """
        if settings is None:
            settings = {}
        res = {}
        code_gen = CodeGenerator(
            self, DefaultNamingConvension(anonymise=anonymise), settings)
        res['model'] = default_template(self, code_generator=code_gen)
        res['info_header'] = header_template(self, code_generator=code_gen)
        res['basic_kernels'] = basic_kernel_source_template(
            self, code_generator=code_gen) if self.has_expressions else ""
        res['basic_kernels_headers'] = basic_kernel_header_template(
            self, code_generator=code_gen) if self.has_expressions else ""
        if write_constants:
            res['model_dir'] = code_gen.opts.get("model_directory", ".")
            res['tensors_dir'] = code_gen.opts.get("tensor_directory", ".")
            os.makedirs(os.path.abspath(
                res['model_dir']), mode=0o750, exist_ok=True)
            os.makedirs(os.path.abspath(
                res['tensors_dir']), mode=0o750, exist_ok=True)
            code_gen.write_constants(res['tensors_dir'])
            res["model_path"] = os.path.join(
                res['model_dir'], code_gen.opts["model_file"])
            with open(res["model_path"], "w", encoding="utf-8") as output_fp:
                output_fp.write(res["model"])
            if self.has_expressions:
                res['basic_kernels_path'] = os.path.join(
                    res['model_dir'], code_gen.opts["basic_kernel_source_file"])
                res['basic_kernels_headers_path'] = os.path.join(
                    res['model_dir'], code_gen.opts["basic_kernel_header_file"])
                with open(res['basic_kernels_path'], "w", encoding="utf-8") as output_fp:
                    output_fp.write(res["basic_kernels"])
                with open(res['basic_kernels_headers_path'], "w", encoding="utf-8") as output_fp:
                    output_fp.write(res["basic_kernels_headers"])
            else:
                write_empty(res['model_dir'], code_gen.opts["basic_kernel_source_file"],
                            "no expressions used")
                write_empty(res['model_dir'], code_gen.opts["basic_kernel_header_file"],
                            "no expressions used")
            header_file = os.path.join(res['model_dir'], os.path.splitext(
                code_gen.opts["model_file"])[0] + "Infos.h")
            with open(header_file, "w", encoding="utf-8") as output_fp:
                output_fp.write(res['info_header'])
        return res

    @deprecation.deprecated(details="Use NNGraph.gen_project with dont_run=True and use the generated code instead")
    def generate_gap_code(
        self,
        at_model_directory="/tmp/at_model_dir",
        anonymise=False,
        settings=None,
        at_loglevel=2,
        at_runner_args="",
        executable="GenTile"
    ) -> CompletedProcess:
        """
        Directly generates GAP code
        """

        if settings is None:
            settings = {}
        org_tensors_dir = settings.get('tensor_directory', '')
        if at_model_directory:
            settings["model_directory"] = at_model_directory
            settings["tensor_directory"] = os.path.join(
                at_model_directory, org_tensors_dir)
            exe = os.path.join(at_model_directory, executable)
        else:
            exe = executable

        gen_res = self.generate(
            anonymise, write_constants=True, settings=settings)

        cc = new_compiler(verbose=1)
        at_lib = TILER_LIB

        cc.add_include_dir(GAP_H_INC)
        cc.add_include_dir(TILER_INC)
        cc.add_include_dir(TILER_EMU_INC)
        cc.add_include_dir(TILER_CNN_GENERATOR_PATH)
        cc.add_include_dir(TILER_CNN_GENERATOR_PATH_NE16)
        cc.add_include_dir(TILER_CNN_KERNEL_PATH_FP16)
        cc.add_include_dir(TILER_CNN_KERNEL_PATH)
        if self.has_dsp:
            cc.add_include_dir(TILER_DSP_GENERATOR_PATH)

        cc.add_library("SDL2")
        cc.add_library("SDL2_ttf")

        srcs = [gen_res['model_path']]
        at_gen_srcs = [os.path.join(
            TILER_CNN_GENERATOR_PATH, "CNN_Generator_Util.c")]
        at_gen_srcs.append(os.path.join(
            TILER_CNN_GENERATOR_PATH, "CNN_Copy_Generators.c"))
        at_gen_srcs.append(os.path.join(
            TILER_BILINEAR_RESIZE_GENERATOR_PATH, "ResizeGenerator.c"))
        at_gen_srcs.append(os.path.join(
            TILER_CNN_GENERATOR_PATH, "SSD_Generators.c"))
        at_gen_srcs.append(os.path.join(
            TILER_DSP_GENERATOR_PATH, "DSP_Generators.c"))

        if "scaled" in self.quantization.schemes_present:
            at_gen_srcs.append(os.path.join(
                TILER_CNN_GENERATOR_PATH_SQ8, "CNN_Generators_SQ8.c"))
            at_gen_srcs.append(os.path.join(
                TILER_CNN_GENERATOR_PATH_SQ8, "RNN_Generators_SQ8.c"))
            cc.add_include_dir(TILER_CNN_GENERATOR_PATH_SQ8)
            cc.add_include_dir(TILER_CNN_KERNEL_PATH_SQ8)
        if "symmetric" in self.quantization.schemes_present:
            at_gen_srcs.append(os.path.join(
                TILER_CNN_GENERATOR_PATH, "CNN_Generators.c"))
        if any(qrec.cache.get("ne16") for qrec in self.quantization.values()):
            at_gen_srcs.append(os.path.join(
                TILER_CNN_GENERATOR_PATH_NE16, "CNN_Generators_NE16.c"))
            at_gen_srcs.append(os.path.join(
                TILER_CNN_GENERATOR_PATH_NE16, "RNN_Generators_NE16.c"))
            cc.add_include_dir(TILER_CNN_GENERATOR_PATH_NE16)
            cc.add_include_dir(TILER_CNN_KERNEL_PATH_NE16)
        if any(qrec.ktype == "float" for qrec in self.quantization.values()):
            at_gen_srcs.append(os.path.join(
                TILER_CNN_GENERATOR_PATH_FP16, "CNN_Generators_fp16.c"))
            at_gen_srcs.append(os.path.join(
                TILER_CNN_GENERATOR_PATH_FP16, "RNN_Generators_fp16.c"))
            cc.add_include_dir(TILER_CNN_GENERATOR_PATH_FP16)
            cc.add_include_dir(TILER_CNN_KERNEL_PATH_FP16)
        if self.old_dsp_lib:
            cc.add_include_dir(TILER_DSP_KERNEL_PATH)
        else:
            cc.add_include_dir(TILER_DSP_KERNEL_V2_PATH)
            cc.add_include_dir(f"{TILER_DSP_KERNEL_V2_PATH}/FastMathFunctions")

        objs = cc.compile(
            sources=at_gen_srcs + srcs,
            output_dir=gen_res['model_dir'],
            debug=1,
            extra_preargs=["-g"]
        )
        objs += [at_lib]
        cc.link_executable(objs, exe)
        if not os.path.exists(exe):
            print("Error compiling the Generators")
            return None

        cmd = f"{exe} -o . -c {org_tensors_dir} --log_level={at_loglevel} {at_runner_args}"
        proc_args = shlex.split(cmd)
        print(at_model_directory, proc_args)
        retcode, log_output, log_error = run_process(
            proc_args, at_model_directory, True)

        return CompletedProcess(
            proc_args, retcode,
            stdout=log_output,
            stderr=log_error,
            graph=self
        )

    def gen_project(self,
                    input_tensors: Sequence[np.ndarray] = None,
                    directory: str = None,
                    settings: Mapping[str, Any] = None,
                    script: Sequence[str] = None,
                    at_loglevel: int = 0,
                    platform='gvsoc',
                    cmake: bool = True,
                    memory_configuration: MemoryConfiguration = None,
                    output_tensors=False):
        """Builds a GAP template project in a directory.

        Parameters
        ----------
            input_tensors: Sequence[np.ndarray], optional
                Optional sequence of tensors to pass to function. Defaults to None.
            directory: str, optional
                Directory to generate project in. Defaults to None.
            settings: Mapping[str, Any], optional
                Generator settings. Defaults to None. If none is inherited from nntool.graph.settings.
            script: Sequence[str], optional
                Optional nntool script. If not provided AutoTiler model will be directly generated.
                Defaults to None.
            at_loglevel: int, optional
                AutoTiler log level. Defaults to 0.
            cmake: bool, optional
                Use cmake GAP project structure (this is now the default and False remains only for legacy builds)
            memory_configuration: MemoryConfiguration, optional
                Controls memory layout used for autotiler and build system
            output_tensors: bool, optional
                Generates a model that when runs it prints out graph tensors. Defaults to False.

        Raises
        ------
            ValueError: SDK not sourced

        """
        if "GAP_SDK_HOME" not in os.environ or "NNTOOL_PATH" not in os.environ:
            raise ValueError(
                'you must run "source sourceme.sh" in the GAP SDK in your environment before using this API')

        if settings is None:
            settings = {}

        if script is None:
            script = []

        with tempfile.TemporaryDirectory() as tempdir:
            if directory is None:
                directory = tempdir
            gen_project(self,
                        settings,
                        directory,
                        script,
                        performance=True,
                        gen_atproject=not script,
                        at_loglevel=at_loglevel,
                        dump_tensors=output_tensors,
                        input_tensors=input_tensors,
                        overwrite=True,
                        platform=platform,
                        cmake=cmake,
                        memory_configuration=memory_configuration,
                        pyscript_to_gen_atmodel=True)

    def gen_at_model(self,
                     write_constants=True,
                     directory: str = None,
                     settings: Mapping[str, Any] = None,
                     memory_configuration: MemoryConfiguration = None,
                     at_loglevel: int = 0):
        """Generate just the AutoTiler model and coefficients.

        Parameters
        ----------
            directory: str, optional
                Directory to generate project in. Defaults to None.
            settings: Mapping[str, Any], optional
                Generator settings. Defaults to None. If None is inheritted from nntool.graph.settings.
            memory_configuration: MemoryConfiguration, optional
                Controls memory layout used for autotiler and build system
            at_loglevel: int, optional
                AutoTiler log level. Defaults to 0.
        """

        if settings is None:
            settings = self.settings or {}

        with tempfile.TemporaryDirectory() as tempdir:
            if directory is None:
                directory = tempdir
            gen_project(self,
                        settings,
                        directory,
                        [],
                        performance=True,
                        gen_atproject=True,
                        cmake=True,
                        memory_configuration=memory_configuration,
                        at_loglevel=at_loglevel,
                        gen_proj_template=False,
                        write_constants=write_constants)

    def load_dumped_tensors(self, log_output=None, duped_tensors_files=None):
        """
        Load dumped tensors from log output or files.

        Parameters
        ----------
            log_output: str
                The log output containing dumped tensors.
            duped_tensors_files: list
                List of file paths containing dumped tensors.

        Returns
        -------
            Mapping[str, Any]:
                A dictionary containing the loaded tensors.

        Example:
        --------
            >>> dumped_files = glob(worker_dir + f"/build/*.dat")
            >>> loaded_tensors = G.load_dumped_tensors(None, dumped_files)
            >>> gap_tensors = G.map_loaded_tensors(loaded_tensors)

        """
        loaded_tensors = {}
        if log_output:
            with StringIO(log_output) as fp:
                loaded_tensors = at_tensor_loader_int(fp)
        if duped_tensors_files:
            loaded_tensors.update(
                at_tensor_loader_from_files(self, duped_tensors_files))

        return loaded_tensors

    def map_loaded_tensors(self, loaded_tensors, dequantize=False, hidden_graph=None):
        """
        Maps the tensors loded from the graph execution on target with dump tensors enabled to the corresponding nodes in the graph.

        Parameters
        ----------
            loaded_tensors: list
                The loaded tensors to be mapped (obtained with G.load_dumped_tensors).
            dequantize: bool, optional
                Whether to dequantize the tensors. Defaults to False.
            hidden_graph: NNGraph
                If graph run differs from original graph to map to include a reference here

        Returns
        -------
            list:
                The parsed output tensors mapped to the graph nodes. They can be compared with NNTool execution (G.qsnrs(G.execute(inp), G.map_loaded_tensors(loaded_tensors)))

        Example:
        --------
            >>> dumped_files = glob(worker_dir + f"/build/*.dat")
            >>> loaded_tensors = G.load_dumped_tensors(None, dumped_files)
            >>> gap_tensors = G.map_loaded_tensors(loaded_tensors)

        """
        parsed_output_tensors = at_map_tensors(self, loaded_tensors, hidden_graph=hidden_graph)
        if dequantize:
            parsed_output_tensors = [
                [
                    self.quantization[self[step_idx].name].out_qs[out_idx].dequantize(tensor)
                    if tensor is not None else None for out_idx, tensor in enumerate(tensors)
                ]
                for step_idx, tensors in enumerate(parsed_output_tensors)
            ]
        return parsed_output_tensors

    def execute_on_target(
        self,
        input_tensors: Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]] = None,
        directory: str = None,
        settings: Mapping[str, Any] = None,
        script: Sequence[str] = None,
        output_tensors: Union[bool, int] = False,
        dequantize=False,
        output_kernels=False,
        memory=False,
        performance=True,
        dont_run=False,
        at_log=True,
        jobs: int = None,
        profile=False,
        at_loglevel: int = 0,
        print_output=False,
        pmsis_os='freertos',
        source='gap9_evk_audio',
        platform: Literal['gvsoc', 'board', 'emul']='gvsoc',
        do_clean=True,
        cmake: bool = True,
        write_out_to_file: bool=False,
        check_on_target=False,
        tolerance=0.0,
        verbose=True,
        gpio_meas=False,
        runner_args=None,
        send_to_uart: Mapping = None,
        finput_tensors: Sequence[np.ndarray] = None,
        dont_flash: bool = False,
        only_make_model: bool = False,
    ) -> CompletedProcess:
        """Execute the model using SDK. Builds a project in a directory and executes it.

        Execute on target automates the process of running the graph on GVSOC or a GAP chip. It
        has various modes that allow results, performance or generated code to be verified.

        There are thre mechanisms for verifying results:

        - output_tensors: controls dumping tensors
        - write_out_to_file: dumps tensors to files
        - check_on_target: checks tensors after execution on target

        Parameters
        ----------
            input_tensors: Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]]
                Numpy arrays containing quantized inputs (which should be normalized and in float)
                If there is only one input it can be specified without a sequence or mapping.
                If there is more than one input then they can either be specified as a sequence
                in the order of the inputs returned by :py:meth:`nntool.api.NNGraph.input_nodes` method.
                They can also be specified in a mapping of node name property to input tensor.

                The inputs can be specified in a way that the graph is executed multiple times.
                In this case inputs must have a flattened shape that is either one times their
                size or a common iteration count times their size. In this case the input will
                be strided by the size of the input.

                Inputs can also be wrapped in descriptor classes such as :py:class:`nntool.api.utils.StridedInputDescriptor`
                or :py:class:`nntool.api.utils.RNNCopyStateDescriptor`. See the documentation for
                these classes to see how they are used.
            finput_tensors: Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]]
                As inputs but full precision as you would pass to the :py:method:`execute` function. Defaults to None.
            directory: str, optional
                Directory to generate project in. Defaults to None.
            settings: Mapping[str, Any], optional
                Generator settings. Defaults to None. If None is inheritted from nntool.graph.settings.
            script: Sequence[str], optional
                Optional nntool script. If not provided AutoTiler model will be directly generated.
                Defaults to None.
            output_tensors: Union[bool, int], optional
                Return output tensors in CompletedProcess instance. Defaults to False. If or a number
                the autotiler's dump tensor facility fill be used to dump tensors and the result parsed
                and returned in an list of list of output tensors in the attribute output_tensors on
                the result of this method. The indexes of the outer list correspond to the 'step_idx'
                of the node generating the output (as with the execute method). Each inner list is a
                list of the output(s) of that node. Some entries in the list may be None. If you are
                not interested in all the tensors (the weights can slow down tensor export), you can
                filter only input/outputs by setting output_tensors to 4 for only outputs, 2 for only
                inputs or 6 for inputs and outputs.
            dequantize: bool, optional
                Dequantize output tensors
            output_kernels: bool, optional
                Return AutoTiler generated user kernels in CompletedProcess instance. Defaults to False.
            memory(bool, optional):
                Output memory areas. Implies at_log and at_loglevel 2
            performance: bool, optional
                Return layer performance information table as list in CompletedProcess instance.
                Defaults to True.
            at_log: bool, optional
                Return extracted autotiler log in CompletedProcess instance. Defaults to False.
            dont_run: bool, optional
                Only build the project. Defaults to False.
            jobs: int, optional
                Number of CPUs to use for build. Defaults to None. If None the amount will
                be determined using a system call.
            at_loglevel: int, optional
                AutoTiler log level. Defaults to 0.
            pmsis_os: str, optional
                OS to use for PMSIS. Usually pulpos or freertos. Defaults to 'freertos'.
                Depreciated: Only freertos is supported.
            platform: Literal['gvsoc', 'board', 'emul'], optional
                platform to run on 'gvsoc', 'board' or 'emul'. Defaults to 'gvsoc'.
                gvsoc - Runs the project on the platform simulator
                board - Runs the project on a connected EVK board
                emul  - Runs the project as a compiled linux project on your workstation.
                Note: There are limitations to what can work in emul mode. For example
                Models using float16 or bfloat16 will not function due to the lack of
                support for these types on x86.
            source: str, optional
                Target to source i.e. one of the scripts from GAP_SDK/configs. For the
                GAP9 evk use gap9_evk_audio. Defaults to 'gap9_evk_audio'.
            do_clean: bool, optional
                Do not clean the project when run a second time. Default: False
            cmake: bool, optional
                Use cmake GAP project structure (this is now the default and False remains only for legacy builds)
            write_out_to_file: bool, optional
                If True writes the outputs of the network (not all of the layers) to files. Writes the tensors
                generated by output nodes (in binary) to files in the project directory. The files have the
                name of the output (i.e. Output_1.bin, etc). These files can be read with np.fromfile with
                the appropriate quantized datatype. The files will be read back and placed in the
                result in the graph_outputs property.
            check_on_target: bool, optional
                Writes the expected output tensor(s) into the generated C test program
                and verifies the output directly on the chip.
                i.e. Produce main.c with for loop that compares results with ground truth
                Use tollerance to set the error threshold
            tolerance: float, optional
                If check_on_target, this is the tolerance used to compare the results
            verbose: bool, optional
                If check_on_target, this enables print of all the errors present in the execution:
                index, actual and expected values (Default: True)
            gpio_meas: bool, optional
                If check_on_target, this enables the use of the GPIOS to measure the results.
                Defaults to False.
            runner_args: str, optional
                extra runner_args for gvsoc run
            send_to_uart: Mapping optional
                Send output on board to uart. The mapping can contain serial port parameters
                'port' a string such as /dev/ttyUSB1, 'baudrate' a number (default is 115200 and 'flow_control'
                a boolean (default False).
            log_serial_port: bool, optional
                If send_to_uart is set the UART will be logged as output inside nntool
            memory_configuration: MemoryConfiguration, optional
                Controls memory layout used for autotiler and build system

        Raises
        ------
            ValueError: SDK not sourced

        Returns
        -------
            CompletedProcess:
                Information on process that ran are returned in this object
        """
        if "GAP_SDK_HOME" not in os.environ or "NNTOOL_PATH" not in os.environ:
            raise ValueError(
                'you must run "source sourceme.sh" in the GAP SDK in your environment before using this API')

        if send_to_uart is not None and platform != "board":
            raise ValueError("send_to_uart only supported on board platform")

        if settings is None:
            settings = self.settings or {}

        if script is None:
            script = []

        if memory:
            at_loglevel = 2

        if platform != "gvsoc" and settings.get('vcd_trace'):
            raise ValueError('vcd_trace setting is not available on platforms other than GVSOC')

        with tempfile.TemporaryDirectory() as tempdir:
            if directory is None:
                directory = tempdir
            code_gen = gen_project(self,
                                   settings,
                                   directory,
                                   script,
                                   performance=True,
                                   gen_atproject=not script,
                                   dump_tensors=output_tensors,
                                   input_tensors=input_tensors,
                                   test_results=check_on_target,
                                   tolerance=tolerance,
                                   platform=platform,
                                   target=source,
                                   cmake=cmake,
                                   at_loglevel=at_loglevel,
                                   verbose=verbose,
                                   overwrite=True,
                                   write_out_to_file=write_out_to_file,
                                   gpio_meas=gpio_meas,
                                   send_to_uart=send_to_uart,
                                   finput_tensors=finput_tensors,
                                   runner_args=runner_args)
            graph_name = code_gen.project_name + code_gen.graph_name_suffix

            if jobs is None:
                jobs = int(subprocess.getoutput('nproc --all'))
                # compensate jobs if running parallel tests
                xdist_jobs = int(os.environ.get(
                    'PYTEST_XDIST_WORKER_COUNT', "0"))
                if xdist_jobs:
                    jobs = max(math.floor(jobs/xdist_jobs), 1)

            with open(os.path.join(directory, 'run_make.sh'), 'w', encoding="utf-8") as fp:
                fp.write(make_script(directory, jobs,
                                     at_loglevel=at_loglevel,
                                     platform=platform,
                                     pmsis_os=pmsis_os,
                                     dont_run=dont_run,
                                     profile=profile,
                                     target=source,
                                     cmake=cmake,
                                     do_clean=do_clean,
                                     runner_args=runner_args,
                                     dont_flash=dont_flash,
                                     only_make_model=only_make_model))
            bash = shutil.which('bash')
            if not bash:
                raise ValueError(
                    "Unable to find bash shell. Bash must be in your path.")
            script = shutil.which('script')
            if script:
                logfile = 'log.txt'
                proc_args = [script, '-e', '-c',
                             f"{bash} run_make.sh", os.path.join(tempdir, logfile)]
            else:
                logfile = None
                proc_args = [bash, os.path.join(directory, 'run_make.sh')]

            retcode, output, error = run_process(
                proc_args, directory, print_output, serial_port=send_to_uart)

            if logfile:
                with open(os.path.join(tempdir, logfile), encoding="utf-8") as filep:
                    log_output = "".join(filep.readlines())
            else:
                log_output = output

            if output_kernels and not retcode:
                with open(get_kernels_path(directory, self.name, cmake=cmake), encoding="utf-8") as fp:
                    output_kernels = "".join(fp.readlines())

            parsed_output_tensors = None
            loaded_tensors = None
            if output_tensors:
                loaded_tensors = self.load_dumped_tensors(log_output, glob(
                    directory + ("/build/*.dat" if cmake else "/*.dat")))
                parsed_output_tensors = self.map_loaded_tensors(
                    loaded_tensors, dequantize=dequantize, hidden_graph=code_gen.hidden_graph)

            if write_out_to_file:
                graph_outputs = CompletedProcess.collect_graph_outputs(self, directory)
            else:
                graph_outputs=None

            return CompletedProcess(
                proc_args, retcode,
                stdout=log_output,
                stderr=error,
                output_kernels=output_kernels,
                loaded_tensors=loaded_tensors,
                output_tensors=parsed_output_tensors,
                graph_outputs=graph_outputs,
                at_boxes_txt_file=os.path.join(
                    os.path.split(get_kernels_path(
                        directory, self.name, cmake=cmake))[0],
                    f"{graph_name}_AtBoxesDump.txt"
                ),
                graph=self,
                code_gen=code_gen
            )

    def fuse_operations(self, nodes: Sequence[Union[NNNodeBase, NNNodeRef, str, int]]):
        nodes = [
            self[node] if isinstance(node, (str, int)) else
            node.node if isinstance(node, NNNodeRef) else
            node
            for node in nodes
        ]
        fuse_operations(self, nodes)


    def find_node_class(self, at_edge: NNEdge, node_classes: Union[Type[NNNodeBase], Sequence[Type[NNNodeBase]]]) -> Optional[NNNodeBase]:
        """ Finds a node of class node_classes walking down from edge at_edge

        Args:
            at_edge (NNEdge): Edge to start from
            node_classes (Union[Type[NNNodeBase], Sequence[Type[NNNodeBase]]]):
                class or sequence of classes

        Returns:
            Optional[NNNodeBase]: Node found or None
        """
        if isinstance(at_edge.to_node, node_classes):
            return at_edge.to_node
        cur_node = at_edge.to_node
        res = None
        for edge in self.out_edges(cur_node):
            res = self.find_node_class(edge, node_classes)
            if res:
                break
        return res

    def remove_nodes(self, node_from, node_to=None, up=True, leave=True, no_check=False):
        """ Removes all the edges and nodes between node_from and node_to. Will only work if nodes do not affect shape of tensor.
            If node_to is None, this will remove all nodes following/preceding (up argument) node_from and the node specified (leave argument).
            New output nodes will be created on all the inputs to the node specified. Specifying up does the remove upwards and creates inputs.

        Parameters
        ----------
            node_from: Node, optional
                Node that remove operation starts from.
            node_to: Node, optional
                Node that remove operation ends to. Default to None: i.e. remove everything above/under node_from.
            up: bool, optional
                When node_to=None, remove it and everything above it. Defaults to True.
            leave: bool, optional
                When node_to=None, only remove what is above or below and not the node itself. Defaults to True.
            no_check: bool, optional
                Don't check that the graph structure is damaged. Default to False
        """
        if not isinstance(node_from, (NNNodeBase, NNNodeRef)):
            raise ValueError("node_from must be a node")
        if node_to is None:
            if up:
                nodes_above = set(self.nodes_above(node_from))
                if leave:
                    remove_nodes = nodes_above
                    # remove constant inputs on the node left as targets for removal
                    for in_edge in self.indexed_in_edges(node_from):
                        if isinstance(in_edge.from_node, ConstantInputNode):
                            nodes_above.remove(in_edge.from_node)
                else:
                    remove_nodes = nodes_above | {node_from}
                # check for deleted nodes that have edges to left nodes. These need to be the new inputs.
                # group them by source so common edges have one input
                inputs_on = [
                    list(edges) for _, edges in
                    groupby(
                        [edge for node in remove_nodes for edge in self.out_edges(node)
                         if edge.to_node not in remove_nodes],
                        key=lambda x: (x.from_node, x.from_idx))]
                dims = [edges[0].to_node.in_dims[edges[0].to_idx]
                        for edges in inputs_on]
                input_names = sorted(
                    [node.name for node in remove_nodes if isinstance(node, InputNode)])
                LOG.info(
                    f"Removing nodes: {[node.name for node in remove_nodes]}")
                self.remove_all(remove_nodes)

                for idx, edge_group in enumerate(inputs_on):
                    name = input_names.pop(0) if input_names else None
                    in_node = self.add_input(dims[idx], name=name)
                    LOG.info(f'adding input {in_node.name}')
                    for edge in edge_group:
                        self.add_edge(NNEdge(from_node=in_node,
                                             to_idx=edge.to_idx,
                                             to_node=edge.to_node))
                    if self.quantization and edge_group:
                        edge = edge_group[0]
                        fnid = edge.to_node.name
                        if fnid in self.quantization:
                            qrec = self.quantization[fnid]
                            self.quantization[in_node.name] = QRec.copy_ktype(
                                qrec, in_qs=[qrec.in_qs[edge.to_idx]], out_qs=[qrec.in_qs[edge.to_idx]])
            else:
                nodes_below = set(self.nodes_below(node_from))
                if not no_check and self.is_vertex_cut(nodes_below):
                    raise ValueError(
                        f'removing everything below {node_from.name} would split the graph which is not permitted')
                if leave:
                    remove_nodes = nodes_below
                    outputs_on = [edge_bundle[0]
                                  for edge_bundle in self.indexed_out_edges(node_from)]
                else:
                    input_nodes = {edge.from_node for edge in self.in_edges(node_from)
                                   if isinstance(edge.from_node, (InputNode, ConstantInputNode))}
                    remove_nodes = nodes_below | {node_from} | input_nodes
                    outputs_on = self.indexed_in_edges(node_from)
                output_names = sorted(
                    [node.name for node in remove_nodes if isinstance(node, OutputNode)])

                self.remove_all(remove_nodes)
                for edge in outputs_on:
                    name = output_names.pop(0) if output_names else None
                    out_node = self.add_output(name=name)
                    LOG.info(f'adding output {out_node.name}')
                    self.add_edge(NNEdge(from_node=edge.from_node,
                                         from_idx=edge.from_idx, to_node=out_node))
                    if self.quantization:
                        fnid = edge.from_node.name
                        if fnid in self.quantization:
                            qrec = self.quantization[fnid]
                            self.quantization[out_node.name] = QRec.copy_ktype(
                                qrec, in_qs=[qrec.out_qs[edge.from_idx]], out_qs=[qrec.out_qs[edge.from_idx]])
        else:
            if not isinstance(node_to, (NNNodeBase, NNNodeRef)):
                raise ValueError("node_from must be a node")

            nodes_between = self.nodes_between(node_from, node_to)
            if not nodes_between:
                raise ValueError(
                    f'there are no nodes between {node_from.name} and {node_to.name}')
            if not self.nodes_between_in(node_from, node_to, nodes_between):
                raise ValueError(
                    f'all paths from {node_from.name} must lead to {node_to.name}')

            edges_from = set(self.out_edges(node_from))
            edges_to = set(self.in_edges(node_to.name))
            between_edges = reduce(lambda s, x: s | set(
                self.edges(x)), nodes_between, set())
            edges_from = edges_from.intersection(between_edges)
            edges_to = edges_to.intersection(between_edges)
            if len(edges_from) != len(edges_to):
                LOG.error(
                    f"{node_from.name} has a different number of outputs than {node_to.name}'s inputs")
                return
            for idx, _ in enumerate(edges_from):
                if node_from.out_dims[idx].size() != node_to.in_dims[idx].size():
                    LOG.error(
                        f"{node_from.name} output {idx} has a different size to {node_to.name}'s input")
                    return
            self.remove_all(nodes_between)
            for idx, _ in enumerate(edges_from):
                if node_from.out_dims[idx].shape != node_to.in_dims[idx].shape:
                    reshape = ReshapeNode(
                        self.unique_name(f'{node_from.name}_reshape{idx}'),
                        old_shape=node_from.out_dims[idx],
                        shape=node_to.in_dims[idx])
                    self.add_edge(NNEdge(from_node=node_from,
                                         from_idx=idx, to_node=reshape))
                    self.add_edge(
                        NNEdge(from_node=reshape, to_node=node_to, to_idx=idx))
                else:
                    self.add_edge(NNEdge(from_node=node_from,
                                         from_idx=idx, to_node=node_to, to_idx=idx))
        self.add_dimensions()

    @staticmethod
    def in_ipynb():
        try:
            return get_ipython() is not None # type: ignore
        except NameError:
            return False

    def show(self,
             nodes=None,
             show_constants=False,
             width=150) -> str:
        """ Show the structure of the graph

        Parameters
        ----------
            show_constants: bool, optional
                Include constants in report. Defaults to False.
            nodes: list, optional
                List of graph nodes of which you want a report, i.e. G.show([G[10]])
            width: int, optional
                Width in characters of the report. Defaults to 150 characters.

        Returns
        -------
            str:
                A table of the nodes in the graph
        """
        if isinstance(nodes, int):
            nodes = [self[nodes]]
        elif isinstance(nodes, NNNodeBase):
            nodes = [nodes]
        elif isinstance(nodes, list) and all(isinstance(n, int) for n in nodes):
            nodes = [self[n] for n in nodes]
        tab = GraphReporter(show_constants=show_constants).report(self, nodes)
        renderer = TextTableRenderer(width)
        tab.render(renderer)
        if (self.in_ipynb()):
            print(renderer.get_output())
        else:
            return renderer.get_output()

    def plot_mem_usage(
            self,
            normalized=False,
            tot_mem_usage=False,
            l2_size: int = None) -> None:
        """ Plots graph of memory usage of graph

        Parameters
        ----------
            normalized: bool, optional
                Normalize to 0 to 1 interval. Defaults to False.
            tot_mem_usage: bool, optional
                Show total memory usage. Defaults to False.
            l2_size: int, optional
                Actual L2 size. Defaults to None.
        """
        plot_graph_sizes(self, normalized=normalized,
                         tot_mem_usage=tot_mem_usage, l2_size=l2_size)

    def plot_stats_const_nodes(self, node: Union[NNNodeBase, str]) -> None:
        """ Plots mins, maxes, std and average of constants connected as inputs to node

        Parameters
        ----------
            node: Union[NNNodeBase, str]
                _description_

        Raises
        ------
            ValueError: _description_
            ValueError: _description_
        """
        if not isinstance(node, Node):
            try:
                node = self[node]
            except:
                raise ValueError(
                    f"Don't know what to do with node={node}, try a name a step or a node")
        if isinstance(node, ConstantInputNode):
            const_nodes = [node]
        else:
            const_nodes = [edge.from_node for edge in self.indexed_in_edges(
                node) if edge and isinstance(edge.from_node, ConstantInputNode)]
            if len(const_nodes) == 0:
                raise ValueError(f"No constant inputs to layer {node.name}")
        plot_stats_const_nodes(const_nodes)

    def qshow(
        self,
        nodes=None,
        step_start=None,
        step_stop=None,
        width=150
    ) -> str:
        """ Show the quantization of the graph

        Parameters
        ----------
            nodes: list, optional
                List of graph nodes of which you want a quantization report, i.e. G.qshow([G[10]])
            width: int, optional
                Width in characters of the report. Defaults to 150 characters.

        Returns
        -------
            str:
                A table of the node quantification
        """
        if isinstance(nodes, int):
            nodes = [self[nodes]]
        elif isinstance(nodes, NNNodeBase):
            nodes = [nodes]
        elif isinstance(nodes, list) and all(isinstance(n, int) for n in nodes):
            nodes = [self[n] for n in nodes]
        tab = QuantizationReporterV2().report(
            self, self.quantization, nodes, step_start, step_stop)
        renderer = TextTableRenderer(width)
        tab.render(renderer)
        if (self.in_ipynb()):
            print(renderer.get_output())
        else:
            return renderer.get_output()

    #pylint: disable=redefined-outer-name
    def draw(self,
             all_dims=False,
             filepath: str = None,
             view=True,
             expressions: Literal["quantized", "unquantized"] = None,
             quant_labels=False,
             exp_name_labels=False,
             fusions=False,
             nodes: Sequence[NNNodeBase] = None,
             all_nodes: bool = False,
             edge_heat: Sequence[int] = None):
        """ Draw the graph in a PDF file

        Parameters
        ----------
            all_dims: bool, optional
                Show dimensions of constant inputs. Defaults to False.
            filepath: str, optional
                Filename to save PDF to. If None a temporary file will be used. Defaults to None.
            view: bool, optional
                Launch the default PDF viewer to view file. Defaults to True.
            expressions: Literal["quantized", "unquantized"], optional
                Show fused piecewise expressions. If the graph is quantized and "quantized" is selected then
                the quantized version of the compiled piecewise expression will be shown. Defaults to False.
            quant_labels: bool, optional
                Instead of showing tensor dimensions on edges show the quantization information for the edge.
                Defaults to False.
            exp_name_labels: bool, optional
                Instead of showing expression op types show the internal names.
                Defaults to False.
            fusions: bool, optional
                Show all fusion internals (except expressions). Defaults to False.
            nodes: Sequence[NNNodeBase], optional
                List of nodes to draw. If None all nodes except constants to reduce the complexity of the displayed
                graph. Constants can be included by calling with nodes=graph.nodes().
            all_nodes: bool, optional
                shortcut for G.draw(nodes=G.nodes()), Defaults to False.
            edge_heat: Sequence[int], optional
                List of values to control color of output edges. The highter the value the hotter the color.
                One entry per node.

        Returns
        -------
            Union[Digraph, None]:
                If view is False or not set and the function is used in a Jupyter Notebook the DOT Digraph object is
                returned.
        """

        if (expressions == "quantized" or quant_labels) and not self.quantization:
            raise ValueError(
                "you cannot view quantization information since the graph is not quantized")
        if all_nodes:
            nodes=self.nodes()
        dot = DrawGraphReporter().report(self, nodes=nodes, all_dims=all_dims, filename=filepath, view=view,
                                         expressions=expressions, quant_labels=quant_labels, fusions=fusions,
                                         edge_heat=edge_heat, exp_name_labels=exp_name_labels)
        if not view:
            return dot

    @staticmethod
    def max_abs_err(
            tensors1: Sequence[Sequence[np.ndarray]],
            tensors2: Sequence[Sequence[np.ndarray]]):
        """  Output maximum absolute error 

        Parameters
        ----------
            tensors1: Sequence[Sequence[np.ndarray]]
                Tensors from execute
            tensors2: Sequence[Sequence[np.ndarray]]
                Tensors from execute

        Returns
        -------
            Sequence[np.float64]:
                Maximum absolute error
        """
        return ([
            np.max(
                (np.abs(t1[0].astype(np.float64) - t2[0].astype(np.float64))) if t1[0] is not None and
                t2[0] is not None and
                t1[0].shape == t2[0].shape else None) if len(t1) == 1 else [
                    (np.max(np.abs(t1e.astype(np.float64) - t2e.astype(np.float64)))
                     if t1e is not None and t2e is not None and t1e.shape == t2e.shape else None)
                for t1e, t2e in zip(t1, t2)]
            for t1, t2 in zip(tensors1, tensors2)])

    def print_performance(
            self,
            tensors1: Sequence[Sequence[np.ndarray]],
            tensors2: Sequence[Sequence[np.ndarray]]):
        """ Print network accuracy summary. Expects tensors 1 and 2 to be the execution
        results from float and dequantized execute.

        Parameters
        ----------
            tensors1: Sequence[Sequence[np.ndarray]]
                Output of float execution
            tensors2: Sequence[Sequence[np.ndarray]]
                Output of dequantized execution
        """
        qsnrs = self.qsnrs(tensors1, tensors2)
        qcos_sims = self.cos_sim(tensors1, tensors2)
        max_abs_err = self.max_abs_err(tensors1, tensors2)
        print(" Idx Name                      Err    Cos QSNR")
        for idx, (err, cos_sim, qsnr) in enumerate(list(zip(max_abs_err, qcos_sims, qsnrs))):
            if isinstance(err, list):
                err = err[0]
            if cos_sim < 0.99 or qsnr < 10:
                prob = " <---"
            else:
                prob = ""
            print(
                f"{idx:4d} {self[idx].op_name[0:20]:<20}: {err: 7.2F}  {cos_sim:.3f} {qsnr:4.0F}{prob}")

    @property
    def has_compressed_constants(self) -> bool:
        """Graph contains enabled compressed constants

        Returns
        -------
            bool:
                True if graph contains enabled compressed constants
        """
        return any(node.compressed_value and node.use_compressed for node in self.all_constants)

    def use_compressed(self, on_off=True):
        """Switch on and off compression on constant nodes that have compressed values"""
        for node in self.all_constants:
            if node.compressed_value:
                node.use_compressed = on_off

    def clear_compressed(self):
        """Remove all compression"""
        for node in self.all_constants:
            node.clear_compression()

    def compress_constant(
        self,
        node: ConstantInputNode,
        bits: int = None,
        min_qsnr: int = None,
        force_sparse=False,
        allow_sparse=True,
        clustering_algo: str = "kmeans"
    ):
        """Sets a constant node to be compressed

        Derives a lookup table for a constant node using bits bits. e.g. G.compress_constant(G['const1'], 5)
        will set const1 as compressed with 2^5 LUT entries.

        Please note: Not all autotiler kernels are compatible with constant compression so using this API
        may create graph configurations that will not generate properly. If you are targeting code generation use
        the :py:meth:`nntool.api.NNGraph.compress_constants` API.

        Parameters
        ----------
            node: ConstantInputNode
                Node to compress
            bits: int, optional
                Number of bits to use for LUT entry
            min_qsnr: int, optional
                Minimum QSNR to target
            force_sparse: bool, optional
                Force use of sparse bit. Defaults to False.
            allow_sparse: bool, optional
                Allow use of sparse bit. Defaults to True.

        Raises
        ------
            ValueError:
                Input is not a constant
        """
        if not isinstance(node, ConstantInputNode):
            raise ValueError("expecting a constant input node")
        if self.quantization and node.name in self.quantization:
            qtype = self.quantization[node.name].out_qs[0]
        else:
            qtype = None
        if min_qsnr is not None:
            if bits is not None:
                raise ValueError("one of bits or min_qsnr should be set")
            node.compress_value(qtype=qtype, min_qsnr=min_qsnr,
                                force_sparse=force_sparse, allow_sparse=allow_sparse, clustering_algo=clustering_algo)
        elif bits is not None:
            node.compress_value(
                qtype=qtype, bits=bits, force_sparse=force_sparse, allow_sparse=allow_sparse, clustering_algo=clustering_algo)
        else:
            raise ValueError("One of bits or min_qsnr should be specified")

    def compress_constants(
        self,
        node: Union[NNNodeBase, int, str],
        bits: int = None,
        min_qsnr: int = None,
        force_sparse=False,
        allow_sparse=True,
        clustering_algo: str = "kmeans"
    ):
        """ Compresses the constants of a node in a way compatible with the GAP Autotiler kernels

        Derives a lookup table for a constant node using bits numer of bits or number of bits necessary to maintain
        QSNR above min_qsnr (only one of the two should be supplied). Not all nodes can have their constants compressed.
        Currently this is restricted to Conv, Linear, MatMul or Recurrent Node types. On MatMul nodes the first constant
        input will be compressed.

        Parameters
        ----------
            node: Union[NNNodeBase, int, str]
                Filter node to compress weights. This should be a Conv, Linear, MatMul or RNN (LSTM, GRU, RNN) node.
                You can supply the name, step number or node instance.
            bits: int, optiona
                Number of bits to use for LUT entry
            min_qsnr: int, optiona
                Minimum QSNR to target
            force_sparse: bool, optiona
                Force use of sparse bit. Defaults to False.
            allow_sparse: bool, optiona
                Allow use of sparse bit. Defaults to True.

        Raises
        ------
            ValueError:
                Node type cannot be compressed or bits and min_qsnr are both specified
                or neither bits or min_qsnr are specified
            KeyError:
                Node step number or name is not valid
        """

        if isinstance(node, (int, str)):
            node = self[node]

        # if it is a reference unpack it
        if isinstance(node, NNNodeRef):
            node = node.node

        if not isinstance(node, CanCompressMixin):
            raise ValueError(
                f"{node.name} of type {node.op_name} cannot have weights compressed")

        node.compress_constants(
            self,
            bits=bits, min_qsnr=min_qsnr,
            force_sparse=force_sparse, allow_sparse=allow_sparse,
            clustering_algo=clustering_algo)

    @staticmethod
    def read_graph_state(graphpath: str) -> 'NNGraph':
        """Read a graph zip module created by write_graph_state.

        Parameters
        ----------
            graphpath: str
                path to archive file

        Returns
        -------
            NNGraph:
                Created graph
        """
#pylint: disable=no-member
        test_graph_module = zipimport.zipimporter(graphpath)
        graph_base = os.path.basename(graphpath)
        if graph_base.endswith('.zip'):
            graph_base = graph_base[:-len('.zip')]
        graph_mod = test_graph_module.load_module(graph_base)
        return getattr(graph_mod, graph_base)

    def write_graph_state(self, graphpath: str = None, build_settings=None) -> Tuple[Any]:
        """Save a graph along with all changes made and quantization.

        The zip file created by this method can be loaded with NNGraph.read_graph_state(path_to_file).

        The file is actually a zip module with a single module in it with the
        name of the basename of the supplied path without a .zip extension if any.
        The module contains a single element with the same name containing the
        imported graph.

        It can be imported like::
            >>> import sys
            >>> sys.path.insert(0, "/path_to_zip/mygraph.zip")
            >>> from mygraph import mygraph

        mygraph will now contain the imported NNGraph

        Parameters
        ----------
            graphpath: str, optional
                If provided a zip module of the graph along with its tensors is saved.
                Defaults to None.
            build_settings: dict, optional
                Override build settings in graph.settings.

        Returns
        -------
            Tuple[Any]:
                The python function used to create the graph and dictionary of the tensors.
        """

        if build_settings is None:
            build_settings = self.settings
        return dump_graph(self, graphpath=graphpath, build_settings=build_settings)

    def per_patch_split(
            self,
            in_node: Union[NNNodeBase, str],
            stop_node: Union[NNNodeBase, str],
            n_patches: int,
            separate_inputs=False
        ) -> Tuple[Any]:
        """This API implements the PerPatch inference described in this paper https://arxiv.org/abs/2110.15352
        It splits the input of a CNN into multiple patches and executes the graph on each patch before
        running the next. As described in the paper, this results in a much lower dynamic memory usage at the
        cost of a small number of Operations overhead.
        In the context of GAP chips, it might help reducing (or eliminating completely) the need of L3 RAM for
        dynamic tensors (external chip with big energy and latency cost).
        Differently from what is described in the paper, we only split into horizontal patches (the width of
        each patch is fixed). This simplify the tiling and memory layout solution.

        Parameters
        ==========
            - in_node: (Union[NNNodeBase, str])
                Input node to start patching
            - stop_node: (Union[NNNodeBase, str])
                Node where to stop the split process
            - n_patches: (int)
                number of horizontal patches in which the input will be split in
            - separate_inputs: (bool)
                If True, it splits the input into n_patches inputs. This will require to change the
                way the graph executes, you will need to change accordingly the data preparation.
                This option can result in less memory usage (the different inputs do not have to live
                the whole time and the memory space can be better reused).
                Default False

        NOTE: It has been tested on feed forward paths of CNNs.
        """
        ops_before = self.total_ops
        mem_usage_before = self.total_memory_usage
        if isinstance(in_node, str):
            in_node = self[in_node]

        if isinstance(stop_node, str):
            stop_node = self[stop_node]

        in_dim = deepcopy(self[stop_node.name].out_dims[0])
        axis = 0 #in_dim.order.index("h")
        stop_node_edges = self.out_edges(stop_node.name)
        overlap = get_overlap(self, stop_node)

        nodes_to_remo, last_nodes, first_nodes = \
            substitute_nodes_with_patches(
                self,
                in_node,
                stop_node=stop_node.name,
                n_patches=n_patches
            )

        # remove the nodes
        for node in nodes_to_remo:
            self.remove(node)

        # add new inputs with the proper sizes
        in_dim = Dim(shape=in_dim.shape, names=['h', 'w', 'c'], is_ordered=True)
        new_o_ds = []
        for i in range(n_patches):
            new_o_d = deepcopy(in_dim)
            new_o_d.h = math.ceil(new_o_d.h / n_patches)
            new_o_ds.append(new_o_d)
        new_o_ds[-1].h = (in_dim.h - new_o_d.h * (n_patches-1))
        input_sizes = [get_input_size(self, last_nodes[i], new_o_ds[i], first_nodes[i].name) for i in range(len(last_nodes))]

        # Add a slice node that from the original input creates the patches
        act_slices = []
        out_shapes = []
        start = 0
        for i, in_dim in enumerate(input_sizes):
            next_h = in_dim.h - overlap
            if i == 0 or i == (len(input_sizes) - 1):
                filtnode = get_filter_node(first_nodes[i])
                if filtnode is not None:
                    if i == 0:
                        next_h -= filtnode.padding.t
                    else:
                        next_h -= filtnode.padding.b

            act_slices.append(
                [[start, start + in_dim.h, 1], [0, in_dim.w, 1], [0, in_dim.c, 1]]
            )
            out_shapes.append([in_dim.h, in_dim.w, in_dim.c])
            start += next_h
        snode = SplitNode("SplitPatches", act_slices=act_slices, out_shapes=out_shapes, axis=0)
        self.add_node(snode)
        self.add_edge(NNEdge(in_node, snode))
        for i, node in enumerate(first_nodes):
            self.add_edge(NNEdge(snode, node, to_idx=0, from_idx=i))

        if self.quantization and self.quantization.get(in_node.name):
            in_qrec = self.quantization[in_node.name]
            in_q = in_qrec.out_qs[0]
            self.quantization[snode.name] = QRec(ktype=in_qrec.ktype, in_qs=[deepcopy(in_q)], out_qs=[deepcopy(in_q) for _ in range(snode.num_splits)])

        concat_node = ConcatNode("ConcatPatches", axis=axis)
        for i, node in enumerate(last_nodes):
            self.add_edge(NNEdge(node, concat_node, to_idx=i))

        for edge in stop_node_edges:
            self.add_edge(NNEdge(concat_node, edge.to_node, to_idx=edge.to_idx))

        if self.quantization and self.quantization.get(stop_node):
            in_qrec = self.quantization[stop_node]
            in_q = in_qrec.out_qs[0]
            self.quantization[concat_node.name] = QRec(ktype=in_qrec.ktype, in_qs=[deepcopy(in_q) for _ in range(n_patches)], out_qs=[deepcopy(in_q)])

        node = self.try_add_dimensions()
        while node is not None:
            if isinstance(node, (ExpressionFusionNode, BroadcastableNodeBase)):
                shapes = [in_dim.shape for in_dim in node.in_dims]
                max_len = max(len(shape) for shape in shapes)
                shapes = [[1] * (max_len - len(shape)) + shape for shape in shapes]
                res = []
                for vals in zip(*shapes):
                    elem = min(vals)
                    res.append(elem)
                inp_to_split = [i for i, a in enumerate(shapes) if a != res]
                idx_in_edges = self.indexed_in_edges(node)
                for i, inp_idx in enumerate(inp_to_split):
                    act_slices = [[[0, r, 1] for r in res]]
                    out_shapes = [res]
                    split_unused = SplitNode(
                        f"{node.name}_split_{i}",
                        act_slices=act_slices,
                        out_shapes=out_shapes,
                        axis=0
                    )
                    edge = idx_in_edges[inp_idx]
                    self.add_edge(NNEdge(edge.from_node, split_unused, to_idx=0))
                    self.remove_edge(edge)
                    self.add_edge(NNEdge(split_unused, node, to_idx=inp_idx))
                    if self.quantization and self.quantization.get(node.name):
                        in_qrec = self.quantization[node.name]
                        in_q = in_qrec.out_qs[0]
                        self.quantization[split_unused.name] = QRec(ktype=in_qrec.ktype, in_qs=[deepcopy(in_q)], out_qs=[deepcopy(in_q) for _ in range(split_unused.num_splits)])

            else:
                raise ValueError("Don;t know how to handle this case")
            new_node = self.try_add_dimensions()
            if new_node is not None and new_node == node:
                raise ValueError("Iterating too many times on the same node")
            node = new_node

        if separate_inputs:
            self.remove_nodes(node_from=snode, up=True, leave=False)

        ops_after = self.total_ops
        mem_usage_after = self.total_memory_usage
        print(f"Partial graph ported to patched mode:")
        print(f"# Operations: Before: {ops_before} -> After: {ops_after} ({((ops_after / ops_before) - 1) * 100:+.2f}%)")
        print(f"Mem Usage (in Items): Before: {mem_usage_before[0]} -> After: {mem_usage_after[0]} ({((mem_usage_after[0] / mem_usage_before[0]) - 1) * 100:+.2f}%)")

    def help_tflite(self):
        """
            Report the NNTool coverage on import TFLite operators
        """
        table, _, _ = help_tflite()
        if (self.in_ipynb()):
            print(table.draw())
        else:
            return table.draw()

    def help_onnx(self):
        """
            Report the NNTool coverage on import TFLite operators
        """
        table, _ = help_onnx()
        if (self.in_ipynb()):
            print(table.draw())
        else:
            return table.draw()

    def __getitem__(self, key: Union[str, int]) -> NNNodeBase:
        """ Get node parameters

        Parameters
        ----------
            key: Union[str, int]
                Either the node name or a node step number. Can be a slice.

        Returns
        -------
            NNNodeBase:
                The node selected or nodes if a slice.
        """
        if isinstance(key, (int, slice, np.integer)):
            return self.nodes_by_step_idx[key]
        return super().__getitem__(key)

    def __repr__(self) -> str:
        return f'NNGraph(name={self.name!r}, filename={self.filename!r})'


class NNSubgraphGraph(Graph):
    def __init__(self, **attr):
        super().__init__(**attr)
        self.steps = None
        self.liveness = None

    def add_dimensions(
        self,
    ):
        """Add dimensions to the graph and calculate execution order and liveness

        """
        self.steps = add_dimensions(self)
        self.liveness = calculate_liveness(
            self,
            self.steps)
