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
from copy import deepcopy
from itertools import chain, groupby
from operator import attrgetter

import numpy as np
from bfloat16 import bfloat16

from nntool.expressions.symbolic.iteration_space import IterationSpace
from nntool.expressions.symbolic.symbol import ConstantBufferBase
from nntool.generation.hidden_graph_mods import check_rnn_states, remove_nodes
from nntool.generation.at_types.constant_info import ConstantInfo
from nntool.generation.default_appl_main_template import DevVarName
from nntool.generation.gen_utils import ModelGenerationInternalError
# pylint: disable=wildcard-import,unused-wildcard-import
from nntool.generation.generators import *
from nntool.generation.generators.generator_helpers import NewGenerator
from nntool.generation.generators.helpers.global_names import *
from nntool.generation.hidden_graph_mods import (check_rnn_states, dup_graph,
                                                 remove_nodes)
from nntool.generation.input_tensor_descriptor import (InputTensorDescriptor,
                                                       RNNCopyStateDescriptor,
                                                       StridedInputDescriptor)
from nntool.generation.memory_device_info import (AT_L3_FLASH_DEVICE_INFO,
                                                  AT_L3_RAM_DEVICES,
                                                  MemoryDeviceInfo)
from nntool.generation.name_cache import NameCache
from nntool.graph.types import (ConcatNode, ConstantInputNode, CopyNode,
                                DSPNodeBase, ExpressionFusionNode,
                                FusionNodeBase, GRUNode, InputNode, LSTMNode,
                                OutputNode, QuantizeNode, RNNNode, RNNNodeBase,
                                SplitNode, TransposeNode)
from nntool.graph.types.tensor_shape import StackedEdgeMixin
from nntool.quantization.qtype import DTYPES, QType
from nntool.utils.memory_devices import MemoryConfiguration
from nntool.utils.slugify import variablize

from .at_types.gen_ctrl import gen_graph_ctrl, gen_kernel_ctrl
from .at_types.tc_arg_info import (GlobalArgInfo, InputArgInfo, LocalArgInfo,
                                   OutputArgInfo)
from .at_types.tensor_stack import TensorStack
from .autotiler_options import AUTO_TILER_OPTIONS, DEFAULT_GEN_OPTS
from .bindings import FunctionBindingList, GArgEdge, Imm
from .checksums import calc_value_checksum, checksum_func
from .code_block import CodeBlock
from .write_constants import write_constants

LOG = logging.getLogger(__name__)

CTYPE = {"int8": "signed char",
         "uint8": "unsigned char",
         "int16": "short int",
         "uint16": "unsigned short int",
         "int32": "int",
         "uint32": "unsigned int",
         "bfloat16": "f16a",
         "float16": "f16",
         "float32": "float"}


def dtype2ctype(val):
    if isinstance(val, np.ndarray):
        val = val.dtype
    if val == np.int8:
        return 'signed char'
    if val == np.uint8:
        return 'unsigned char'
    if val == np.int16:
        return 'signed short'
    if val == np.uint16:
        return 'unsigned short'
    if val == np.int32:
        return 'int'
    if val == np.uint32:
        return 'unsigned int'
    if val == np.float32 or val == np.float64:
        return 'float'
    if val == np.float16:
        return 'f16'
    if val == bfloat16:
        return 'f16a'
    assert False


def dtype2typesuffix(val):
    if isinstance(val, np.ndarray):
        val = val.dtype
    if val == np.int8:
        return ''
    if val == np.uint8:
        return 'U'
    if val == np.int16:
        return ''
    if val == np.uint16:
        return 'U'
    if val == np.int32:
        return ''
    if val == np.uint32:
        return 'U'
    if val == np.float64:
        return 'F'
    if val == np.float32:
        return 'F'
    if val == np.float16:
        return 'F'
    if val == bfloat16:
        return 'F'
    assert False


def dtype2fmtcode(val):
    if isinstance(val, np.ndarray):
        val = val.dtype
    if val == np.int8:
        return 'hhd'
    if val == np.uint8:
        return 'hhu'
    if val == np.int16:
        return 'hd'
    if val == np.uint16:
        return 'hu'
    if val == np.float64:
        return 'f'
    if val == np.float32:
        return 'f'
    if val == np.float16:
        return 'f'
    if val == bfloat16:
        return 'f'
    assert False

ALWAYS_GEN_AT_OPTIONS = []

class CodeGenerator(NewGenerator):
    def __init__(self, G, naming_convension, opts=None, process_rnn_states=False):
        super().__init__()
        if opts is None:
            opts = {}
        self.G = G
        # this generates a view of the graph with all nodes that are not needed during generation removed
        # Duplicate the graph. The new graph has the original nodes and edges but new sequences and maps
        # in the graph structure so updates will not be propagated to the original graph
        self.hidden_graph = dup_graph(G)
        # Process RNNs exposing their states. Only do this if an input has been provided.
        if process_rnn_states:
            self.extra_inputs, self.rnn_out_map = check_rnn_states(
                self.hidden_graph, self.G.quantization, opts.get('rnn_reset'))
        else:
            self.extra_inputs, self.rnn_out_map = [], {}
        # Now remove all the excluded nodes (except not used outputs). At this point the dimensions
        # of the graph MUST not be updated since the reshapes have been removed.
        remove_nodes(self.hidden_graph, lambda node: not isinstance(node, OutputNode) and node.exclude_from_generation)
        # Experimentation with removal of duplicate constants. This needs more exploration since
        # the tiling solutions may be different and in this case the constants must be duplicated
        # if their layout is changed. This needs to be added to the Autotiler.
        # rewire_duplicate_constants(self.hidden_graph, self.G.quantization)
        self.sorted_nodes = sorted(
            self.hidden_graph.nodes(), key=lambda node: node.step_idx)
        naming_convension.G = self.hidden_graph
        naming_convension.name_suffix = opts.get('gen_name_suffix', '')
        self.naming_convension = naming_convension
        self.name_cache = NameCache()
        self.bindings = []
        self.kernels = []
        self.globals = []
        self.stacked_tensors = []
        self.luts = {}
        self.locals = []
        self.inputs_by_name = {}
        self.expressions_kernel_cache = {}
        self.generator_cache = {}
        self.func_bindings = []
        self._globals_run = False
        self._has_constants = False
        self.include_files = ["CNN_Basic_Kernels.h"]
        self.opts = deepcopy(DEFAULT_GEN_OPTS)
        if opts is not None:
            self.opts.update(opts)
        if self.opts['include_project_header']:
            self.include_files.append(self.project_name + '.h')
        if self.opts['privileged_l3_flash_device']:
            if self.opts['privileged_l3_flash_device'] not in [n.memory_area for n in self.opts["memory_devices"].infos]:
                self.opts["memory_devices"].append(
                    MemoryDeviceInfo(
                        self.opts['privileged_l3_flash_device'],
                        self.opts["privileged_l3_flash_size"],
                        '{graphname}_L3_PrivilegedFlash',
                        filename='{graphname}_L3_PrivilegedFlash_Const.dat',
                        ext_managed=0)
                )
        # if any(step and step['node'].at_options.vcd_trace_on is not None
        #        for step in G.graph_state.steps):
        #     self.include_files.append('hal/gvsoc/gvsoc.h')
        self.initialize_globals()
        self._mainapp_inputs_gen = []
        self._mainapp_outputs_gen = []
        self._memory_configuration = None

    @property
    def output_nodes(self):
        for node in sorted(self.hidden_graph.outputs(), key=lambda node: node.name):
            if isinstance(node, OutputNode) and not node.not_used:
                yield node

    @property
    def input_nodes(self):
        for node in sorted(self.hidden_graph.inputs(), key=lambda node: node.name):
            if isinstance(node, InputNode):
                yield node

    @property
    def project_name(self):
        return self.naming_convension.get_project_name()

    @property
    def graph_name_suffix(self):
        return self.opts.get("graph_name_suffix", "CNN")

    @property
    def force_relu(self):
        return self.opts['AT_force_relu']

    def _flash_param(self, param):
        config = AT_L3_FLASH_DEVICE_INFO.get(self.opts["l3_flash_device"])
        if config is None:
            config = AT_L3_FLASH_DEVICE_INFO.get('AT_MEM_L3_DEFAULTFLASH')
        return config[param]

    @property
    def flash_ext_addr(self):
        return self._flash_param('ext_addr')

    @property
    def flash_fs_pointer(self):
        return self._flash_param('fs_type')

    @property
    def has_constants(self):
        self.initialize_globals()
        return self._has_constants

    @property
    def globals_decl(self):
        self.initialize_globals()
        return self.globals

    def get_edge_name(self, eparams):
        return self.name_cache[eparams]['edge']

    def get_node_name(self, params, target):
        try:
            return self.name_cache[params][target]
        except KeyError as ex:
            raise ModelGenerationInternalError(
                f"Name Cache: {params.name} {target} not found") from ex

    def set_memory_configuration(self, config: MemoryConfiguration):
        self._memory_configuration = config

    @property
    def memory_configuration(self) -> MemoryConfiguration:
        return self._memory_configuration

    def generate_vfs_config_vars(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        if self._memory_configuration:
            self._memory_configuration.get_memory_devcfg(code_block)
        return str(code_block)

    def get_ext_priviledged_flash_device(self):
        if self._memory_configuration:
            flash_area = self._memory_configuration.get_priviledged_flash()
            if flash_area and flash_area.externally_managed:
                return flash_area
            return None
        else:
            if self.opts.get('privileged_l3_flash_ext_managed') and self.opts.get('privileged_l3_flash_device'):
                return self.opts.get('privileged_l3_flash_device')
            return None

    def get_ext_flash_device(self):
        if self._memory_configuration:
            flash_area = self._memory_configuration.get_flash()
            if flash_area and flash_area.externally_managed:
                return flash_area
            return None
        else:
            if self.opts.get('l3_flash_ext_managed') and self.opts.get('l3_flash_device'):
                return self.opts.get('l3_flash_device')
            return None

    def memory_device_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        if self._memory_configuration:
            self._memory_configuration.get_memory_devices(code_block)
        else:
            self.opts['memory_devices'].set_l2_ram_ext_managed(
                self.opts['l2_ram_ext_managed'])
            self.opts['memory_devices'].set_l3_ram_ext_managed(self.opts['l3_ram_ext_managed'],
                                                            self.opts['l3_ram_device'])
            self.opts['memory_devices'].set_l3_flash_ext_managed(self.opts['l3_flash_ext_managed'],
                                                                self.opts['l3_flash_device'], 3)
            if self.opts['privileged_l3_flash_device']:
                self.opts['memory_devices'].set_l3_flash_ext_managed(self.opts['privileged_l3_flash_ext_managed'],
                                                                    self.opts['privileged_l3_flash_device'], 4)

            self.opts['memory_devices'].gen(self.G, code_block)
        return str(code_block)

    def options_type_generator(self, option_type, code_block):
        if option_type == 'kernel':
            gen_ctrl = gen_kernel_ctrl
        else:
            gen_ctrl = gen_graph_ctrl

        for option in filter(lambda x: x['type'] == option_type, AUTO_TILER_OPTIONS):
            opt_name = option['name']
            opt_l_name = opt_name.lower()
            if self.opts[opt_l_name] != option['default'] or opt_l_name in ALWAYS_GEN_AT_OPTIONS:
                gen_ctrl('AT_' + opt_name, self.opts[opt_l_name], code_block)

    def options_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        self.options_type_generator('kernel', code_block)
        self.options_type_generator('graph', code_block)
        return str(code_block)

    def binding_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        for binding in self.bindings + self.func_bindings:
            binding.gen_bindings(self, code_block)
        return str(code_block)

    @staticmethod
    def get_output(G, eparams):
        oedges = G.indexed_out_edges(eparams.creating_node.name)[
            eparams.creating_node_idx]
        if len(oedges) != 1 or not isinstance(oedges[0].to_node, OutputNode):
            return None
        return oedges[0]

    def initialize_stacks(self):
        stacked_nodes = {stack: tuple(elems)
                         for stack, elems in groupby(
                             (node for node in self.hidden_graph.nodes()
                              if (isinstance(node, StackedEdgeMixin) and node.no_model_code)),
                             attrgetter('stack'))}        
        nodes_to_create = (stacked_nodes.get(None, tuple()) +
                           tuple(stack.primary_node for stack in stacked_nodes.keys() if stack is not None))
        unused_num = 0
        for primary_node in nodes_to_create:
            if not primary_node.stack:
                if isinstance(primary_node, SplitNode):
                    cstack_name = self.name_cache[self.hidden_graph.indexed_in_edges(primary_node)[0].params]['edge']
                    out_edges = self.hidden_graph.indexed_out_edges(primary_node)
                    celem_names = [self.name_cache[bundle[0].params]['edge'] for bundle in out_edges]
                    stack = TensorStack(cstack_name, celem_names)
                    qrec = self.G.quantization[primary_node.name]
                    if primary_node.has_overlaps:
                        for idx, edges in enumerate(out_edges):
                            offset = np.prod([
                                sl[0] if dim_idx == primary_node.axis else sl[1] - sl[0]
                                for dim_idx, sl in enumerate(primary_node.act_slices[idx])]) * qrec.out_qs[idx].length
                            if (len(edges) == 1 and isinstance(edges[0].to_node, OutputNode) and
                                edges[0].to_node.not_used):
                                stack.set_unused(
                                    celem_names[idx],
                                    np.prod(primary_node.out_dims[idx].shape) * qrec.out_qs[idx].length)
                            else:
                                stack.set_used(
                                    celem_names[idx],
                                    np.prod(primary_node.out_dims[idx].shape) * qrec.out_qs[idx].length,
                                    offset)
                    else:
                        for idx, edges in enumerate(out_edges):
                            if (len(edges) == 1 and isinstance(edges[0].to_node, OutputNode) and
                                edges[0].to_node.not_used):
                                stack.set_unused(celem_names[idx], np.prod(
                                    primary_node.out_dims[idx].shape) * qrec.out_qs[idx].length)

                else:
                    cstack_name = self.name_cache[self.hidden_graph.indexed_out_edges(primary_node)[0][0].params]['edge']
                    celem_names = [
                        self.name_cache[edge.params]['edge']
                        for edge in self.hidden_graph.indexed_in_edges(primary_node.name)]
                    stack = TensorStack(cstack_name, celem_names)
            else:
                all_nodes = primary_node.stack.nodes if primary_node.stack else [primary_node]
                # is there a primary edge. There may not be.
                primary_segment = primary_node.stack.primary_segment
                if primary_segment is None:
                    cstack_name = f"{self.name_cache[primary_node]['node']}_not_used"
                    eparams = None

                    qrec = self.G.quantization[primary_node.name]
                    out_q = qrec.out_qs[0]

                    self.locals.append(LocalArgInfo(
                        out_q.ctype, cstack_name, self.opts['default_local_location'], self.opts['default_local_location']))
                else:
                    if primary_segment.direction == "in":
                        eparams = self.hidden_graph.indexed_in_edges(primary_segment.node)[primary_segment.idx].params
                    else:
                        eparams = self.hidden_graph.indexed_out_edges(primary_segment.node)[primary_segment.idx][0].params
                    cstack_name = self.name_cache[eparams]['edge']
                celem_names = {self.name_cache[edge.params]['edge']: (node, edge, "up") 
                                  for node in all_nodes for edge in self.hidden_graph.indexed_in_edges(node)
                                  if edge.params != eparams}
                celem_names.update({self.name_cache[bundle[0].params]['edge']: (node, bundle[0], "down")
                                   for node in all_nodes for bundle in self.hidden_graph.indexed_out_edges(node)
                                   if bundle[0].params != eparams})
                stack = TensorStack(cstack_name, list(celem_names.keys()))
                for cedge_name, (node, edge, direction) in celem_names.items():
                    if direction == "up":
                        seg = primary_node.stack.input_seg(node, edge.to_idx)
                    else:
                        seg = primary_node.stack.output_seg(node, edge.from_idx)
                    stack.set_used(cedge_name, seg.end - seg.start, seg.start)
            self.stacked_tensors.append(stack)

    def local_generator(self, indent=0):
        edges = set(edge.params for edge in self.hidden_graph.edges())
        sorted_edges = list(edges)
        sorted_edges.sort(key=lambda eparams: eparams.creating_step)
        for eparams in sorted_edges:
            if eparams.edge_type == "out":
                # The edge was marked as an output so find the real output edge
                oedges = self.hidden_graph.indexed_out_edges(eparams.creating_node.name)[
                    eparams.creating_node_idx]
                oedges = list(filter(lambda edge: isinstance(
                    edge.to_node, OutputNode), oedges))
                if not oedges:
                    raise ModelGenerationInternalError(
                        f'output edge created by {eparams.creating_node.name}:{eparams.creating_node_idx} '
                        f'is not connected to an output - {" ".join(edge.to_node.name for edge in oedges)}')
                if len(oedges) > 1:
                    raise ModelGenerationInternalError(
                        f'output edge created by {eparams.creating_node.name}:{eparams.creating_node_idx} '
                        f'is connected to more than one output - {" ".join(edge.to_node.name for edge in oedges)}')

                rin_eparams = oedges[0].params
                self.name_cache.set(eparams, 'edge', rin_eparams.name)
                continue

            cname = self.naming_convension.get_edge_name(eparams.creating_node,
                                                         eparams.creating_step,
                                                         eparams.edge_type,
                                                         eparams.edge_order)

            qrec = self.G.quantization[eparams.creating_node.name]
            out_q = qrec.out_qs[eparams.creating_node_idx]
            self.name_cache.set(eparams, 'edge', cname)
            if isinstance(eparams.creating_node, ConstantInputNode):
                cnode = eparams.creating_node
                if cnode.is_constant or cnode.is_global or out_q.attr.dont_generate_value:
                    continue
            elif eparams.edge_type != "in_out" or eparams.is_alias:
                continue
            elif isinstance(eparams.creating_node, RNNNodeBase) and eparams.creating_node_idx > 0:
                # RNN outputting states need to reuse them (creating potential circles)
                continue

            home_location = eparams.creating_node.at_options.out_home_mem_loc \
                if eparams.creating_node.at_options.out_home_mem_loc \
                is not None else self.opts['default_local_location']
            exec_location = eparams.creating_node.at_options.out_exec_mem_loc \
                if eparams.creating_node.at_options.out_exec_mem_loc \
                is not None else self.opts['default_local_location']

            self.locals.append(LocalArgInfo(
                out_q.ctype, eparams.name, home_location, exec_location))

        self.initialize_stacks()
        code_block = CodeBlock(starting_indent=indent)
        if len(self.locals) > 0:
            code_block.write("CArgs({},", len(self.locals))
        else:
            code_block.write("CArgs(0")
        code_block.indent()
        for idx, local_def in enumerate(self.locals):
            code_block.write(
                f'{local_def}{"," if idx < (len(self.locals) - 1) else ""}')
        code_block.deindent()
        code_block.write(")")
        return str(code_block)

    def stack_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        if len(self.stacked_tensors) != 0:
            code_block.comment(
                "Stacked tensors for concats and splits")
            for stacked_tensor in self.stacked_tensors:
                stacked_tensor.write(code_block)
        return str(code_block)

    def initialize_globals(self):
        if not self._globals_run:
            self._globals_run = True
            self.generate_inputs()
            inputs_len = len(self.globals)
            self.generate_constants()
            self._has_constants = len(self.globals) != inputs_len
            self.generate_outputs()

    def global_generator(self, indent=0):
        self.initialize_globals()
        code_block = CodeBlock(starting_indent=indent + 1)
        if self.globals:
            code_block.write(f"CArgs({len(self.globals)},")
        else:
            code_block.write(f"CArgs(0")
        code_block.indent()
        for idx, global_def in enumerate(self.globals):
            if global_def.comment is not None:
                code_block.comment(global_def.comment)
            code_block.write(
                f'{global_def}{"," if idx < (len(self.globals) - 1) else ""}')

        code_block.deindent()
        code_block.write(")")
        return str(code_block)

    def generate_outputs(self):
        outputs = set()
        for node in self.output_nodes:
            qrec = self.G.quantization[node.name]
            for edge in self.hidden_graph.in_edges(node.name):
                if isinstance(edge.from_node, (RNNNodeBase, )) and edge.from_idx > 0:
                    continue
                eparams = edge.params
                if eparams in outputs:
                    continue
                eparams.edge_type = "out"
                outputs.add(eparams)
                if node.not_used:
                    continue
                eparams = edge.params
                self.globals.append(
                    OutputArgInfo(qrec.in_qs[edge.to_idx].ctype, eparams.name,
                                  edge.to_node.at_options.out_home_mem_loc
                                  if edge.to_node.at_options.out_home_mem_loc
                                  is not None else self.opts['default_output_home_location'],
                                  edge.to_node.at_options.out_home_mem_loc
                                  if edge.to_node.at_options.out_home_mem_loc
                                  is not None else self.opts['default_output_exec_location'],
                                  allocate=node.at_options.allocate,
                                  extern_output_pointer=node.at_options.extern_output_pointer))

    def sorted_nodes_and_fusions(self):
        for node in self.sorted_nodes:
            if isinstance(node, FusionNodeBase) and node.quantize_internals:
                for fnode in node.contained_nodes():
                    yield node, fnode
            yield node, None

    def generate_constants(self):
        constant_buffers = set()
        for pnode, fnode in self.sorted_nodes_and_fusions():
            if fnode:
                anode = fnode
                nid = (pnode.name, fnode.name)
            else:
                anode = pnode
                nid = pnode.name
            qrec = self.G.quantization.get(nid)
            if qrec is None:
                raise ValueError(f"Quantization record not found for node {nid}")
            for extra_binding in qrec.extra_bindings:
                if isinstance(extra_binding, ConstantBufferBase):
                    constant_buffers.add(extra_binding)
            self.new_execute_phase(
                "globals", anode, qrec, pnode, fnode, break_on_true=True)
        for buff in constant_buffers:
            file_name = f"{buff.name}.tensor"
            qtype = QType(dtype=buff.dtype, q=0)
            const_info = ConstantInfo(file_name, qtype, contents=buff.value,
                                      numeric_format="fixed")
            self.globals.append(GlobalArgInfo(qtype.ctype, buff.name,
                                              self.opts['default_global_home_location'],
                                              self.opts['default_global_exec_location'],
                                              const_info=const_info))

    def generate_inputs(self):
        inputs = set()
        for node in self.input_nodes:
            qrec = self.G.quantization[node.name]
            for edge in self.hidden_graph.out_edges(node.name):
                eparams = edge.params
                if eparams in inputs:
                    continue
                inputs.add(eparams)
                self.globals.append(
                    InputArgInfo(
                        qrec.out_qs[edge.from_idx].ctype, edge.params.name,
                        eparams.creating_node.at_options.out_home_mem_loc
                        if eparams.creating_node.at_options.out_home_mem_loc
                        is not None else self.opts['default_input_home_location'],
                        eparams.creating_node.at_options.out_home_mem_loc
                        if eparams.creating_node.at_options.out_home_mem_loc
                        is not None else self.opts['default_input_exec_location'],
                        allocate=node.at_options.allocate,
                        extern_input_pointer=node.at_options.extern_input_pointer))

    def cnn_includes_generator(self):
        includes = []
        if any(qrec.ktype == "scaled" for qrec in self.G.quantization.values()):
            includes.append('"CNN_Generators_SQ8.h"')
            if self.G.has_rnn(ktype='scaled'):
                includes.append('"RNN_Generators_SQ8.h"')
        if any(qrec.ktype == "symmetric" for qrec in self.G.quantization.values()):
            includes.append('"CNN_Generators.h"')
        if any(qrec.ktype == "float" for qrec in self.G.quantization.values()):
            includes.append('"CNN_Generators_fp16.h"')
            if self.G.has_rnn(ktype='float'):
                includes.append('"RNN_Generators_fp16.h"')
        if any(qrec.cache.get('ne16') for qrec in self.G.quantization.values()):
            includes.append('"CNN_Generators_NE16.h"')
            if self.G.has_rnn(ne16=True):
                includes.append('"RNN_Generators_NE16.h"')
                includes.append('"RNN_Generators_NE16_v2.h"')
        if self.G.has_resizer:
            includes.append('"ResizeGenerator.h"')
        return "".join(["#include %s\n" % include for include in includes])

    def cnn_kernels(self):
        kernels = []
        if any(qrec.ktype == "scaled" for qrec in self.G.quantization.values()):
            kernels.append("\"CNN_BasicKernels_SQ8.h\"")
        if any(qrec.ktype == "symmetric" for qrec in self.G.quantization.values()):
            kernels.append("\"CNN_BasicKernels.h\"")
        if any(qrec.ktype == "float" for qrec in self.G.quantization.values()):
            kernels.append("\"CNN_BasicKernels_fp32.h\"")
            kernels.append("\"CNN_BasicKernels_f16.h\"")
            kernels.append("\"CNN_BasicKernels_f16a.h\"")
        if any(qrec.cache.get('ne16') for qrec in self.G.quantization.values()):
            kernels.append('\"CNN_BasicKernels_NE16.h\"')
            if '\"CNN_BasicKernels_SQ8.h\"' not in kernels:
                kernels.append('\"CNN_BasicKernels_SQ8.h\"')
            if self.G.has_rnn(ne16=True):
                kernels.append('"RNN_BasicKernels_NE16.h"')
                kernels.append('"RNN_BasicKernels_NE16_v2.h"')
        return kernels

    def extra_includes_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        if self.G.has_ssd_postprocess:
            if any(qrec.ktype == "float" for qrec in self.G.quantization.values()):
                code_block.write("#include \"SSD_Generators_fp16.h\"")
            code_block.write("#include \"SSD_Generators.h\"")
        if self.G.has_dsp:
            code_block.write("#include \"DSP_Generators.h\"")
        if self.G.has_isp:
            code_block.write("#include \"ISP_Generators.h\"")
        code_block.write("#include \"CNN_Copy_Generators.h\"")
        return str(code_block)

    def used_filenames(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        # put project settings first so that float type is picked up
        kernels = ['"at_api.h"', f'"{self.project_name}.h"']
        kernels.extend(self.cnn_kernels())
        if self.G.has_ssd_postprocess:
            # if any(qrec.ktype == "float" for qrec in self.G.quantization.values()):
            #     kernels.append("\"SSD_BasicKernels_fp16.h\"")
            kernels.append("\"SSD_BasicKernels.h\"")
        if self.G.has_resizer:
            kernels.append("\"ResizeBasicKernels.h\"")
        if self.G.has_expressions:
            kernels.append('"CNN_BasicKernels_SQ8.h"')

        kernels.append(f'"{self.opts["basic_kernel_header_file"]}"')

        if self.G.nodes(node_classes=(CopyNode,)):
            kernels.append("\"CNN_Copy.h\"")
        if self.G.has_dsp:
            # kernels.append("\"DSP_Lib.h\"")
            kernels.append("\"DspLib.h\"")
        if self.G.has_isp:
            kernels.append("\"ISP_BasicKernels.h\"")

        code_block.write("SetUsedFilesNames(0, {}, {});",
                         len(kernels), str(', '.join(kernels)))
        return str(code_block)

    def extra_includes_kernels(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        code_block.write("\"CNN_Copy_Generators.h\"")
        return str(code_block)

    def get_node_cname(self, node):
        cname = self.name_cache.get(node, 'node')
        if not cname:
            cname = self.naming_convension.get_node_name(
                node.name, node.step_idx, node) if not node.node_cname else node.node_cname
            self.name_cache.set(node, 'node', cname)
        return cname

    def kernel_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        for node in self.sorted_nodes:
            name = node.name
            cname = self.get_node_cname(node)
            # if node.at_options.vcd_trace_on is not None:
            #     self.add_vcd_trace_binding(cname, node.at_options.vcd_trace_on)
            self.name_cache.set(node, 'node', cname)
            in_eparams = []
            for edge in self.hidden_graph.indexed_in_edges(name):
                if edge is None:
                    in_eparams.append(None)
                elif isinstance(edge.from_node, RNNNodeBase) and edge.from_idx > 0:
                    rnn_inedges = self.hidden_graph.indexed_in_edges(edge.from_node.name)
                    if isinstance(edge.from_node, LSTMNode):
                        in_eparams.append(rnn_inedges[edge.from_node.INPUT_NAMES.index('i_state' if edge.from_idx == 1 and edge.from_node.output_h_state else 'c_state')].params)
                    elif isinstance(edge.from_node, GRUNode):
                        in_eparams.append(rnn_inedges[edge.from_node.INPUT_NAMES.index('h_state')].params)
                    elif isinstance(edge.from_node, RNNNode):
                        in_eparams.append(rnn_inedges[edge.from_node.INPUT_NAMES.index('i_state')].params)
                else:
                    in_eparams.append(edge.params)

            # in_eparams = [edge.params if edge else None
            #               for edge in self.hidden_graph.indexed_in_edges(name)]
            out_eparams = [edge_bundle[0].params if edge_bundle else None
                           for edge_bundle in self.hidden_graph.indexed_out_edges(name)]
            if isinstance(node, RNNNodeBase) and len(out_eparams) > 1:
                if isinstance(node, LSTMNode):
                    out_eparams[1] = deepcopy(in_eparams[node.INPUT_NAMES.index('i_state')])
                    if len(out_eparams) > 2:
                        out_eparams[2] = deepcopy(in_eparams[node.INPUT_NAMES.index('c_state')])
                elif isinstance(node, GRUNode):
                    out_eparams[1] = deepcopy(in_eparams[node.INPUT_NAMES.index('h_state')])
            try:
                qrec = self.G.quantization[node.name]
            except KeyError as err:
                LOG.error("Quantization record not found for node %s", node.name)
                raise err
            if node.exclude_from_generation:
                continue
            elif isinstance(node, (InputNode, OutputNode)):
                continue
            elif isinstance(node, ConstantInputNode) and node.no_model_code:
                # constants that are initializers need to do a binding
                self.new_execute_phase("bindings", node, qrec,
                                       in_eparams, out_eparams, cname, break_on_true=True)
            elif not isinstance(node, (ConcatNode, SplitNode)) or not node.no_model_code:
                self.new_execute_phase("bindings", node, qrec,
                                       in_eparams, out_eparams, cname, break_on_true=True)
                if not self.new_execute_phase("kernels", node, qrec,
                                              in_eparams, out_eparams,
                                              cname, break_on_true=True):
                    raise NotImplementedError("Don't know how to generate kernel for parameter type "
                                              f"{node.name} {node.CLS_OP_NAME}. "
                                              "Perhaps you need to run fusions -a expression_matcher.")

            # if self.opts['generate_checksums']:
            #     if last_node_was_input:
            #         self.add_checksum_binding(cname, name, step_idx, in_eparams, True)
            #     self.add_checksum_binding(cname, name, step_idx, out_eparams, False)
        for kernel in self.kernels:
            kernel.code(code_block)
        return str(code_block)

    def add_vcd_trace_binding(self, cname, enable):
        self.func_bindings.append(
            FunctionBindingList(cname,
                                "gv_vcd_configure",
                                Imm(1 if enable else 0),
                                Imm(0),
                                before=True))

    def add_checksum_binding(self, cname, name, step_idx, eparams, before):
        node = self.hidden_graph[name]
        if before:
            size = node.in_dims[0].size()
        else:
            size = node.out_dims[0].size()
        self.bindings.append(
            FunctionBindingList(cname,
                                checksum_func(self.hidden_graph, name),
                                Imm(step_idx),
                                Imm(calc_value_checksum(
                                    self.hidden_graph, name)),
                                GArgEdge(eparams[0]),
                                Imm(size),
                                before=before)
        )

    def write_constants(self, tensor_directory=None):
        write_constants(
            self.globals, tensor_directory=tensor_directory)

    def load_basic_kernel_library(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        if any(qrec.ktype == "scaled" for qrec in self.G.quantization.values()):
            code_block.write("LoadCNN_SQ8_Library();")
            if self.G.has_rnn(ktype='scaled'):
                code_block.write("Load_RNN_SQ8_Library();")
            if self.G.has_ssd_postprocess:
                code_block.write("LoadSSDLibrary();")
        if any(qrec.ktype == "symmetric" for qrec in self.G.quantization.values()):
            code_block.write("LoadCNNLibrary();")
        if any(qrec.ktype == "float" for qrec in self.G.quantization.values()):
            code_block.write("LoadCNNLibrary_fp16();")
            if self.G.has_rnn(ktype='float'):
                code_block.write("LoadRNN_fp16_Library();")
            if self.G.has_ssd_postprocess:
                code_block.write("LoadSSDLibrary_fp16();")
        if any(qrec.cache.get('ne16') for qrec in self.G.quantization.values()):
            # We need to ensure that also LoadCNN_SQ8_Library is called
            code_block.write("LoadCNN_NE16_SQ8_Library();")
            if self.G.has_rnn(ne16=True):
                code_block.write("Load_RNN_NE16_Library();")
                code_block.write("Load_RNN_NE16v2_Library();")
        if self.G.has_resizer:
            code_block.write("LoadResizeLibrary();")
        if self.G.nodes(node_classes=(CopyNode, QuantizeNode, TransposeNode)):
            code_block.write("LoadCNN_Copy_Library();")
        if self.G.has_dsp:
            if self.G.old_dsp_lib:
                code_block.write("LoadMFCCLibrary();")
            else:
                code_block.write("LoadDSPLibrary();")
        if self.G.has_isp:
            code_block.write("LoadISPLibrary();")

        return str(code_block)

    def header_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        for node in self.sorted_nodes:
            cname = self.name_cache[node]['node']
            qrec = self.G.quantization[node.name]
            code_block.comment(cname)
            if any(qrec.ktype == "scaled" for qrec in self.G.quantization.values()):
                code_block.write("#define {}_{}_OUT_SCALE\t{}".format(
                    variablize(self.G.name), cname, qrec.out_qs[0].scale[0]))
                qscales, qnorms, zero_point = qrec.out_qs[0].get_quantized_scale(
                )
                code_block.write(
                    "#define {}_{}_OUT_QSCALE\t{}".format(variablize(self.G.name), cname, qscales[0]))
                code_block.write(
                    "#define {}_{}_OUT_QNORM\t{}".format(variablize(self.G.name), cname, qnorms[0]))
                code_block.write(
                    "#define {}_{}_OUT_ZERO_POINT\t{}".format(variablize(self.G.name), cname, zero_point[0]))

            if any(qrec.ktype == "symmetric" for qrec in self.G.quantization.values()):
                for out_q in qrec.out_qs:
                    code_block.write("#define {}_{}_Q\t{}".format(
                        variablize(self.G.name), cname, out_q.q))
        return str(code_block)

    def expressions_kernel_header_includes_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        code_block.write("#include \"{0}\"",
                         self.opts['basic_kernel_header_file'])
        return str(code_block)

    def expressions_foreach_basic_kernel(self):
        for node in self.hidden_graph.all_expressions:
            basic_kernel = self.expressions_kernel_cache.get(node)
            if not basic_kernel:
                qrec = self.G.quantization[node.name]
                basic_kernel = IterationSpace(qrec.cache['qfunc_col'],
                                              constants=[
                                                  inp.name for inp in node.constant_inputs],
                                              ops=node.compute_load())
                self.expressions_kernel_cache[node] = basic_kernel
            yield node, basic_kernel

    def expressions_foreach_custom_act_kernel(self):
        seen_keys = set()
        for node in self.G.nodes(node_classes=FusionNodeBase):
            if not node.quantize_internals:
                continue
            expressions = node.subgraph.nodes(
                node_classes=ExpressionFusionNode)
            if not expressions:
                continue
            expression = expressions[0]
            qrec = self.G.quantization[(node.name, expression.name)]
            qfunc = qrec.cache['qfunc_col']
            kernel_key = qfunc.infos[0] if qfunc.infos else expression
            if kernel_key in seen_keys:
                continue
            seen_keys.add(kernel_key)
            basic_kernel = self.expressions_kernel_cache.get(kernel_key)
            if not basic_kernel:
                basic_kernel = IterationSpace(qfunc, ops=node.compute_load())
                self.expressions_kernel_cache[kernel_key] = basic_kernel
            yield kernel_key, basic_kernel

    def expressions_kernel_source_generator(self):
        code_block = CodeBlock(starting_indent=0)
        for node in self.sorted_nodes:
            cname = self.name_cache[node]['node']
            qrec = self.G.quantization[node.name]
            self.new_execute_phase(
                "custom_basic_kernel", node, qrec, cname, break_on_true=True, code=code_block)
        for node, basic_kernel in self.expressions_foreach_basic_kernel():

            func_name, arg_name = self.expressions_get_names(node)
            basic_kernel.gen_function(func_name,
                                      arg_name,
                                      code=code_block)
            code_block.write('')
        for kernel_key, basic_kernel in self.expressions_foreach_custom_act_kernel():
            func_name = kernel_key.name
            arg_name = f'{kernel_key.name}_args_t'
            basic_kernel.gen_custom_act_function(func_name,
                                                 arg_name,
                                                 code=code_block)
            code_block.write('')
        return str(code_block)

    def expressions_kernel_types_generator(self):
        code_block = CodeBlock(starting_indent=0)
        for node in self.sorted_nodes:
            cname = self.name_cache[node]['node']
            qrec = self.G.quantization[node.name]
            self.new_execute_phase(
                "custom_basic_types", node, qrec, cname, break_on_true=True, code=code_block)
        for node, basic_kernel in self.expressions_foreach_basic_kernel():
            _, arg_name = self.expressions_get_names(node)
            basic_kernel.gen_kernel_arg_typedecl(arg_name, code=code_block)
            code_block.write('')
        for kernel_key, basic_kernel in self.expressions_foreach_custom_act_kernel():
            arg_name = f'{kernel_key.name}_args_t'
            basic_kernel.gen_custom_act_kernel_arg_typedecl(
                arg_name, code=code_block)
            code_block.write('')
        return str(code_block)

    def expressions_kernel_includes_generator(self):
        code_block = CodeBlock(starting_indent=0)
        for node in self.sorted_nodes:
            cname = self.name_cache[node]['node']
            qrec = self.G.quantization[node.name]
            self.new_execute_phase(
                "custom_basic_includes", node, qrec, cname, break_on_true=True, code=code_block)
        if self.G.has_expressions:
            includes = set.union(*[basic_kernel.assignments.c_header_set for node,
                                   basic_kernel in chain(
                                       self.expressions_foreach_basic_kernel(),
                                       self.expressions_foreach_custom_act_kernel())
                                   ])
            for include in includes:
                code_block.write('#include {}', include)
        return str(code_block)

    def expressions_kernel_prototypes_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        for node in self.hidden_graph.all_expressions:
            func_name, arg_name = self.expressions_get_names(node)
            code_block.write("void {}({} *Args);", func_name, arg_name)
            code_block.write('')
        for kernel_key, _ in self.expressions_foreach_custom_act_kernel():
            func_name = kernel_key.name
            arg_name = f'{kernel_key.name}_args_t'
            code_block.write("void {}({} *Args);", func_name, arg_name)
            code_block.write('')
        return str(code_block)

    def expressions_get_names(self, node):
        name_suffix = self.opts.get('gen_name_suffix', '')
        if name_suffix:
            name_suffix = f"_{name_suffix}"
        return f"s{node.step_idx}{name_suffix}_kernel", f"s{node.step_idx}{name_suffix}_kernel_args_t"

    def expressions_kernel_load_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        code_block.write("{0}", "void load_expressions_kernels() {")
        code_block.indent()
        for node in self.sorted_nodes:
            qrec = self.G.quantization[node.name]
            self.new_execute_phase(
                "custom_basic_model", node, qrec, "", break_on_true=True, code=code_block)

        for node, basic_kernel in self.expressions_foreach_basic_kernel():
            func_name, arg_name = self.expressions_get_names(node)
            basic_kernel.gen_kernel_model(func_name, arg_name, code=code_block)
        for kernel_key, basic_kernel in self.expressions_foreach_custom_act_kernel():
            func_name = kernel_key.name
            arg_name = f'{kernel_key.name}_args_t'
            basic_kernel.gen_custom_act_kernel_model(
                func_name, arg_name, code=code_block)
        code_block.deindent()
        code_block.write("{0}", "}\n\n")
        return str(code_block)

    def load_expressions_library(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        code_block.write("load_expressions_kernels();")
        return str(code_block)

    def expressions_user_kernel_source_generator(self, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        for node in self.sorted_nodes:
            qrec = self.G.quantization[node.name]
            self.new_execute_phase(
                "custom_user_kernel", node, qrec, "", break_on_true=True, code=code_block)
        for node, basic_kernel in self.expressions_foreach_basic_kernel():
            func_name, _ = self.expressions_get_names(node)
            basic_kernel.gen_user_kernel(
                func_name+"_gen", func_name, code=code_block)
        return str(code_block)

    def generate_main_appl_in_def(self, test_inputs=None, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        code_block.write("/* Inputs */")
        for i, node in enumerate(self.input_nodes):
            if node.at_options.extern_input_pointer:
                # if node.at_options.allocate or node.at_options.extern_input_pointer:
                continue
            nodeq = self.G.quantization[node.name].out_qs[0]
            # if test_inputs and not node.at_options.allocate:
            #     inp = test_inputs[i]
            #     vals = ",".join(f'{elem}{dtype2typesuffix(inp.dtype)}' if not np.isposinf(elem) else "INFINITY"
            #                     for elem in inp.flatten())
            #     # {'_init' if node.at_options.allocate else ''}"
            #     name = f"{node.name.capitalize()}"
            #     code_block.write(
            #         f'L2_MEM {CTYPE[nodeq.ctype]} {name}[] = {{{vals}}};'
            #     )
            #     self._mainapp_inputs_gen.append(name)
            # elif not node.at_options.allocate:
            if not node.at_options.allocate:
                code_block.write(
                    f"L2_MEM {CTYPE[nodeq.ctype]} {node.name.capitalize()}[{node.out_dims[0].size()}];")
                self._mainapp_inputs_gen.append(node.name.capitalize())
        return str(code_block)

    def generate_main_appl_out_def(self, test_outputs={}, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        code_block.write("/* Outputs */")
        for i, node in enumerate(self.hidden_graph.output_nodes()):
            if node.not_used:
                continue
            in_edge = self.hidden_graph.in_edges(node)[0]
            allocate = node.at_options.allocate
            if isinstance(in_edge.from_node, LSTMNode) and in_edge.from_idx > 0:
                from_node = in_edge.from_node
                state_name = "c_state" if in_edge.from_idx == 2 or not from_node.output_h_state else "i_state"
                names = from_node.get_name_indexes()
                indexed_in_edges = self.hidden_graph.indexed_in_edges(
                    from_node)
                state_in_edge = indexed_in_edges[names[state_name]]
                node_name = state_in_edge.params.name
                allocate = state_in_edge.from_node.allocate
                nodeq = self.G.quantization[from_node].out_qs[in_edge.from_idx]
            else:
                node_name = node.name.capitalize()
                nodeq = self.G.quantization[node.name].out_qs[0]
            if not allocate and \
                    not node_name in self._mainapp_inputs_gen and \
                    not node_name in self._mainapp_outputs_gen:
                code_block.write(
                    f"L2_MEM {CTYPE[nodeq.ctype]} {node_name}[{node.out_dims[0].size()}];")
                self._mainapp_outputs_gen.append(node_name)
            if test_outputs and node.name in test_outputs and not f"{node_name}_gt" in self._mainapp_outputs_gen:
                code_block.write(
                    'L2_MEM {} {}_gt[] = {{{}}};',
                    CTYPE[nodeq.ctype],
                    node_name,
                    ",".join(f'{elem}{dtype2typesuffix(test_outputs.get(node.name).dtype)}' if not np.isposinf(elem) else "INFINITY"
                             for elem in test_outputs.get(node.name).flatten()))
                self._mainapp_outputs_gen.append(f"{node_name}_gt")
        return str(code_block)

    def generate_main_input_copy(self, test_inputs=None, cmake=False, indent=0):
        if test_inputs is not None:
            test_inputs = test_inputs + self.extra_inputs
        code_block = CodeBlock(starting_indent=indent)
        code_block.write("/* Copy inputs functions */")

        code_block.write("switch_fs_t input_fs;")
        if test_inputs:
            num_iterations = None
            for i, node in enumerate(self.G.input_nodes()):
                inp = test_inputs[i]
                if inp is None:
                    continue
                name = node.name.capitalize()
                size = node.out_dims[0].size() * DTYPES[self.G.quantization[node.name].out_qs[0].dtype][0]//8
                if isinstance(test_inputs[i], InputTensorDescriptor):
                    this_iterations = test_inputs[i].get_num_iterations(node.out_dims[0].shape)
                else:
                    this_iterations = test_inputs[i].size // node.out_dims[0].size()
                    if test_inputs[i].size % node.out_dims[0].size() != 0:
                        raise ValueError(f"input tensor supplied for node {node.name} has a strange size. Expecting a multiple of {size}")
                if num_iterations is None or num_iterations == 1:
                    num_iterations = this_iterations
                elif this_iterations != 1 and num_iterations != this_iterations:
                    raise ValueError(f"input tensor supplied for node {node.name} has a strange size. Expecting {size} or {num_iterations} * {size}")
                code_block.write(f"void *Input_File_{name};")
                code_block.write(f"int Input_File_{name}_Position;")
        else:
            num_iterations = 1

        code_block.write(f"#define EXPECTED_NUM_ITERATIONS {int(num_iterations)}")

        code_block.write('int open_inputs() {').indent()
        if test_inputs:
            code_block.write("__FS_INIT(input_fs);\n")
            for i, node in enumerate(self.G.input_nodes()):
                # if not node.at_options.allocate:
                #     continue
                inp = test_inputs[i]
                if inp is None:
                    continue
                name = node.name.capitalize()
                code_block.write(f"/* opening file {name} */")
                code_block.write("#ifdef __EMUL__")
                code_block.write(
                    f"Input_File_{name} = __OPEN_READ(input_fs, \"{'../' if cmake else ''}{name}.bin\");")
                code_block.write("#else")
                code_block.write(
                    f"Input_File_{name} = __OPEN_READ(input_fs, \"{'' if cmake else '../../'}../{name}.bin\");")
                code_block.write("#endif")
                code_block.write(f"if (!Input_File_{name}) return 1;")
                code_block.write(f"Input_File_{name}_Position = 0;")
        code_block.write("return 0;")
        code_block.deindent()
        code_block.write('}').nl()

        code_block.write('int copy_inputs(int num_iterations) {').indent()
        if test_inputs:
            for i, node in enumerate(self.G.input_nodes()):
                inp = test_inputs[i]
                if inp is None:
                    continue
                qtype = self.G.quantization[node.name].out_qs[0]
                name = node.name.capitalize()
                size = node.out_dims[0].size() * DTYPES[qtype.dtype][0]//8
                offset = size
                if isinstance(inp, InputTensorDescriptor):
                    this_iterations = inp.get_num_iterations(node.out_dims[0].shape)
                    if isinstance(inp, StridedInputDescriptor):
                        offset = inp.stride * DTYPES[qtype.dtype][0]//8
                    elif isinstance(inp, RNNCopyStateDescriptor) and not inp.always_reset:
                        code_block.write("if (num_iterations==0) {").indent()
                else:
                    this_iterations = inp.size // node.out_dims[0].size()

                code_block.write(f"/* Reading from file {name} */")
                code_block.write(f"int ret_{name} = 0;")
                if node.at_options.out_home_mem_loc in AT_L3_RAM_DEVICES:
                    dev_prefix = "AT_" + node.at_options.out_home_mem_loc.split("_")[-1]
                    dev_var_name = DevVarName(node.at_options.out_home_mem_loc)
                    code_block.write("int max_buff_size = 1024*50;")
                    code_block.write(f"char *{name}_buff = (char *) AT_L2_ALLOC(0, max_buff_size);")
                    code_block.write(f"int {name}_pos = 0;")
                    code_block.write(f"while ({name}_pos < {size}) {{")
                    code_block.indent()
                    code_block.write(f"{dev_prefix}_FC_EVENT _UchanHR1, *UchanHR1 = &_UchanHR1;")
                    code_block.write(f"int buff_size = (({size} - {name}_pos) > max_buff_size)?max_buff_size:({size} - {name}_pos);")
                    code_block.write(f"__SEEK(Input_File_{name}, Input_File_{name}_Position+{name}_pos);")
                    code_block.write(f"ret_{name} = __READ(Input_File_{name}, {name}_buff, buff_size);")
                    code_block.write(f"if (ret_{name} != buff_size) {{").indent()
                    code_block.write(f"AT_L2_FREE(0, {name}_buff, max_buff_size);")
                    code_block.write("return 0;")
                    code_block.deindent().write("}")
                    code_block.write(f"{dev_prefix}_FC_COPY(&{dev_var_name}, ((({dev_prefix}_EXT_ADDR_TYPE) {name})+{name}_pos), "
                                     f"(({dev_prefix}_INT_ADDR_TYPE) {name}_buff), buff_size, 1, UchanHR1);")
                    code_block.write(f"{dev_prefix}_FC_WAIT(&{dev_var_name}, UchanHR1);")
                    code_block.write(f"{name}_pos += buff_size;")
                    code_block.deindent().write("}")

                    code_block.write(f"AT_L2_FREE(0, {name}_buff, max_buff_size);")
                else:
                    code_block.write(f"__SEEK(Input_File_{name}, Input_File_{name}_Position);")
                    code_block.write(
                        f"ret_{name} = __READ(Input_File_{name}, {name}, {size});")
                    code_block.write(f"if (ret_{name} != {size}) {{").indent()
                    code_block.write("return 0;")
                    code_block.deindent().write("}")
                if this_iterations == 1:
                    code_block.write(f"Input_File_{name}_Position = 0;")
                elif offset < 0:
                    code_block.write(f"Input_File_{name}_Position -= {-offset};")
                elif offset > 0:
                    code_block.write(f"Input_File_{name}_Position += {offset};")
                if isinstance(inp, RNNCopyStateDescriptor) and not inp.always_reset:
                    code_block.deindent().write("} else {").indent()
                    out_node_size = self.G[inp.output_state_node_name].in_dims[0].size()
                    copy_start = inp.copy_start
                    # end is whole of output
                    copy_end = out_node_size if inp.copy_end is None else inp.copy_end
                    # check that copy does not exceed input
                    copy_len = min(node.out_dims[0].size(), copy_end - copy_start)
                    copy_end = copy_start + copy_len
                    code_block.write(f"for (int i={copy_start}; i<{copy_end}; i++) {{").indent()
                    code_block.write(f"{name}[i] = {inp.output_state_node_name.capitalize()}[i];")
                    code_block.deindent().write("}")
                    code_block.deindent().write("}")

        code_block.write("return 1;")
        code_block.deindent().write("}").nl()

        code_block.write('void close_inputs() {').indent()
        if test_inputs:
            for i, node in enumerate(self.G.input_nodes()):
                inp = test_inputs[i]
                if inp is None:
                    continue
                name = node.name.capitalize()
                code_block.write(f"__CLOSE(Input_File_{name});\n")
            code_block.write("__FS_DEINIT(input_fs);")
        code_block.deindent().write('}').nl()
        return str(code_block)

    def generate_main_output_write(self, write_outputs=None, cmake=False, indent=0):
        code_block = CodeBlock(starting_indent=indent)
        code_block.write("/* Copy outputs functions */")
        code_block.write("switch_fs_t output_fs;")
        names = []
        if write_outputs:
            for i, node in enumerate(self.hidden_graph.output_nodes()):
                if node.not_used or node.hidden:
                    names.append(None)
                    continue

                in_edge = self.hidden_graph.in_edges(node)[0]
                from_node = in_edge.from_node
                if isinstance(in_edge.from_node, LSTMNode) and in_edge.from_idx > 0:
                    state_name = "c_state" if in_edge.from_idx == 2 or not from_node.output_h_state else "i_state"
                    names = from_node.get_name_indexes()
                    indexed_in_edges = self.hidden_graph.indexed_in_edges(
                        from_node)
                    name = indexed_in_edges[names[state_name]].params.name.capitalize()
                else:
                    name = node.name.capitalize()
                names.append(name)

                code_block.write(f"void *Output_File_{name};")
                if node.at_options.out_home_mem_loc in AT_L3_RAM_DEVICES:
                    code_block.write(f"int Output_File_{name}_Position;")

        code_block.write('int open_outputs() {').indent()
        if write_outputs:
            code_block.write("__FS_INIT(output_fs);\n")
            for i, node in enumerate(self.G.output_nodes()):
                if node.not_used:
                    continue
                name = names[i]
                code_block.write(f"/* opening file {name} */")
                code_block.write("#ifdef __EMUL__")
                code_block.write(
                    f"Output_File_{name} = __OPEN_WRITE(output_fs, \"{'../' if cmake else ''}{name}.bin\");")
                code_block.write("#else")
                code_block.write(
                    f"Output_File_{name} = __OPEN_WRITE(output_fs, \"{'' if cmake else '../../'}../{name}.bin\");")
                code_block.write("#endif")
                code_block.write(f"if (!Output_File_{name}) return 1;")
                if node.at_options.out_home_mem_loc in AT_L3_RAM_DEVICES:
                    code_block.write(f"Output_File_{name}_Position = 0;")
        code_block.write("return 0;")
        code_block.deindent()
        code_block.write('}').nl()

        code_block.write('void write_outputs() {').indent()
        if write_outputs:
            for i, node in enumerate(self.G.output_nodes()):
                if node.not_used:
                    continue
                size = np.prod(node.in_dims[0].size()) * DTYPES[self.G.quantization[node.name].in_qs[0].dtype][0]//8
                name = names[i]
                code_block.write(f"/* Writing to file {name} */")
                code_block.write(f"int ret_{name} = 0;")
                if node.at_options.out_home_mem_loc in AT_L3_RAM_DEVICES:
                    dev_prefix = "AT_" + node.at_options.out_home_mem_loc.split("_")[-1]
                    dev_var_name = DevVarName(node.at_options.out_home_mem_loc)
                    code_block.write("int max_buff_size = 1024*50;")
                    code_block.write(f"char *{name}_buff = (char *) AT_L2_ALLOC(0, max_buff_size);")
                    code_block.write(f"int {name}_pos = 0;")
                    code_block.write(f"while ({name}_pos<{size}) {{")
                    code_block.indent()
                    code_block.write(f"{dev_prefix}_FC_EVENT _UchanHR1, *UchanHR1 = &_UchanHR1;")
                    code_block.write(f"int buff_size = (({size} - {name}_pos) > max_buff_size)?max_buff_size:({size} - {name}_pos);")
                    code_block.write(f"{dev_prefix}_FC_COPY(&{dev_var_name}, ((({dev_prefix}_EXT_ADDR_TYPE) {name})+{name}_pos), (({dev_prefix}_INT_ADDR_TYPE) {name}_buff), buff_size, 0, UchanHR1);")
                    code_block.write(f"{dev_prefix}_FC_WAIT(&{dev_var_name}, UchanHR1);")
                    code_block.write(f"__SEEK(Output_File_{name}, Output_File_{name}_Position);")
                    code_block.write(f"ret_{name} = __WRITE(Output_File_{name}, {name}_buff, buff_size);")
                    code_block.write(f"Output_File_{name}_Position += buff_size;")
                    code_block.write(f"{name}_pos += buff_size;")
                    code_block.deindent().write("}")
                    code_block.write(f"AT_L2_FREE(0, {name}_buff, max_buff_size);")
                else:
                    code_block.write(
                        f"ret_{name} = __WRITE(Output_File_{name}, {name}, {size});")
        code_block.deindent()
        code_block.write('}').nl()

        code_block.write('void close_outputs() {').indent()
        if write_outputs:
            for i, node in enumerate(self.G.output_nodes()):
                if node.not_used:
                    continue
                name = names[i]
                code_block.write(f"__CLOSE(Output_File_{name});\n")
            code_block.write("__FS_DEINIT(output_fs);")
        code_block.deindent().write('}').nl()

        return str(code_block)

    def gen_inout_list(self):
        inout_str = []
        has_rnn = self.hidden_graph.nodes(node_classes=RNNNodeBase)
        for decl in self.globals_decl:
            if decl.arg_scope != 'ARG_SCOPE_ARG' or decl.extern_pointer:
                continue
            if has_rnn and decl.arg_name.endswith('Reset'):
                if any([node.rnn_states_as_inputs for node in self.G.nodes(RNNNodeBase)]):
                    inout_str.append("0")
                else:
                    reset = self.opts.get('rnn_reset', 'always')
                    if reset == 'always':
                        inout_str.append("1")
                    else:
                        inout_str.append("(iteration == 0)")

            else:
                inout_str.append(decl.arg_name)
        return ", ".join(inout_str)

    def generate_output_check(self, tol=0.0, verbose=True, indent=0):
        code = CodeBlock(starting_indent=indent)
        code.write('int check_on_target() {')
        code.indent()
        code.write('int errors;')
        code.write('int total_errors = 0;')
        for idx, out_node in enumerate(self.output_nodes):
            if out_node.hidden:
                continue
            if out_node.at_options.out_home_mem_loc in AT_L3_RAM_DEVICES:
                code.write(f"printf(\"Check on target not supported for outputs not in L2 like {out_node.name.capitalize()}\\n\");")
                continue
            out_sz = out_node.out_dims[0].size()
            out_shape = out_node.out_dims[0].shape
            nodeq = self.G.quantization[out_node.name].out_qs[0]
            in_edge = self.hidden_graph.in_edges(out_node)[0]
            if isinstance(in_edge.from_node, LSTMNode) and in_edge.from_idx > 0:
                from_node = in_edge.from_node
                state_name = "c_state" if in_edge.from_idx == 2 or not from_node.output_h_state else "i_state"
                names = from_node.get_name_indexes()
                indexed_in_edges = self.hidden_graph.indexed_in_edges(
                    from_node)
                node_name = indexed_in_edges[names[state_name]].params.name
                nodeq = self.G.quantization[from_node].out_qs[in_edge.from_idx]
            else:
                node_name = out_node.name.capitalize()
            dtype = "%f" if nodeq.is_floating else "%d"
            code.write('errors = 0;')
            code.write(
                f"{'float' if nodeq.is_floating else 'int'} max_diff_{idx} = 0;")
            str_idx = ""
            out_format = ""
            out_idxs = ""
            for si, s in enumerate(out_shape):
                index_name = f"i_{si}"
                code.write(
                    f'for (int {index_name}=0; {index_name}<{s}; {index_name}++) {{')
                code.indent()
                str_idx += f"{index_name} {f'* {np.prod(out_shape[si+1:])}' if len(out_shape[si+1:]) else ''} + "
                out_format += f" %d"
                out_idxs += f" {index_name},"
            str_idx = str_idx[:-4]
            if len(out_shape) < 1:
                str_idx = "0"
            code.write(
                f"{'float' if nodeq.is_floating else 'int'} diff = {node_name}[{str_idx}] - "
                f"{node_name}_gt[{str_idx}];")
            code.write("diff = (diff>0)?diff:(-diff);")
            code.write(f"if (diff > max_diff_{idx}) max_diff_{idx} = diff;")
            if tol:
                if isinstance(tol, list):
                    tolerance = tol[idx]
                else:
                    tolerance = tol
                code.write(
                    f'if (diff > {nodeq.quantize(np.array(tolerance)).item()}) {{')
            else:
                code.write(
                    'if (diff > 0) {')
            code.indent()
            code.write('errors++;')
            code.write(f'{"//" if not verbose else ""}printf("Error @ [{out_format}]: {dtype} instead of {dtype}\\n", {out_idxs}'
                       f'{node_name}[{str_idx}], {node_name}_gt[{str_idx}]);')
            for si, s in enumerate(out_shape):
                code.deindent()
                code.write("}")
            code.deindent()
            code.write('}')
            code.write(
                f'printf("{node_name}: %d/{out_sz} errors   ", errors);')
            code.write(f'printf("Max error: {dtype}\\n", max_diff_{idx});')
            code.write(f'total_errors += errors;')
        code.write("\nreturn total_errors;")
        code.deindent()
        code.write("}")
        return str(code)

    def std_float_type_define(self):
        dtypes = set()
        for node in self.hidden_graph.all_expressions:
            qrec = self.G.quantization[node.name]
            func = qrec.cache['qfunc_col']
            dtypes |= func.dtypes_in_use
        dtypes |= set(qtype.dtype for node in self.G.nodes(
        ) for qtype in self.G.quantization[node.name].out_qs if qtype and not(isinstance(node, DSPNodeBase)))
        # if bfloat16 in dtypes:
        #     if np.float16 in dtypes:
        #         raise NotImplementedError(
        #             "mixed use of float16 and bfloat16 is not supported")
        #     return False
        # elif np.float16 in dtypes:
        #     if bfloat16 in dtypes:
        #         raise NotImplementedError(
        #             "mixed use of float16 and bfloat16 is not supported")
        #     return True
        return False

    def dsp_std_float_type_define(self):
        dtypes = set(qtype.dtype for node in self.G.nodes(
        ) for qtype in self.G.quantization[node.name].out_qs if qtype and isinstance(node, DSPNodeBase))
        if bfloat16 in dtypes:
            if np.float16 in dtypes:
                raise NotImplementedError(
                    "mixed use of float16 and bfloat16 is not supported")
            return False
        elif np.float16 in dtypes:
            if bfloat16 in dtypes:
                raise NotImplementedError(
                    "mixed use of float16 and bfloat16 is not supported")
            return True
        return False

    @staticmethod
    def get_readfs_flash_name(flash_type):
        if flash_type == "AT_MEM_L3_MRAMFLASH":
            return "mram"
        if flash_type == "AT_MEM_L3_QSPIFLASH":
            return "target/board/devices/spiflash"
        if flash_type == "AT_MEM_L3_OSPIFLASH":
            return "target/board/devices/spiflash"
        return "flash"

    def cmake_autotiler_add_model(self, target_name, model_path, expr_path, tensors_path):
        if self.memory_configuration:
            return self.memory_configuration.get_autotiler_add_model(target_name, model_path, expr_path, tensors_path, self.opts.get("flash_layout_file"))

        # Memory configuration is not defined
        params = [
            f"  TARGET_NAME {target_name}",
            f"  MODEL_PATH {model_path}",
            f"  MODEL_TENSORS_DIR {tensors_path}",
        ]
        priority = 0
        if self.opts.get("privileged_l3_flash_device"):
            priority += 1
            params.extend(
                [
                    f"  PRI{priority}_USED TRUE",
                    f"  PRI{priority}_FLASH {self.get_readfs_flash_name(self.opts.get('privileged_l3_flash_device'))}",
                    f"  PRI{priority}_FILENAME \"L3_PrivilegedFlash_Const.dat\"",
                ]
            )
        priority += 1
        params.extend(
            [
                f"  PRI{priority}_USED TRUE",
                f"  PRI{priority}_FLASH {self.get_readfs_flash_name(self.opts.get('l3_flash_device'))}",
                f"  PRI{priority}_FILENAME \"L3_Flash_Const.dat\"",
            ]
        )

        for memory in ['L1' ,'L2', 'L3', 'L2STATIC', 'L3STATIC']:
            params.append(f"  {memory}_MEMORY ${{CONFIG_MODEL_{memory}_MEMORY}}")
        params = "\n".join(params)
        return f"autotiler_add_model(\n{params})"
