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

import logging
import os
import re
from typing import Any, Mapping, TYPE_CHECKING

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import texttable

from nntool.graph.types.conv2d import Conv2DNode
from nntool.graph.types.fusions import ConvFusionNode

if TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph

LOG = logging.getLogger(__name__)

def in_ipynb():
    try:
        return get_ipython() is not None # type: ignore
    except NameError:
        return False

class TexttableEx(texttable.Texttable):
    @classmethod
    def _fmt_int(cls, x, **kw):
        return f'{x:,}'

def get_box_color(t, is_constl3=False, is_promoted=False):
    if is_constl3:
        if t == "ConstantLoadExec":
            return "red"
        if is_promoted:
            return "lime"
        return "blue"

    if t in ["Dynamic", "TileDB"]:
        return "red"
    if t in ["ConstantExec", "ConstantLoad", "ConstantLoadExec", "TileBuffer"]:
        return "lime"
    return "blue"

LEGENDS = {
    "L1": [
        patches.Patch(color="red",  label='Double Buffered Tensor'),
        patches.Patch(color="lime", label='Completely fit L1'),
        patches.Patch(color="blue", label='Tmp Buffer used locally'),
    ],
    "L2": [
        patches.Patch(color="red",  label='Dynamic Tensors (I/Os)'),
        patches.Patch(color="lime", label='Constant Tensors'),
        patches.Patch(color="blue", label='Buffered Tensors'),
    ],
    "L3": [
        patches.Patch(color="red",  label='Dynamic Tensors (I/Os)'),
        patches.Patch(color="lime", label='Constant Tensors'),
        patches.Patch(color="blue", label='Buffered Tensors'),
    ],
    "ConstL3": [
        patches.Patch(color="lime", label='Promoted to L2 at construction time'),
        patches.Patch(color="red",  label='Loaded at runtime (w/ buffer in L2)'),
        patches.Patch(color="blue", label='Loaded at runtime (before layer call)'),
    ]
}

def click_on_box(event, patches={}, graph_struct={}):
    axes = event.inaxes
    patch_found = False
    if axes:
        for p in axes.patches:
            px, py, pw, ph = p.get_x(), p.get_y(), p.get_width(), p.get_height()
            if px <= event.xdata and event.xdata <= (px + pw) and \
                py <= event.ydata and event.ydata <= (py + ph):
                from_node = graph_struct.get(px)
                to_node = graph_struct.get(px+pw-1)
                b = patches.get(p)
                print(f"Box: {b['Name'] if b else 'No patch saved here'}:")
                if b:
                    print(f"BoxType: {b['LocType']}")
                print(f"\tLives from {px} ({from_node['name'] if from_node else 'No node saved'}) to {px + pw - 1} ({to_node['name'] if to_node else 'No node saved'})")
                print(f"\tIn Memory at {py} with size {ph}")
                patch_found = True

class CompletedProcess(object):
    """
    Object to gather main information from a process running the GAPflow. It is returned by the NNTool functions that run the Autotiler.
    It can also be used to parse Autotiler information by using its static methods.

    Parameters
    ----------
        args: list
            The command-line arguments used for the process.
        returncode: int
            The return code of the process.
        stdout: str, optional
            The standard output of the process. Defaults to None.
        stderr: str, optional
            The standard error of the process. Defaults to None.
        output_kernels: list, optional
            The list of output kernels. Defaults to None.
        output_tensors: list, optional
            The list of output tensors. Defaults to None.
        performance: dict, optional
            The performance information. Defaults to None.
        at_log: list, optional
            The Autotiler log. Defaults to None.
        memory: list, optional
            The memory information. Defaults to None.
        check_on_target: dict, optional
            The error information on the target. Defaults to None.
        at_graph_struct: dict, optional
            The graph structure information. Defaults to None.
        basic_mem_infos: dict, optional
            The basic memory information. Defaults to None.
        loaded_tensors: list, optional
            The list of loaded tensors. Defaults to None.
        graph: object, optional
            The graph object. Defaults to None.
        code_gen: object, optional
            The code generation object. Defaults to None.
        at_boxes_txt_file: str, optional
            The path to the AT boxes text file. Defaults to None.
        dequantize_loaded_tensors: bool, optional
            Whether to dequantize loaded tensors. Defaults to False.
        graph_outputs Mapping[str, np.ndarray]:
            Graph outputs produced by write_to_file option

    Attributes
    ----------
        args: list
            The command-line arguments used for the process.
        returncode: int
            The return code of the process.
        stdout: str
            The standard output of the process.
        stderr: str
            The standard error of the process.
        output_kernels: list
            The list of output kernels.
        output_tensors: list
            The list of output tensors.
        performance: dict
            The performance information.
        at_log: list
            The Autotiler log.
        memory: list
            The memory information in form of memory boxes that represent the data usage over the graph execution.
        check_on_target: dict
            The error information on the target.
        at_graph_struct: dict 
            graph structure reported by the Autotiler. For each layer it reports:
                "operations":
                    number of operations
                "Total Memory":
                    total memory used by the node
                "Alive Size":
                    total memory used by the node and other alive tensors
                "LXX Moves":
                    bytes moved from/to LXX during the execution of this node
                "LXX Move/Oper:
                    ratio between data movement from/to LXX and operations for this node
                "Move overhead (L2/Total)":
                    ratio between data moved from/to L2 and all data (shows how much is revisiting data from L2)
        basic_mem_infos: dict
            dictionary with basic Autotiler report of memory usage, for the various memory
            levels is reported the given memory and the used (in Bytes). "Max Alive Size": maximum number of bytes alive
            at any given time of the graph execution.
        loaded_tensors: list
            The list of loaded tensors in case of execute_on_target with output_tensors enabled.
        graph: NNGraph
            The graph object.
        code_gen: object
            The code generation object.
        at_boxes_txt_file: str
            The path to the AT boxes text file.
        graph_outputs Mapping[str, np.ndarray]:
            Graph outputs produced by write_to_file option

    """
    def __init__(self, args=None, returncode=0, stdout=None, stderr=None, output_kernels=None,
                 output_tensors=None, performance=None, at_log=None, memory=None,
                 check_on_target=None, at_graph_struct=None, basic_mem_infos=None,
                 loaded_tensors=None, graph=None, code_gen=None, at_boxes_txt_file=None,
                 graph_outputs=None):
        self.args = args
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.output_kernels = output_kernels

        self.check_on_target = self.parse_check_on_target(stdout)
        self.performance, self.performance_raw = self.parse_performance(stdout)

        boxes_info = self.get_at_mem_boxes_from_logfile(at_boxes_txt_file)

        self.at_log = self.parse_at_log(stdout)            
        if self.at_log:
            basic_mem_infos, at_graph_struct, boxes_info_stdout = self.get_at_log_infos(self.at_log)
            if not boxes_info and boxes_info_stdout:
                boxes_info = boxes_info_stdout

        self.memory = boxes_info
        self.at_graph_struct = at_graph_struct if at_graph_struct else {}
        self.basic_mem_infos = basic_mem_infos if basic_mem_infos else {}

        self.loaded_tensors = loaded_tensors
        self.output_tensors = output_tensors

        self.patches = {}
        self._graph = graph
        self._code_gen = code_gen
        self.graph_outputs = graph_outputs

    @staticmethod
    def collect_graph_outputs(G: "NNGraph", worker_dir: str):
        outputs = {}
        for node in G.output_nodes():
            if node.not_used:
                continue
            try:
                dtype = G.quantization[node.name].out_qs[0].dtype
                shape = tuple(node.in_dims[0].shape)
                size = int(np.prod(shape))
                t = np.fromfile(os.path.join(worker_dir, f"{node.name.capitalize()}.bin"), dtype=dtype)

                iterations = t.size // size
                if iterations > 1:
                    shape = (iterations,) + shape
                if t.size < np.prod(shape): # Truncated output. Probably crashed
                    outputs[node.name] = None
                    continue
                t = t[0:iterations*size].reshape(shape)
            except OSError:
                continue
            outputs[node.name] = t
        return outputs

    @staticmethod
    def parse_check_on_target(log_output):
        """
        Parses the log output and extracts information about errors on the target.

        Parameters
        ----------
            log_output: str
                The log output containing error information.

        Returns
        -------
            dict: A dictionary containing the parsed error information, with the following structure: {'output_name': {'errors': int, 'total': int, 'max_error': float}, ...}
        """
        check_on_target = {}
        match = re.findall(
            r'(\S+): ([0-9]+)\/([0-9]+) errors +Max error: +([0-9.]+)', log_output)
        if match:
            for result in match:
                check_on_target[result[0].lower()] = {
                    'errors': int(result[1]),
                    'total': int(result[2]),
                    'max_error': float(result[3])
                }
        return check_on_target

    @staticmethod
    def parse_at_log(log_output):
        """
        Retrieves just the Autotiler log from a string (coming from NNGraph.gen_project/execute_on_target)

        Parameters
        ----------
            log_output: str
                The log output to be parsed.

        Returns
        -------
            list: The parsed Autotiler model log as a list of strings.
        """
        at_log_start = None
        try:
            at_log_start = log_output.index(
                "RUNNING AUTOTILER MODEL - START") + len("RUNNING AUTOTILER MODEL - START")
            at_log_end = log_output.index(
                "RUNNING AUTOTILER MODEL - FINISH")
            at_log = log_output[at_log_start:at_log_end].split('\n')
        except ValueError:
            if at_log_start is None:
                at_log = None
            else:
                try:
                    at_log_end = log_output.index(
                        "The following files have been generated:")
                    at_log = log_output[at_log_start:].split('\n')
                except ValueError:
                    at_log_end = -1
                at_log = log_output[at_log_start:at_log_end].split(
                    '\n')
        return at_log

    @staticmethod
    def get_at_mem_boxes_from_logfile(at_logfile):
        """
        Retrieves a list of memory boxes representing the memory occupation of input/output/weights during the graph execution from the given Autotiler log file.

        Parameters
        ----------
            at_logfile: str
                The path to the log file.

        Returns
        -------
            list: A list of AT memory boxes extracted from the log file. (see get_at_mem_boxes for more details)
                  Returns None if the log file doesn't exist.
        """
        if at_logfile:
            if not os.path.exists(at_logfile):
                print(f"Warning: Autotiler boxes log file {at_logfile} not found")
                return None
            with open(at_logfile, "r") as f:
                at_log = f.readlines()
            return CompletedProcess.get_at_mem_boxes(at_log)
        return None

    @staticmethod
    def get_at_mem_boxes(at_log):
        """
        Retrieves a list of memory boxes representing the memory occupation of input/output/weights during the graph execution from the given Autotiler log.

        Parameters
        ----------
            at_log: list or str
                The Autotiler log to parse. It can be either a list of strings (lines) or a single string.

        Returns
        -------
            list: A list of memory areas and their contents. Each memory area is represented as a dictionary with the following keys:
                'name': The name of the memory area.
                'contents': A list of dictionaries representing the contents of the memory area. Each dictionary contains the following keys: ['LiveFirst': The value of LiveFirst, 'LiveLen': The value of LiveLen, 'MemStart': The value of MemStart, 'MemSize': The value of MemSize]

        Raises:
            TypeError: If at_log is not a list of strings (lines) or a single string.
        """
        if at_log is None:
            return None

        if not isinstance(at_log, list):
            if not isinstance(at_log, str):
                raise TypeError("at_log must be a list of strings (lines) or a single string")
            at_log = at_log.split('\n')

        mapped_headers = {
            'X': 'LiveFirst',
            'W': 'LiveLen',
            'Y': 'MemStart',
            'H': 'MemSize',
        }
        memory = []
        area = None
        for line in at_log:
            match = re.search(r'([\w]+) Boxes', line)
            if match:
                memory_name = match.group(1)
                area = {'name': memory_name, 'contents': []}
                memory.append(area)
                continue
            if not area:
                continue
            match = re.search(r' ---DumpBox(Head|)---(.*)', line)
            if not match:
                continue
            if match.group(1) == 'Head':
                headers = match.group(2).split()
                headers = [mapped_headers[elem]
                            if elem in mapped_headers else elem for elem in headers]
                continue
            values = match.group(2).split()
            if not headers or not area or len(headers) != len(values):
                continue
            area['contents'].append(dict(zip(headers, values)))
            for box in area['contents']:
                box["LiveFirst"] = int(box["LiveFirst"])
                box["MemStart"] = int(box["MemStart"])
                box["LiveLen"] = int(box["LiveLen"])
                box["MemSize"] = int(box["MemSize"])
        return memory

    @staticmethod
    def get_at_log_infos(at_log):
        """
        Parses the AT log to extract basic memory information, graph structure, and memory boxes.

        Parameters
        ----------
            at_log: list
                The AT log lines.

        Returns
        -------
            tuple: A tuple containing the following:
                basic_mem_infos (dict): A dictionary containing basic memory information.
                at_graph_struct (dict): A dictionary containing the graph structure.
                memory (list): A list of memory boxes.
        """
        if not isinstance(at_log, list):
            if not isinstance(at_log, str):
                raise TypeError("at_log must be a list of strings (lines) or a single string")
            at_log = at_log.split('\n')

        basic_mem_infos = {}
        at_graph_struct = {}
        boxes_info = None
        for i, line in enumerate(at_log):
            # Parse basic Memory usage information
            match_mem_basic = re.search(
                r'\s+(L2|Shared L1|\S+Ram|\S+Flash|eMRAM) Memory size \(Bytes\)\s+:\s+Given:\s+(\d+),\s+Used:\s+(\d+)', line)
            if match_mem_basic:
                basic_mem_infos[match_mem_basic[1]] = {
                    "given": int(match_mem_basic[2]),
                    "used": int(match_mem_basic[3])}
            match_mem_basic = re.search(
                r'(L3|L2) Memory bandwidth for 1 graph run\s+:\s+(\d+) Bytes', line)
            if match_mem_basic:
                basic_mem_infos[match_mem_basic[1] +
                                " Memory bandwidth for 1 graph run"] = int(match_mem_basic[2])
            match_mem_basic = re.search(
                r'(Sum of all Kernels arguments size)\s+:\s+(\d+) Bytes', line)
            if match_mem_basic:
                basic_mem_infos[match_mem_basic[1]] = int(match_mem_basic[2])
            match_mem_basic = re.search(
                r'(L2 Static Memory Usage) \(Bytes\)\s+:\s+(\d+)', line)
            if match_mem_basic:
                basic_mem_infos[match_mem_basic[1]] = int(match_mem_basic[2])
            match_mem_basic = re.search(
                r'(L2 Dyn Memory Usage) \(Bytes\)\s+:\s+(\d+)', line)
            if match_mem_basic:
                basic_mem_infos[match_mem_basic[1]] = int(match_mem_basic[2])

            # Parse graph structure
            node_match = re.search(
                r'Node\s+(\d+), Channel\s+(\d+)\s+(\d+):\s+(\S+) (\S+), Operations: (\d+)', line)
            if node_match:
                at_graph_struct[int(node_match[1])] = {
                    "channel": int(node_match[2]),
                    "channel_depth": int(node_match[3]),
                    "type": node_match[4],
                    "name": node_match[5],
                }

                def find_end_of_node_struct(log):
                    for i, l in enumerate(log):
                        if re.search(r'------------------------------------------------------------------------------------------------------------------------------------------------', l):
                            return i
                    return None
                end_of_node = find_end_of_node_struct(at_log[i:])
                for l in at_log[i:i+end_of_node]:
                    m = re.search(
                        r'Total Living Size:\s+(\d+)\s+Bytes', l)
                    if m:
                        at_graph_struct[int(
                            node_match[1])]["Alive Size"] = int(m[1])
                        continue
                    m = re.search(
                        r'Kernel Operations\s+:\s+(\d+)\s+\[KernelOper\/GraphOper:\s+([0-9]*[.]?[0-9]+)%\],\s+Move\/Operation ratio:\s+\[L3: ([0-9]*[.]?[0-9]+), L2: ([0-9]*[.]?[0-9]+)\]', l)
                    if m:
                        at_graph_struct[int(
                            node_match[1])]["Operations"] = int(m[1])
                        at_graph_struct[int(
                            node_match[1])]["L3 Move/Oper"] = float(m[3])
                        at_graph_struct[int(
                            node_match[1])]["L2 Move/Oper"] = float(m[4])
                        continue
                    m = re.search(
                        r'Kernel Total Memory:\s+(\d+), L3 moves:\s+(\d+), L2 moves:\s+(\d+), Move overhead:\s+([0-9]*[.]?[0-9]+)', l)
                    if m:
                        at_graph_struct[int(
                            node_match[1])]["Total Memory"] = int(m[1])
                        at_graph_struct[int(
                            node_match[1])]["L3 Moves"] = int(m[2])
                        at_graph_struct[int(
                            node_match[1])]["L2 Moves"] = int(m[3])
                        at_graph_struct[int(
                            node_match[1])]["Move overhead (L2/Total)"] = float(m[4])
                        continue
                continue
            match = re.search(r'Graph Max Alive Size\s+:\s+(\d+)', line)
            if match:
                basic_mem_infos["Max Alive Size"] = int(match[1])
                continue

        boxes_info = CompletedProcess.get_at_mem_boxes(at_log)
        return basic_mem_infos, at_graph_struct, boxes_info

    @staticmethod
    def parse_performance(log_output):
        """
        Parses the performance data from the log of a target run.

        Parameters
        ----------
            log_output: str or list
                The log output to parse.

        Returns
        -------
            tuple: A tuple containing the parsed performance data and the raw performance string.
                The parsed performance data is a list of lists, where each inner list contains: [Name of the node Number of cycles Number of operations Percentage of operations relative to total operations Percentage of cycles relative to total cycles]
                The raw performance data is a string containing the extracted performance data from the log output.
        """
        if log_output is None:
            return None, None

        if isinstance(log_output, list):
            log_output = '\n'.join(log_output)

        if 'Entering main controller' in log_output:
            start = log_output.index('Entering main controller')
        else:
            start = 0
        match_perf = r" *((?:S\d+)[^:]+|IO\_Wait): *Cycles: +(\d+)[^:]+: +(\d+.\d+)[^:]+: +(\d+)[^:]+: +(\d+.\d+)[^:]+: +([\d<.]+|nan)"
        matcher = re.compile(match_perf)
        matched_perf = matcher.findall(log_output[start:])

        if not matched_perf:
            performance = None
            performance_raw = None
        else:
            performance_raw = [matcher.search(l)[0] for l in log_output[start:].split("\n") if matcher.search(l)]
            tot_matcher = re.compile(r" *Total: *Cycles: +(\d+)[^:]+: +(\d+.\d+)[^:]+: +(\d+)[^:]+: +(\d+.\d+)[^:]+: +([\d<.]+|nan)")
            performance_raw += [tot_matcher.search(l)[0] for l in log_output[start:].split("\n") if tot_matcher.search(l)]
            performance_raw = "\n".join(performance_raw)

            performance = [[n, int(c), int(o), float(p)]
                        for n, c, _, o, _, p in matched_perf]
            total_cycles = sum(perf[1] for perf in performance)
            total_ops = sum(perf[2] for perf in performance)
            performance = [
                perf + [perf[2] * 100/total_ops, perf[1] * 100/total_cycles]
                for perf in performance
            ]
            performance.append(['Total', total_cycles, total_ops, total_ops/total_cycles, 100, 100])

        return performance, performance_raw


    def __repr__(self):
        args = ['args={!r}'.format(self.args),
                'returncode={!r}'.format(self.returncode)]
        if self.stdout is not None:
            args.append('stdout={!r}'.format(self.stdout))
        if self.stderr is not None:
            args.append('stderr={!r}'.format(self.stderr))
        return "{}({})".format(type(self).__name__, ', '.join(args))


    def __patch_overlapped(self, p2, ax):
        overlapped_patches = []
        p2x, p2y, p2w, p2h = p2.get_x(), p2.get_y(), p2.get_width(), p2.get_height()
        for p1 in ax.patches:
            p1x, p1y, p1w, p1h = p1.get_x(), p1.get_y(), p1.get_width(), p1.get_height()
            if ((p2x + p2w) <= (p1x + p1w)) and (p2x >= p1x) and \
                ((p2y + p2h) <= (p1y + p1h)) and (p2y >= p1y):
                overlapped_patches.append((p1, self.patches[p1]))
        return overlapped_patches


    def plot_performance(self):
        """
            Plots the performance in a bar chart with per-layer Cycles and Op/Cyc,
            useful to visualize bottlenecks in computation and efficiency in the graph execution.
        """
        fig, ax = plt.subplots()
        barWidth = 0.35

        # Set position of bar on X axis
        names = np.array(self.performance)[:-1, 0]
        cyc_per_layer = np.array(self.performance)[:-1, 1].astype(np.int32)
        opcyc_per_layer = np.array(self.performance)[:-1, 3].astype(np.float32)
        br1 = np.arange(len(cyc_per_layer))
        br2 = [x + barWidth for x in br1]

        lns = []
        lns.append(
            ax.bar(br1, cyc_per_layer, width = barWidth, label="Latency")
        )
        ax1 = ax.twinx()
        lns.append(
            ax1.bar(br2, opcyc_per_layer, width = barWidth, color="orange", label="Efficiency")
        )
        ax.set_xlabel('Layer Step', fontweight ='bold')#, fontsize = 15)
        ax.set_ylabel('Cycles', fontweight ='bold')#, fontsize = 15)
        ax1.set_ylabel('Op/Cycles', fontweight ='bold')#, fontsize = 15)
        ax.set_xticks([r for r in range(len(names))], [name for name in names], rotation=90)
        ax.set_title("Cycles per layer")

        labs = [l.get_label() for l in lns]
        ax.legend(lns, labs, loc="upper right")
        return fig


    def pretty_performance(self):
        """
            Return a nice to print table for performance, usage: print(res.pretty_performance())
        """
        table = TexttableEx()
        table.header(['Layer', 'Cycles', 'Ops',
                        'Ops/Cycle', '% ops', '% cycles'])
        table.set_header_align(['l', 'c', 'c', 'c', 'c', 'c'])
        table.set_cols_dtype(['t', 'i', 'i', 'f', 'f', 'f'])
        table.set_cols_align(['l', 'r', 'r', 'r', 'r', 'r'])
        table.set_max_width(0)
        for row in self.performance:
            table.add_row(row)
        if (in_ipynb()):
            print(table.draw())
        else:
            return table.draw()


    def plot_memory_boxes(self, areas_to_plot=None, box_height_threshold=0, figsize=None):
        """ 
            If present, it plots the information regarding memory usage during the NN execution for the
            allocation strategy found by the Autotiler. By default it is done for all available memory areas
            (if a particular memory area is not used during the NN execution it will be skipped).

            Parameters
            ----------
                areas_to_plot: list, optional
                    only plots the memory areas requested, e.g. ["L1"]
                box_height_threshold: int, optional
                    boxes with less than this number of bytes will not be plotted (defualt: 0)
                figsize: list, optional
                    2 elements tuple or list to force figure height and width
        """
        if not self.memory:
            raise ValueError("No memory dump info found. Use memory=True in execute_on_target")
        if areas_to_plot is None:
            areas_to_plot = ["L1", "L2", "L3", "ConstL3"]
        plots = []
        promoted_const = []
        for area in areas_to_plot:
            boxes = [m for m in self.memory if m["name"] == area][0]
            boxes = boxes.get("contents")
            if not boxes:
                LOG.warning(f"No content found in the memory for this area {area}")
                continue
            loc_types = list(np.unique([b["LocType"] for b in boxes]))

            fig, axs = plt.subplots(len(loc_types))
            if len(loc_types) == 1:
                axs = np.array([axs])

            for i, loc_type in enumerate(loc_types):
                ax = axs[i]
                if len(loc_types) > 1:
                    ax.title.set_text(loc_type)

                ax.set_axisbelow(True)
                ax.xaxis.grid() # vertical lines
                filtered_boxes = [box for box in boxes if box["LocType"] == loc_type]

                max_x = max([b["LiveFirst"] + b["LiveLen"] for b in filtered_boxes])
                max_y = max([b["MemStart"] + b["MemSize"] for b in filtered_boxes])

                x_labels = [i for i in range(max_x)]
                layers = [self.at_graph_struct[i]["name"] if self.at_graph_struct.get(i) else f"Layer {i}" for i in range(max_x)]

                box_labels = {}
                for i, box in enumerate(filtered_boxes):
                    name = box['Name']
                    x, y = box["LiveFirst"], box["MemStart"]
                    w, h = box["LiveLen"], box["MemSize"]
                    if h < box_height_threshold:
                        continue
                    if area == "L2" and w >= len(layers):
                        promoted_const.append(name)

                    rect = patches.Rectangle(
                        (x, y), w, h,
                        linewidth=1,
                        edgecolor="black",
                        facecolor=get_box_color(box["Type"], is_constl3=area == "ConstL3", is_promoted=name in promoted_const)
                    )
                    def trunc_name(n, size=10):
                        return n[:size] + ('...' if len(n) > size else '')
                    patch_names = [trunc_name(name)]
                    overlapped_patch = self.__patch_overlapped(rect, ax)
                    for r, n in overlapped_patch:
                        # substitute the overlapping labels with a single label
                        patch_names.append(trunc_name(n["Name"]))
                        box_labels.pop(r, None)
                    box_labels[rect] = ("/".join(patch_names), x, y, w, h, h > 0.02 * max_y)
                    ax.add_patch(rect)
                    self.patches[rect] = box
                for r, r_label in box_labels.items():
                    r_name, r_x, r_y, r_w, r_h, show = r_label
                    norm_h, norm_w = r_h / max_y, r_w / max_x
                    if show:
                        ax.text(
                            r_x + r_w/2, r_y + r_h/2, r_name,
                            fontweight="bold",
                            horizontalalignment="center",
                            verticalalignment="center",
                            rotation=90 if norm_h > 5*norm_w else 0
                        )

                ax.set_xticks(x_labels, layers, rotation=90, ha="left") 
                ax.set_xlim(-0.5, max_x+0.5)
                ax.set_ylim(-0.05*max_y, 1.05*max_y)
                ax.set_ylabel("Memory Usage (Bytes)", fontweight="bold")
            fig.suptitle(f"Memory mapping of Autotiler for {area} area", fontweight="bold")
            fig.legend(handles=LEGENDS[area])
            cid = fig.canvas.mpl_connect('button_press_event', lambda event: click_on_box(event, self.patches, self.at_graph_struct))
            if figsize:
                fig.set_figheight(figsize[0])
                fig.set_figwidth(figsize[1])
            plots.append(fig)
        return plots

    def performance_per_layer_type(self) -> Mapping[str, Any]:
        """This method returns a dictionary with, for each layer type present in the network,
        the layers composing the group and performance information like this:
        {"TypeNodeX": {"Node1": [cycles, ops, ops/cyc], "Node2": [cycles, ops, ops/cyc]}}
        Node1 and Node2 being of type TypeNodeX.
        """
        out_d = {}
        for n, cyc, op, opcyc, _, _ in self.performance[:-2]:
            step = int(n.split("S")[1].split("_")[0])
            if isinstance(self._graph[step], ConvFusionNode):
                node = self._graph[step].contained_nodes()[0]
            else:
                node = self._graph[step]
            node_t = node.__class__.__name__
            if isinstance(node, Conv2DNode) and node.is_depthwise_conv():
                node_t += "_DW"
            if out_d.get(node_t):
                out_d[node_t][0] += cyc
                out_d[node_t][1][node.name] = [cyc, op, opcyc]
            else:
                out_d[node_t] = [cyc, {node.name: [cyc, op, opcyc]}]
        if self.performance[-2][1] > 0:
            out_d["IO_Wait"] = [self.performance[-2][1], {"IO_Wait": (self.performance[-2][1], 0, 0)}]

        for k, v in out_d.items():
            out_d[k][1] = dict(sorted(out_d[k][1].items(), key=lambda x:x[1][0]))
        return out_d

    def pieplot_perf_per_layer(self):
        """This method plots a piechart where each slice is a different layer type.
        If you click on one layer type it opens a second piechart with a slice for each
        layer in the group and prints to the terminal the table with the exact values.
        """
        def onclick(event, perf_dict):
            wedge = event.artist
            label = wedge.get_label().split(" ")[0]

            total_cycles = sum([v[0] for v in perf_dict[label][1].values()])
            total_ops = sum([v[1] for v in perf_dict[label][1].values()])
            table = TexttableEx()
            table.header([f'Layer (type: {label})', 'Percentage', 'Cycles', 'Ops', 'Ops/Cycle'])
            table.set_header_align(['l', 'r', 'r', 'r', 'r'])
            table.set_cols_dtype  (['t', 'f', 'i', 'i', 'f'])
            table.set_cols_align  (['l', 'r', 'r', 'r', 'r'])
            table.set_max_width(0)
            for k, v in sorted(perf_dict[label][1].items(), key=lambda x:x[1][0]):
                table.add_row([k, 100 * v[0] / total_cycles,  v[0], v[1], v[2]])
            table.add_row(["Total", 100, total_cycles, total_ops, total_ops / total_cycles])
            print(table.draw())
            fig, ax = plt.subplots()
            ax.pie(
                [val[0] for val in perf_dict[label][1].values()],
                labels=perf_dict[label][1].keys(),
                shadow=True,
                autopct="%1.1f%%"
            )
            plt.suptitle(f"Performance for each layer (type: {label})", fontsize=16, fontweight="bold")
            plt.show()


        perf_dict = self.performance_per_layer_type()
        total_cycles = sum([v[0] for v in perf_dict.values()])
        fig, ax = plt.subplots()
        wedges, plt_labels = ax.pie(
            [val[0] for val in perf_dict.values()],
            labels=[k + f" ({v[0] / total_cycles * 100:.1f}%)" for k, v in perf_dict.items()],
            shadow=True,
        )

        # Make wedges selectable
        for wedge in wedges:
            wedge.set_picker(True)
        fig.canvas.mpl_connect('pick_event', lambda event: onclick(event, perf_dict))
        plt.suptitle("Performance for each layer type", fontsize=16, fontweight="bold")
        plt.title("Click on one slice to see the layers that compose the group", fontsize=12)
        plt.show()
