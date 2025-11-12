# Copyright (C) 2022  GreenWaves Technologies, SAS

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


from typing import Literal
def model_settings(
    default_input_home_location: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']='AT_MEM_L2',
    default_input_exec_location: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']='AT_MEM_L2',
    default_output_home_location: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']='AT_MEM_L2',
    default_output_exec_location: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']='AT_MEM_L2',
    default_global_home_location: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']='AT_MEM_L3_DEFAULTFLASH',
    default_global_exec_location: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']='AT_MEM_UNDEF',
    default_local_location: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']='AT_MEM_UNDEF',
    l2_ram_ext_managed: bool=True,
    l3_ram_ext_managed: bool=False,
    l3_flash_ext_managed: bool=False,
    privileged_l3_flash_ext_managed: bool=False,
    include_project_header: bool=False,
    tensor_directory: str='.',
    model_directory: str='.',
    model_file: str='model.c',
    basic_kernel_source_file: str='Expression_Kernels.c',
    basic_kernel_header_file: str='Expression_Kernels.h',
    at_ver: int=3,
    l3_ram_device: Literal['AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM']='AT_MEM_L3_DEFAULTRAM',
    l3_flash_device: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2']='AT_MEM_L3_DEFAULTFLASH',
    privileged_l3_flash_device: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2']='',
    AT_force_relu: bool=True,
    l1_size: int=128000,
    l2_size: int=1200000,
    l3_size: int=8000000,
    l3_flash_mb: int=64,
    privileged_l3_flash_size: int=2097152,
    fc_freq: int=370000000,
    cl_freq: int=370000000,
    periph_freq: int=370000000,
    voltage: int=None,
    cluster_stack_size: int=4096,
    cluster_slave_stack_size: int=1024,
    cluster_num_cores: int=8,
    anonymise: bool=False,
    graph_name_suffix: str='CNN',
    gen_name_suffix: str='',
    use_vfs: bool=False,
    use_ssbl: bool=True,
    flash_layout_file: str='flash_layout.json',
    rnn_reset: Literal['always','first']='always',
    vcd_trace: bool=False,
    gen_extraargs: str='',
    graph_monitor_cycles: bool=True,
    graph_monitor_cvar_name: str='AT_GraphPerf',
    graph_produce_node_names: bool=True,
    graph_produce_node_cvar_name: str='AT_GraphNodeNames',
    graph_produce_operinfos: bool=True,
    graph_produce_operinfos_cvar_name: str='AT_GraphOperInfosNames',
    graph_reorder_constant_in: bool=True,
    graph_trace_exec: bool=False,
    graph_noinline_node: bool=False,
    graph_pref_l3_exec: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']='AT_MEM_L3_HRAM',
    graph_const_exec_from_flash: bool=False,
    graph_pref_l3_home: Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']='AT_MEM_L3_HFLASH',
    graph_dump_tensor: int=0,
    graph_dump_tensor_to_file: bool=False,
    graph_checksum: int=0,
    graph_dump_one_node: str=None,
    graph_arg2struct: bool=False,
    graph_size_opt: int=0,
    graph_warm_construct: int=0,
    graph_group_weights: bool=False,
    graph_async_fork: bool=False,
    graph_dump_graph_outputs: bool=False,
    graph_runner_re_entrant: bool=False,
    graph_l1_promotion: int=0,
    graph_disable_const_l2_promotion: bool=False,
    graph_l2_static_memory_budget: int=-1,
    graph_l3_static_memory_budget: int=-1,
    graph_flash_fs_type: int=0,
    graph_compressed_args_first_in_l2: bool=False,
    graph_extra_attribute_functions: str='',
    graph_topological_order_size_first: bool=False
):
    """ Create execute on target model settings

    Utility method to create execute on target settings dictionary.

    Args:
        default_input_home_location (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']):
            default home location for inputs for code generation.

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2'.

            Default is 'AT_MEM_L2'.
        default_input_exec_location (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']):
            default exec location for inputs for code generation.

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2'.

            Default is 'AT_MEM_L2'.
        default_output_home_location (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']):
            default home location for outputs for code generation.

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2'.

            Default is 'AT_MEM_L2'.
        default_output_exec_location (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']):
            default exec location for outputs for code generation.

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2'.

            Default is 'AT_MEM_L2'.
        default_global_home_location (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']):
            default home location for globals for code generation.

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2'.

            Default is 'AT_MEM_L3_DEFAULTFLASH'.
        default_global_exec_location (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']):
            default exec location for globals for code generation (AT_MEM_UNDEF = L2 if
            possible).

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2'.

            Default is 'AT_MEM_UNDEF'.
        default_local_location (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']):
            default location for locals for code generation.

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2'.

            Default is 'AT_MEM_UNDEF'.
        l2_ram_ext_managed (bool):
            Externally manage L2 RAM.

            Choices are: True, False.

            Default is True.
        l3_ram_ext_managed (bool):
            Externally manage L3 RAM.

            Choices are: True, False.

            Default is False.
        l3_flash_ext_managed (bool):
            Externally manage L3 flash.

            Choices are: True, False.

            Default is False.
        privileged_l3_flash_ext_managed (bool):
            Externally manage L3 Privileged flash.

            Choices are: True, False.

            Default is False.
        include_project_header (bool):
            Include a header file called "GraphName.h" in generated code.

            Choices are: True, False.

            Default is False.
        tensor_directory (str):
            Directory to write tensors in.

            Default is '.'.
        model_directory (str):
            Directory to write model in.

            Default is '.'.
        model_file (str):
            Filename for model.

            Default is 'model.c'.
        basic_kernel_source_file (str):
            Filename for generated basic kernels.

            Default is 'Expression_Kernels.c'.
        basic_kernel_header_file (str):
            Filename for generated basic kernel headers.

            Default is 'Expression_Kernels.h'.
        at_ver (int):
            AutoTiler version.

            Default is 3.
        l3_ram_device (Literal['AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM']):
            L3 RAM device.

            Choices are: 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM'.

            Default is 'AT_MEM_L3_DEFAULTRAM'.
        l3_flash_device (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2']):
            L3 FLASH device.

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2'.

            Default is 'AT_MEM_L3_DEFAULTFLASH'.
        privileged_l3_flash_device (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2']):
            L3 FLASH device.

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2'.

            Default is ''.
        AT_force_relu (bool):
            Replace reluN with relu in the AT model.

            Default is True.
        l1_size (int):
            Amount of L1 memory to use in target (including cluster stack).

            Default is 128000.
        l2_size (int):
            Amount of L2 memory to use in target.

            Default is 1200000.
        l3_size (int):
            Amount of L3 memory to use in target.

            Default is 8000000.
        l3_flash_mb (int):
            Amount of FLASH L3 memory MB to use in target.

            Default is 64.
        privileged_l3_flash_size (int):
            Amount of FLASH L3 memory MB to use in target.

            Default is 2097152.
        fc_freq (int):
            Fabric Controller frequency in Hz.

            Default is 370000000.
        cl_freq (int):
            Cluster frequency in Hz.

            Default is 370000000.
        periph_freq (int):
            Peripherals frequency in Hz.

            Default is 370000000.
        voltage (int):
            SoC Voltage set for board execution in mV.

            Default is None.
        cluster_stack_size (int):
            Size of stack for cluster master core.

            Default is 4096.
        cluster_slave_stack_size (int):
            Size of stack for slave core.

            Default is 1024.
        cluster_num_cores (int):
            Number of cores in cluster.

            Default is 8.
        anonymise (bool):
            Try to anonymise names.

            Default is False.
        graph_name_suffix (str):
            Suffix of the Construct/Destruc/Runner Autotiler generated functions.

            Default is 'CNN'.
        gen_name_suffix (str):
            Suffix added to generated names to avoid name clashes.

            Default is ''.
        use_vfs (bool):
            Use Virtual File Systems.

            Default is False.
        use_ssbl (bool):
            Use secondary stage bootloader.

            Default is True.
        flash_layout_file (str):
            VFS layout file.

            Default is 'flash_layout.json'.
        rnn_reset (Literal['always','first']):
            RNN reset handling when states are not inputs. Can be set to "always" or "first"
            to always reset or only on the first iteration. Note that there is currently no
            equivalent to this setting for execute or collect_statistics. You must export
            the state inputs and outputs and use an
            :py:class:`nntool.api.utils.RNNCopyStateDescriptor`.

            Choices are: 'always', 'first'.

            Default is 'always'.
        vcd_trace (bool):
            generate vcd trace of network evaluation.

            Default is False.
        gen_extraargs (str):
            Extra arguments added to model generation call.

            Default is ''.
        graph_monitor_cycles (bool):
            Enable automatic cycle capture for each node of the graph.

            Choices are: True, False.

            Default is False.
        graph_monitor_cvar_name (str):
            When GRAPH_MONITOR_CYCLES is enabled, set the name of the C var array to receive
            results.

            Default is 'AT_GraphPerf'.
        graph_produce_node_names (bool):
            Enable production of an array containing the name of each graph node.

            Choices are: True, False.

            Default is False.
        graph_produce_node_cvar_name (str):
            When GRAPH_PRODUCE_NODE_NAMES is enamed, set the name of the C array receiving
            the names as strings.

            Default is 'AT_GraphNodeNames'.
        graph_produce_operinfos (bool):
            Enable production of number of operations/macs for each layer.

            Choices are: True, False.

            Default is False.
        graph_produce_operinfos_cvar_name (str):
            When GRAPH_PRODUCE_OPERINFOS is enabled, set the name of the C array receiving
            mac infos for each node.

            Default is 'AT_GraphOperInfosNames'.
        graph_reorder_constant_in (bool):
            Enable reordering of constant inputs in order to transform 2D accesses into 1D
            accesses.

            Choices are: True, False.

            Default is True.
        graph_trace_exec (bool):
            Enable trace of activity.

            Choices are: True, False.

            Default is False.
        graph_noinline_node (bool):
            If on, all user kernel function are marked as noinline.

            Choices are: True, False.

            Default is False.
        graph_pref_l3_exec (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']):
            In case a symbol must be allocated in L3 for execution this is the prefered
            memory.

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2'.

            Default is 'AT_MEM_L3_HRAM'.
        graph_const_exec_from_flash (bool):
            If on, constant symbols executes from home location.

            Choices are: True, False.

            Default is False.
        graph_pref_l3_home (Literal['AT_MEM_L3_HFLASH','AT_MEM_L3_QSPIFLASH','AT_MEM_L3_OSPIFLASH','AT_MEM_L3_MRAMFLASH','AT_MEM_L3_DEFAULTFLASH','AT_MEM_L3_PRI1','AT_MEM_L3_PRI2','AT_MEM_L3_HRAM','AT_MEM_L3_QSPIRAM','AT_MEM_L3_OSPIRAM','AT_MEM_L3_DEFAULTRAM','AT_MEM_L2']):
            L3 flash type preferrer for for constant symbols.

            Choices are: 'AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2'.

            Default is 'AT_MEM_L3_HFLASH'.
        graph_dump_tensor (int):
            Dump the values of the input/constant inputs/output tensors of all the nodes or
            a particular one (see "graph_dump_one_node"). CONSTANT_INPUTS: 1 INPUT: 2
            OUTPUT: 4. To dump multiple types of tensors use & (e.g. INPUTS + OUTPUT = 2 & 4
            = 6). By default the tensors are dumped to stdout via printf, for faster
            inference activate "graph_dump_tensor_to_file".

            Choices are: 0, 1, 2, 3, 4, 5, 6, 7.

            Default is 0.
        graph_dump_tensor_to_file (bool):
            If "graph_dump_tensor" is set dump tensors to files rather than stdout (faster).

            Choices are: True, False.

            Default is False.
        graph_checksum (int):
            Generate the checksum functions call in the C code and print the checksum
            values.

            Choices are: 0, 1, 2, 3, 4, 5, 6, 7.

            Default is 0.
        graph_dump_one_node (str):
            Trace one specific graph node.

            Default is None.
        graph_arg2struct (bool):
            Kernel C arguments are promoted to struct.

            Choices are: True, False.

            Default is False.
        graph_size_opt (int):
            0: Default make opt, 1: O2 for all layers, Os for xtor,dxtor,runner, 2: Os for
            layers and  xtor,dxtor,runner.

            Choices are: 0, 1, 2.

            Default is 0.
        graph_warm_construct (int):
            Generate construct/destruct functions with the Warm option to only 1.
            allocate/deallocate L1 buffer, 2. separate alloc/dealloc of L2 dynamic memory,
            3. fully flexible construct/destruct with separate allocation functionalities.

            Choices are: 0, 1, 2, 3.

            Default is 0.
        graph_group_weights (bool):
            Group together KerArg of the same type/size in the context of the single layer.
            For example weights and biases in RNN.

            Choices are: True, False.

            Default is False.
        graph_async_fork (bool):
            ONLY AVAILABLE IN GAP9: Generate user kernel code with async fork option.

            Choices are: True, False.

            Default is False.
        graph_dump_graph_outputs (bool):
            Trace graph output tensors at inference time.

            Choices are: True, False.

            Default is False.
        graph_runner_re_entrant (bool):
            Generate re-entrant graph runner.

            Choices are: True, False.

            Default is False.
        graph_l1_promotion (int):
            1: Promote intermediate tensors and constants into L1 (if possible), 2: promote
            only intermediate tensors.

            Choices are: 0, 1, 2.

            Default is 0.
        graph_disable_const_l2_promotion (bool):
            Disable the Constants promotion from L3 to L2. NOTE: The
            default_global_exec_location must be changed to an L3 device (AT_MEM_UNDEF
            implies L2).

            Choices are: True, False.

            Default is False.
        graph_l2_static_memory_budget (int):
            Set a budget for the L2 RAM for constant full promotion.

            Default is -1.
        graph_l3_static_memory_budget (int):
            Set a budget for the L3 RAM for constant full promotion.

            Default is -1.
        graph_flash_fs_type (int):
            Choose different types of file system.

            Choices are: 0, 1.

            Default is 0.
        graph_compressed_args_first_in_l2 (bool):
            Put compressed args first in L2, temp buffers for L3->L2->L1 will be promoted
            the whole graph lifetime (GAP9 decompressor).

            Choices are: True, False.

            Default is False.
        graph_extra_attribute_functions (str):
            Add an extra attribute argument to the generated Autotiler functions.

            Default is ''.
        graph_topological_order_size_first (bool):
            Order the nodes to execute the most consuming size first. It can help the memory
            allocation but can also result in a more memory consuming solution. Disabled by
            default.

            Choices are: True, False.

            Default is False.
    """
    retval = {}
    if default_input_home_location != 'AT_MEM_L2':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2']
        if default_input_home_location not in choices:
            raise ValueError(f"Option {default_input_home_location} not valid for default_input_home_location, choises are: {choices}")
        retval["default_input_home_location"] = default_input_home_location
    if default_input_exec_location != 'AT_MEM_L2':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2']
        if default_input_exec_location not in choices:
            raise ValueError(f"Option {default_input_exec_location} not valid for default_input_exec_location, choises are: {choices}")
        retval["default_input_exec_location"] = default_input_exec_location
    if default_output_home_location != 'AT_MEM_L2':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2']
        if default_output_home_location not in choices:
            raise ValueError(f"Option {default_output_home_location} not valid for default_output_home_location, choises are: {choices}")
        retval["default_output_home_location"] = default_output_home_location
    if default_output_exec_location != 'AT_MEM_L2':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2']
        if default_output_exec_location not in choices:
            raise ValueError(f"Option {default_output_exec_location} not valid for default_output_exec_location, choises are: {choices}")
        retval["default_output_exec_location"] = default_output_exec_location
    if default_global_home_location != 'AT_MEM_L3_DEFAULTFLASH':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2']
        if default_global_home_location not in choices:
            raise ValueError(f"Option {default_global_home_location} not valid for default_global_home_location, choises are: {choices}")
        retval["default_global_home_location"] = default_global_home_location
    if default_global_exec_location != 'AT_MEM_UNDEF':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2']
        if default_global_exec_location not in choices:
            raise ValueError(f"Option {default_global_exec_location} not valid for default_global_exec_location, choises are: {choices}")
        retval["default_global_exec_location"] = default_global_exec_location
    if default_local_location != 'AT_MEM_UNDEF':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2']
        if default_local_location not in choices:
            raise ValueError(f"Option {default_local_location} not valid for default_local_location, choises are: {choices}")
        retval["default_local_location"] = default_local_location
    if not l2_ram_ext_managed:
        retval["l2_ram_ext_managed"] = l2_ram_ext_managed
    if l3_ram_ext_managed:
        retval["l3_ram_ext_managed"] = l3_ram_ext_managed
    if l3_flash_ext_managed:
        retval["l3_flash_ext_managed"] = l3_flash_ext_managed
    if privileged_l3_flash_ext_managed:
        retval["privileged_l3_flash_ext_managed"] = privileged_l3_flash_ext_managed
    if include_project_header:
        retval["include_project_header"] = include_project_header
    if tensor_directory != '.':
        retval["tensor_directory"] = tensor_directory
    if model_directory != '.':
        retval["model_directory"] = model_directory
    if model_file != 'model.c':
        retval["model_file"] = model_file
    if basic_kernel_source_file != 'Expression_Kernels.c':
        retval["basic_kernel_source_file"] = basic_kernel_source_file
    if basic_kernel_header_file != 'Expression_Kernels.h':
        retval["basic_kernel_header_file"] = basic_kernel_header_file
    if at_ver != 3:
        retval["at_ver"] = at_ver
    if l3_ram_device != 'AT_MEM_L3_DEFAULTRAM':
        choices = ['AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM']
        if l3_ram_device not in choices:
            raise ValueError(f"Option {l3_ram_device} not valid for l3_ram_device, choises are: {choices}")
        retval["l3_ram_device"] = l3_ram_device
    if l3_flash_device != 'AT_MEM_L3_DEFAULTFLASH':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2']
        if l3_flash_device not in choices:
            raise ValueError(f"Option {l3_flash_device} not valid for l3_flash_device, choises are: {choices}")
        retval["l3_flash_device"] = l3_flash_device
    if privileged_l3_flash_device != '':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2']
        if privileged_l3_flash_device not in choices:
            raise ValueError(f"Option {privileged_l3_flash_device} not valid for privileged_l3_flash_device, choises are: {choices}")
        retval["privileged_l3_flash_device"] = privileged_l3_flash_device
    if not AT_force_relu:
        retval["AT_force_relu"] = AT_force_relu
    if l1_size != 128000:
        retval["l1_size"] = l1_size
    if l2_size != 1200000:
        retval["l2_size"] = l2_size
    if l3_size != 8000000:
        retval["l3_size"] = l3_size
    if l3_flash_mb != 64:
        retval["l3_flash_mb"] = l3_flash_mb
    if privileged_l3_flash_size != 2097152:
        retval["privileged_l3_flash_size"] = privileged_l3_flash_size
    if fc_freq != 370000000:
        retval["fc_freq"] = fc_freq
    if cl_freq != 370000000:
        retval["cl_freq"] = cl_freq
    if periph_freq != 370000000:
        retval["periph_freq"] = periph_freq
    if voltage is not None:
        retval["voltage"] = voltage
    if cluster_stack_size != 4096:
        retval["cluster_stack_size"] = cluster_stack_size
    if cluster_slave_stack_size != 1024:
        retval["cluster_slave_stack_size"] = cluster_slave_stack_size
    if cluster_num_cores != 8:
        retval["cluster_num_cores"] = cluster_num_cores
    if anonymise:
        retval["anonymise"] = anonymise
    if graph_name_suffix != 'CNN':
        retval["graph_name_suffix"] = graph_name_suffix
    if gen_name_suffix != '':
        retval["gen_name_suffix"] = gen_name_suffix
    if use_vfs:
        retval["use_vfs"] = use_vfs
    if not use_ssbl:
        retval["use_ssbl"] = use_ssbl
    if flash_layout_file != 'flash_layout.json':
        retval["flash_layout_file"] = flash_layout_file
    if rnn_reset != 'always':
        choices = ['always', 'first']
        if rnn_reset not in choices:
            raise ValueError(f"Option {rnn_reset} not valid for rnn_reset, choises are: {choices}")
        retval["rnn_reset"] = rnn_reset
    if vcd_trace:
        retval["vcd_trace"] = vcd_trace
    if gen_extraargs != '':
        retval["gen_extraargs"] = gen_extraargs
    if graph_monitor_cycles:
        retval["graph_monitor_cycles"] = graph_monitor_cycles
    if graph_monitor_cvar_name != 'AT_GraphPerf':
        retval["graph_monitor_cvar_name"] = graph_monitor_cvar_name
    if graph_produce_node_names:
        retval["graph_produce_node_names"] = graph_produce_node_names
    if graph_produce_node_cvar_name != 'AT_GraphNodeNames':
        retval["graph_produce_node_cvar_name"] = graph_produce_node_cvar_name
    if graph_produce_operinfos:
        retval["graph_produce_operinfos"] = graph_produce_operinfos
    if graph_produce_operinfos_cvar_name != 'AT_GraphOperInfosNames':
        retval["graph_produce_operinfos_cvar_name"] = graph_produce_operinfos_cvar_name
    if not graph_reorder_constant_in:
        retval["graph_reorder_constant_in"] = graph_reorder_constant_in
    if graph_trace_exec:
        retval["graph_trace_exec"] = graph_trace_exec
    if graph_noinline_node:
        retval["graph_noinline_node"] = graph_noinline_node
    if graph_pref_l3_exec != 'AT_MEM_L3_HRAM':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2']
        if graph_pref_l3_exec not in choices:
            raise ValueError(f"Option {graph_pref_l3_exec} not valid for graph_pref_l3_exec, choises are: {choices}")
        retval["graph_pref_l3_exec"] = graph_pref_l3_exec
    if graph_const_exec_from_flash:
        retval["graph_const_exec_from_flash"] = graph_const_exec_from_flash
    if graph_pref_l3_home != 'AT_MEM_L3_HFLASH':
        choices = ['AT_MEM_L3_HFLASH', 'AT_MEM_L3_QSPIFLASH', 'AT_MEM_L3_OSPIFLASH', 'AT_MEM_L3_MRAMFLASH', 'AT_MEM_L3_DEFAULTFLASH', 'AT_MEM_L3_PRI1', 'AT_MEM_L3_PRI2', 'AT_MEM_L3_HRAM', 'AT_MEM_L3_QSPIRAM', 'AT_MEM_L3_OSPIRAM', 'AT_MEM_L3_DEFAULTRAM', 'AT_MEM_L2']
        if graph_pref_l3_home not in choices:
            raise ValueError(f"Option {graph_pref_l3_home} not valid for graph_pref_l3_home, choises are: {choices}")
        retval["graph_pref_l3_home"] = graph_pref_l3_home
    if graph_dump_tensor != 0:
        choices = [0, 1, 2, 3, 4, 5, 6, 7]
        if graph_dump_tensor not in choices:
            raise ValueError(f"Option {graph_dump_tensor} not valid for graph_dump_tensor, choises are: {choices}")
        retval["graph_dump_tensor"] = graph_dump_tensor
    if graph_dump_tensor_to_file:
        retval["graph_dump_tensor_to_file"] = graph_dump_tensor_to_file
    if graph_checksum != 0:
        choices = [0, 1, 2, 3, 4, 5, 6, 7]
        if graph_checksum not in choices:
            raise ValueError(f"Option {graph_checksum} not valid for graph_checksum, choises are: {choices}")
        retval["graph_checksum"] = graph_checksum
    if graph_dump_one_node is not None:
        retval["graph_dump_one_node"] = graph_dump_one_node
    if graph_arg2struct:
        retval["graph_arg2struct"] = graph_arg2struct
    if graph_size_opt != 0:
        choices = [0, 1, 2]
        if graph_size_opt not in choices:
            raise ValueError(f"Option {graph_size_opt} not valid for graph_size_opt, choises are: {choices}")
        retval["graph_size_opt"] = graph_size_opt
    if graph_warm_construct != 0:
        choices = [0, 1, 2, 3]
        if graph_warm_construct not in choices:
            raise ValueError(f"Option {graph_warm_construct} not valid for graph_warm_construct, choises are: {choices}")
        retval["graph_warm_construct"] = graph_warm_construct
    if graph_group_weights:
        retval["graph_group_weights"] = graph_group_weights
    if graph_async_fork:
        retval["graph_async_fork"] = graph_async_fork
    if graph_dump_graph_outputs:
        retval["graph_dump_graph_outputs"] = graph_dump_graph_outputs
    if graph_runner_re_entrant:
        retval["graph_runner_re_entrant"] = graph_runner_re_entrant
    if graph_l1_promotion != 0:
        choices = [0, 1, 2]
        if graph_l1_promotion not in choices:
            raise ValueError(f"Option {graph_l1_promotion} not valid for graph_l1_promotion, choises are: {choices}")
        retval["graph_l1_promotion"] = graph_l1_promotion
    if graph_disable_const_l2_promotion:
        retval["graph_disable_const_l2_promotion"] = graph_disable_const_l2_promotion
    if graph_l2_static_memory_budget != -1:
        retval["graph_l2_static_memory_budget"] = graph_l2_static_memory_budget
    if graph_l3_static_memory_budget != -1:
        retval["graph_l3_static_memory_budget"] = graph_l3_static_memory_budget
    if graph_flash_fs_type != 0:
        choices = [0, 1]
        if graph_flash_fs_type not in choices:
            raise ValueError(f"Option {graph_flash_fs_type} not valid for graph_flash_fs_type, choises are: {choices}")
        retval["graph_flash_fs_type"] = graph_flash_fs_type
    if graph_compressed_args_first_in_l2:
        retval["graph_compressed_args_first_in_l2"] = graph_compressed_args_first_in_l2
    if graph_extra_attribute_functions != '':
        retval["graph_extra_attribute_functions"] = graph_extra_attribute_functions
    if graph_topological_order_size_first:
        retval["graph_topological_order_size_first"] = graph_topological_order_size_first
    return retval
