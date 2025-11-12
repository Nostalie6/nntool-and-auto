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

import os
import shutil
from copy import deepcopy
from typing import Mapping

import numpy as np

from nntool.execution.graph_executer import GraphExecuter
from nntool.execution.quantization_mode import QuantizationMode
from nntool.generation.cmake_templates import (
    generate_main_cmakelists, generate_main_cmakelists_atmodel,
    generate_main_cmakelists_atmodel_config, generate_main_cmakelists_config)
from nntool.generation.code_generator import CodeGenerator
from nntool.generation.default_appl_main_template import (
    generate_main_appl_header, generate_main_appl_make,
    generate_main_appl_make_atproject, generate_main_appl_template)
from nntool.generation.default_template import (basic_kernel_header_template,
                                                basic_kernel_source_template,
                                                default_template,
                                                header_template)
from nntool.generation.gen_at_model_script_template import \
    gen_at_model_script_template
from nntool.generation.input_tensor_descriptor import InputTensorDescriptor
from nntool.generation.naming_convension import DefaultNamingConvension
from nntool.interpreter.commands.aquant import AquantCommand
from nntool.interpreter.commands.open_parser import get_open_parser
from nntool.interpreter.shell_utils import glob_input_files
from nntool.utils.data_importer import import_data
from nntool.utils.memory_devices import MemoryConfiguration

TEST_MODE = {
    'testing': False
}

def skip_existing_files(destdir):
    def func(_, contents):
        return [file for file in contents
                if os.path.exists(os.path.join(destdir, file)) and
                not os.path.isdir(os.path.join(destdir, file))]
    return func


def parse_last_open(history):
    args = None
    for command in reversed(history):
        if command.startswith('open'):
            args = get_open_parser().parse_args(command.strip().split(' ')[1:])
            break
    return args


def build_last_open_args(args):
    argnames = [argname for argname in dir(args)
                if not argname.startswith('_') and argname not in [
                    'nnfile', 'new', 'load_quantization', 'orgmodel_path']]
    strargs = []
    for argname in argnames:
        attr = getattr(args, argname)
        if attr is None:
            continue
        if isinstance(attr, bool):
            if attr:
                strargs.append(f'--{argname}')
        elif isinstance(attr, dict):
            if attr:
                kvs = [f'{k}={v}' for k, v in attr.items()]
                strargs.append(f'--{argname} {" ".join(kvs)}')
        elif isinstance(attr, list):
            if attr:
                strargs.append(f'--{argname} {" ".join(attr)}')
        else:
            strargs.append(f'--{argname} {attr}')
    return ' '.join(strargs)


CHECK_STATUS = [
    "retVal=$?",
    "if [ $retVal -ne 0 ]; then",
    "    exit $retVal",
    "fi"
]


def run_and_check(script, command, last=False):
    script.append(command)
    if not last:
        script.extend(CHECK_STATUS)

def get_kernels_path(tempdir, graph_name, cmake=False):
    build_dir = os.path.join(tempdir, "build/BUILD_MODEL" if cmake else "BUILD_MODEL")
    return os.path.join(build_dir, f'{graph_name}Kernels.c')

def make_script(tempdir, jobs=1, platform=None, pmsis_os="freertos",
                at_loglevel=0, dont_run=False, profile=False, target='gap9_evk_audio',
                cmake=False, cmake_verbose=False,
                do_clean=True, runner_args=None,
                dont_flash=False, only_make_model=False):
    if platform is None:
        platform = 'gvsoc'
    tempdir = os.path.abspath(tempdir)
    script = [
        f'cd {tempdir}\n',
    ]
    script.extend([
        f'source {os.path.join(os.environ["GAP_SDK_HOME"], f"configs/{target}.sh")}'
    ])
    script.extend([f'export {var}={os.environ[var]}'
                   for var in os.environ if var.startswith('TILER') or var == "GAP_AT_OVERRIDE" or var == "AT_HOME"])
    script.extend([
        f'export PATH={os.environ["NNTOOL_PATH"]}:$PATH',
        f'export PYTHONPATH={os.environ["NNTOOL_DIR"]}:$PYTHONPATH',
        f'export CCACHE_BASEDIR={tempdir}'
    ])
    if not cmake and platform.upper() == "EMUL":
        run_and_check(
            script,
            f'make -C {tempdir} -f emul.mk {"clean" if do_clean else ""} model MODEL_GEN_AT_LOGLEVEL={at_loglevel}'
        )
        run_and_check(
            script,
            f'make -C {tempdir} -f emul.mk -j {jobs} all'
        )
        if not dont_run:
            run_and_check(
                script,
                f'make -C {tempdir} -f emul.mk run',
                last=True
            )
    else:
        if cmake:
            if dont_run:
                run_target = "model"
            elif profile:
                run_target = "profiler"
            elif dont_flash and platform == "board":
                run_target = "exec"
            else:
                run_target = "run"
            if dont_flash:
                run_and_check(
                    script,
                    f'(cd {tempdir}/build; cmake -G"Unix Makefiles" ..)'
                )
                run_and_check(
                    script,
                    f'(cd {tempdir}/build; make -j {jobs} {run_target})'
                )
            else:
                run_and_check(
                    script,
                    f'mkdir -p {tempdir}/build'
                )
                run_and_check(
                    script,
                    f'(cd {tempdir}/build; cmake -G"Unix Makefiles" ..)'
                )
                if not only_make_model:
                    run_and_check(
                        script,
                        f'(cd {tempdir}/build; make -j {jobs} {"clean" if do_clean else ""} all {"VERBOSE=1" if cmake_verbose else ""})'
                    )
                run_and_check(
                    script,
                    f'(cd {tempdir}/build; rm -f S*ArgName*ItemSize*Dim*.dat; make {run_target} {f"runner_args={runner_args}" if runner_args else ""} {"VERBOSE=1" if cmake_verbose else ""})',
                    last=True
                )
        else:
            run_and_check(
                script,
                f'make -C {tempdir} {"clean" if do_clean else ""} model PMSIS_OS={pmsis_os} MODEL_GEN_AT_LOGLEVEL={at_loglevel}'
            )
            if not dont_run:
                run_and_check(
                    script,
                    f'make -C {tempdir} -j {jobs} all '
                    f'platform={platform} PMSIS_OS={pmsis_os} MODEL_GEN_AT_LOGLEVEL={at_loglevel}'
                )
                run_and_check(
                    script,
                    f'make -C {tempdir} {"profile" if profile else "run"} {f"runner_args={runner_args}" if runner_args else ""} platform={platform} PMSIS_OS={pmsis_os}',
                    last=True
                )
    script.append("exit $?")
    return '\n'.join(script) + '\n'


def get_rand(shape, low_high=None):
    val = np.random.randn(*shape).astype(np.float32)
    if low_high:
        val = (val * (low_high[1]-low_high[0])) + low_high[0]
    return val


def process_script(script):
    aquant_parser = AquantCommand.parser_aquant
    out_lines = []
    for line in script:
        if any(line.startswith(s) for s in ['open', 'gen_project', 'performance', 'dump', 'tensors']):
            continue
        if line.startswith('aquant'):
            # add abs path for input files and try to remake command
            args = aquant_parser.parse_args(line.rstrip().split(' ')[1:])
            input_files = [os.path.abspath(f)
                           for f in args.input_files if f != '']
#pylint: disable=singleton-comparison
            opts = [f"--{k} {v}" if v != True else f"--{k}" for k, v in vars(args).items()
                    if v and k != 'input_files']
            line = " ".join(['aquant'] + opts + input_files)
        out_lines.append(f'{line}\n')
    return out_lines

def decode_mapping(G, tensors: Mapping[str, np.ndarray]):
    if not isinstance(tensors, Mapping):
        if isinstance(tensors, np.ndarray):
            return [tensors]
        return tensors
    for node_name in tensors:
        if node_name not in G:
            raise ValueError("node name {node_name} referenced in input tensors not found in graph")
    return [tensors.get(node.name) for node in G.input_nodes()]

def gen_project(G, settings, project_folder, script_commands, overwrite=False, performance=False,
                quantized=False, test_results=False, input_file=None, input_args=None, platform="gvsoc",
                gen_atproject=False, cmake=False, at_loglevel=1, dump_tensors=False, finput_tensors=None,
                input_tensors=None, tolerance=0.0, verbose=True, write_out_to_file=False, target=None,
                gpio_meas=False, gen_proj_template=True, pyscript_to_gen_atmodel=None, use_semihosting=False,
                send_to_uart=None, memory_configuration: MemoryConfiguration=None, write_constants=True,
                runner_args=None):

    if settings.get('use_vfs') and not gen_atproject:
        raise NotImplementedError("use_vfs is not supported with nntool script projects. Use an NNTOOL API project")

    if not os.path.exists(project_folder):
        os.mkdir(project_folder)

    if platform.lower() not in ["gvsoc", "board", "rtl", "emul"]:
        raise ValueError(f'Unknown platform {platform} for project generation (available: ["gvsoc", "board", "rtl"])')

    if target is None:
        target = "gap9_evk_audio"
    elif not target in ["gap9_v2", "gap9_evk_audio"]:
        raise ValueError(f'Unknown target {target} for project generation (available: ["gap9_v2", "gap9_evk_audio"])')

    settings = deepcopy(settings)
    if not 'graph_monitor_cycles' in settings:
        settings['graph_monitor_cycles'] = True
    if not 'graph_produce_node_names' in settings:
        settings['graph_produce_node_names'] = True
    if not 'graph_produce_operinfos' in settings:
        settings['graph_produce_operinfos'] = True

    if settings.get('vcd_trace'):
        if runner_args is None:
            runner_args = []
        else:
            runner_args = runner_args.split('\n')
        runner_args.extend([
            "--vcd",
            "--event=/user",
            "--target-opt=gvsoc/events/traces/kernel_name/tag=name",
            "--target-opt=gvsoc/events/traces/kernel_name/type=string",
            "--target-opt=gvsoc/events/traces/kernel_name/path=/user/kernel/name",
            "--target-opt=gvsoc/events/traces/kernel_name/vcd_path=user.kernel.name",
            "--target-opt=gvsoc/events/traces/kernel_name/view_path=overview.kernel",
        ])
        gen_extraargs = settings.get('gen_extraargs', '')
        if gen_extraargs:
            settings['gen_extraargs'] = f'{gen_extraargs} --vcd=/user/kernel/name'
        else:
            settings['gen_extraargs'] = '--vcd=/user/kernel/name'
    tensor_directory = project_folder
    model_directory = project_folder
    tensor_directory_rel = '.'
    model_directory_rel = '.'
    settings['platform'] = platform
    settings['target'] = target
    settings['at_loglevel'] = at_loglevel

    if "tensor_directory" in settings:
        tensor_directory_rel = settings['tensor_directory']
        tensor_directory = os.path.join(project_folder, settings['tensor_directory'])
    else:
        tensor_directory_rel = '.'
    os.makedirs(tensor_directory, mode=0o750, exist_ok=True)

    if "model_directory" in settings:
        model_directory_rel = settings['model_directory']
        model_directory = os.path.join(project_folder, settings['model_directory'])
    else:
        model_directory_rel = '.'

    os.makedirs(model_directory, mode=0o750, exist_ok=True)

    code_gen = CodeGenerator(G, DefaultNamingConvension(), settings, process_rnn_states=bool(input_tensors))

    finput_tensors = decode_mapping(G, finput_tensors)
    input_tensors = decode_mapping(G, input_tensors)

    qoutput_tensors = None
    if test_results or input_tensors or input_file:
        qinput_tensors = []
        if finput_tensors is None:
            finput_tensors = []
            if input_tensors:
                for i, params in enumerate(G.input_nodes()):
                    nodeq = G.quantization[params.name].out_qs[0]
                    finput_tensors.append(nodeq.dequantize(input_tensors[i]))
            else:
                np.random.seed(12345)
                for i, node in enumerate(G.input_nodes()):
                    out_q = G.quantization[node.name].out_qs[0]
                    if input_file:
                        file_per_input = glob_input_files(
                            input_file, G.num_inputs)[0]
                        finput = import_data(file_per_input[i], **input_args)
                    else:
                        min_val = out_q.min if not out_q.is_floating else -1.0
                        max_val = out_q.max if not out_q.is_floating else 1.0
                        finput = get_rand(node.out_dims[0].shape, low_high=(
                            min_val, max_val))
                    finput_tensors.append(finput)

    if test_results:
        # Execution on float inputs
        qout = G.execute(finput_tensors.copy(), quantize=True, rnn_reset=settings.get('rnn_reset'))

        qoutput_tensors = {}
        for params in G.output_nodes():
            if params.not_used:
                continue
            qoutput_tensors[params.name] = qout[params.step_idx][0]
        for i, params in enumerate(G.input_nodes()):
            inp = qout[params.step_idx][0]
            qtype = G.quantization[params.name].out_qs[0]
            # input descriptors need to be added quantized to the execute on target
            # input list so they are properly quantized
            if isinstance(finput_tensors[i], InputTensorDescriptor):
                qinput_tensors.append(finput_tensors[i].quantize(qtype))
            else:
                qinput_tensors.append(inp)
            np.save(os.path.join(project_folder,
                                 f"Nntool_{params.name.capitalize()}.npy"), qtype.dequantize(inp))
        input_tensors = qinput_tensors
    elif finput_tensors is not None and input_tensors is None:
        input_tensors = [G.quantization[inp.name].out_qs[0].quantize(finput_tensors[i])
                         for i, inp in enumerate(G.input_nodes())]

    if cmake and settings.get('use_vfs') and not memory_configuration:
        memory_configuration = MemoryConfiguration.from_graph_and_opts(
            G, code_gen.opts, use_ssbl=settings.get('use_ssbl', True))

    if memory_configuration:
        code_gen.set_memory_configuration(memory_configuration)

    if gen_proj_template:
        main = os.path.join(project_folder, f"{code_gen.project_name}")
        main_c = main + '.c'
        main_h = main + '.h'
        common_mk = os.path.join(project_folder, "common.mk")
        nntool_script = os.path.join(project_folder, "nntool_script")
        if overwrite or not os.path.exists(main_c):
            with open(os.path.join(project_folder, f"{code_gen.project_name}.c"), "w", encoding="utf-8") as output_fp:
                output_fp.write(generate_main_appl_template(
                    G, code_gen, input_tensors, qoutput_tensors, tolerance, cmake=cmake, 
                    verbose=verbose, write_out_to_file=write_out_to_file, skip_emul_code=platform.lower() != "emul"))
        if overwrite or not os.path.exists(main_h):
            with open(os.path.join(project_folder, f"{code_gen.project_name}.h"), "w", encoding="utf-8") as output_fp:
                output_fp.write(generate_main_appl_header(G, code_gen, skip_emul_code=platform.lower() != "emul"))

    if input_tensors:
        for i, node in enumerate(G.input_nodes()):
            inp = input_tensors[i]
            name = node.name.capitalize()
            qtype = G.quantization[node.name].out_qs[0]
            if overwrite or not os.path.exists(f"{name}.bin"):
                if isinstance(inp, InputTensorDescriptor):
                    tensor = inp.get_file_contents(node.out_dims[0].shape, qtype)
                else:
                    tensor = inp
                tensor = tensor.astype(qtype.dtype, order='C', casting='unsafe', copy=True)
                with open(os.path.join(project_folder, f"{name}.bin"), "wb") as in_f:
                    tensor.tofile(in_f)

    if dump_tensors:
        try:
            if isinstance(dump_tensors, bool):
                raise ValueError()
            dump_tensors = int(dump_tensors)
        except ValueError:
            dump_tensors = 7 if dump_tensors else 0

    if memory_configuration:
        with open(os.path.join(project_folder, code_gen.opts["flash_layout_file"]), "w", encoding="utf-8") as output_fp:
            output_fp.write(memory_configuration.get_layout())

    if gen_atproject:
        if dump_tensors:
            code_gen.opts['graph_dump_tensor'] = dump_tensors
            if use_semihosting:
                code_gen.opts['graph_dump_tensor_to_file'] = 1

        with open(os.path.join(model_directory, code_gen.opts["model_file"]), "w", encoding="utf-8") as output_fp:
            output_fp.write(default_template(G, code_generator=code_gen))
        with open(os.path.join(model_directory, code_gen.opts["basic_kernel_source_file"]), "w", encoding="utf-8") as output_fp:
            output_fp.write(basic_kernel_source_template(
                G, code_generator=code_gen))
        with open(os.path.join(model_directory, code_gen.opts["basic_kernel_header_file"]), "w", encoding="utf-8") as output_fp:
            output_fp.write(basic_kernel_header_template(
                G, code_generator=code_gen))

        # else:
        #     write_empty(model_directory, code_gen.opts["basic_kernel_source_file"],
        #                 "no expressions used")
        #     write_empty(model_directory, code_gen.opts["basic_kernel_header_file"],
        #                 "no expressions used")
        if write_constants:
            code_gen.write_constants(tensor_directory=tensor_directory)

        header_file = os.path.join(model_directory, os.path.splitext(
            code_gen.opts["model_file"])[0] + "Infos.h")
        with open(header_file, "w", encoding="utf-8") as output_fp:
            output_fp.write(header_template(G, code_generator=code_gen))

    elif overwrite or not os.path.exists(nntool_script):
        with open(nntool_script, 'w', encoding="utf-8") as fp:
            # NOTE - gen_template_project is excluded so that tests work. Normally it will not be in the
            # history.
            fp.writelines(process_script(script_commands))
            # always add performance since the main template uses it
            for setting in ['set graph_produce_node_names true',
                            'set graph_produce_operinfos true',
                            'set graph_monitor_cycles true']:
                fp.write(f'{setting}\n')
            # always add memory setting
            for setting in ['set l3_flash_device $(MODEL_L3_FLASH)',
                            'set l3_ram_device $(MODEL_L3_RAM)']:
                fp.write(f'{setting}\n')
            if dump_tensors:
                fp.write(f'set graph_dump_tensor {dump_tensors}\n')

            if script_commands[-1] != "save_state":
                fp.write('save_state\n')

    if gen_proj_template and (overwrite or not os.path.exists(common_mk)):
        open_args = parse_last_open(script_commands)
        open_args = build_last_open_args(open_args) if open_args else ""
        with open(os.path.join(project_folder, "CMakeLists.txt" if cmake else "common.mk"), "w", encoding="utf-8") as output_fp:
            if cmake:
                if gen_atproject:
                    if send_to_uart is not None:
                        uart = {
                            'port': '/dev/ttyUSB1',
                            'baudrate': 115200,
                            'flow_control': False
                        }
                        uart.update(send_to_uart)
                    else:
                        uart = {}

                    model_path = os.path.join(model_directory_rel, code_gen.opts["model_file"])
                    expr_path = os.path.join(model_directory_rel, code_gen.opts["basic_kernel_source_file"])
                    output_fp.write(generate_main_cmakelists_atmodel(
                        G, code_gen, quantized, model_path, expr_path, tensor_directory_rel, gpio_meas,
                        skip_emul_code=platform.lower() != "emul",
                        rules_to_gen_at_model=pyscript_to_gen_atmodel is not None,
                        runner_args=runner_args))
                    with open(os.path.join(project_folder, "sdk.config"), "w", encoding="utf-8") as config_fp:
                        config_fp.write(generate_main_cmakelists_atmodel_config(
                            G, code_gen, quantized, model_path,
                            usb_serial=uart.get('port'),
                            usb_serial_baud=uart.get('baudrate')))
                else:
                    output_fp.write(generate_main_cmakelists(
                        G, code_gen, quantized, open_args=open_args, gpio_meas=gpio_meas,
                        skip_emul_code=platform.lower() != "emul",
                        runner_args=runner_args))
                    with open(os.path.join(project_folder, "sdk.config"), "w", encoding="utf-8") as config_fp:
                        config_fp.write(generate_main_cmakelists_config(
                            G, code_gen, quantized, open_args=open_args))
            else:
                if gen_atproject:
                    model_path = os.path.join(model_directory_rel, code_gen.opts["model_file"])
                    expr_path = os.path.join(model_directory_rel, code_gen.opts["basic_kernel_source_file"])
                    output_fp.write(generate_main_appl_make_atproject(
                        G, code_gen, quantized, model_path, expr_path, tensor_directory_rel, gpio_meas))
                else:
                    output_fp.write(generate_main_appl_make(
                        G, code_gen, quantized, open_args=open_args))

    ignore_function = None if overwrite else skip_existing_files(
        project_folder)
    if not cmake:
        shutil.copytree(
            os.path.join(
                os.environ.get("NNTOOL_DIR"),
                'nntool/generation/project_template'),
            project_folder,
            dirs_exist_ok=True, ignore=ignore_function)

    if pyscript_to_gen_atmodel:
        with open(
            os.path.join(project_folder, f"gen_{code_gen.project_name}_at_model.py"),
            "w",
            encoding="utf-8") as output_fp:
            output_fp.write(gen_at_model_script_template(
                code_gen,
                include_not_implemented=not TEST_MODE.get('testing'),
                quantization_options=G.quantization.graph_options if TEST_MODE.get('testing') else None))
    if not gen_atproject or pyscript_to_gen_atmodel:
        try:
            shutil.copy(G.filename, os.path.join(
                project_folder, os.path.split(G.filename)[1]))
        except shutil.SameFileError:
            pass
    return code_gen
