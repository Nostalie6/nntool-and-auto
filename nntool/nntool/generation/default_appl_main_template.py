# pylint: disable=line-too-long, pointless-string-statement, unused-variable

# Used in template
# pylint: disable=unused-import
import os

from typing import Union
from nntool.generation.memory_device_info import AT_L3_RAM_DEVICES
from nntool.graph.types.input_output import InputOutputNNNodeBase
from nntool.utils.memory_devices import MemoryArea

from .templet import stringfunction

GWT_HEADER = '''
/*
 * Copyright (C) 2017 GreenWaves Technologies
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD license.  See the LICENSE file for details.
 *
 */
'''

def DevVarName(type):
    if type == "AT_MEM_UNDEF":
        return "Undef"
    if type == "AT_MEM_L3_HRAM":
        return "HyperRam"
    if type == "AT_MEM_L3_QSPIRAM":
        return "QspiRam"
    if type == "AT_MEM_L3_OSPIRAM":
        return "OspiRam"
    if type == "AT_MEM_L3_DEFAULTRAM":
        return "DefaultRam"
    if type == "AT_MEM_L3_HFLASH":
        return "HyperFlash"
    if type == "AT_MEM_L3_QSPIFLASH":
        return "QspiFlash"
    if type == "AT_MEM_L3_OSPIFLASH":
        return "OspiFlash"
    if type == "AT_MEM_L3_MRAMFLASH":
        return "EmramFlash"
    if type == "AT_MEM_L3_DEFAULTFLASH":
        return "DefaultFlash"
    return "MemNotKnown"

def gen_graph_descr_setup(flash_type, privileged_type):
    if not flash_type and not privileged_type:
        return ""
    flash_name = f"&{DevVarName(flash_type)}" if flash_type is not None else "0"
    priv_name = f"&{DevVarName(privileged_type)}" if privileged_type is not None else "0"
    return f"GraphDescr = (CNN_Graph_Descr_T) {{0, {flash_name}, 0, 0, {priv_name}}};"

def gen_flash_ext_def(flash_type: Union[str, MemoryArea]):
    if not flash_type:
        return ""
    if isinstance(flash_type, MemoryArea):
        return f'AT_VFS_FS_T Pri{flash_type.vfs_priority}VFS;'
    dev_var_name = DevVarName(flash_type)
    return f'AT_{dev_var_name.upper()}_FS_T {dev_var_name};'

def gen_flash_ext_init(flash_type: Union[str, MemoryArea], graphname, privileged=False, reentrant=False):
    if not flash_type:
        return ""
    if isinstance(flash_type, MemoryArea):
        at_mem_area = flash_type.at_mem_location
        dev_var_name = f'Pri{flash_type.vfs_priority}VFS'
        type_prefix = "VFS"
        const_file = f"{graphname}_{flash_type.filename}"
        cfg_name = flash_type.at_devcfg_varname
    else:
        at_mem_area = flash_type
        type_prefix = dev_var_name = DevVarName(flash_type)
        const_file = f"{graphname}_L3_{'Privileged' if privileged else ''}Flash_Const.dat"
        cfg_name = "0"

    if reentrant:
        open_statement = f'AT_{type_prefix.upper()}_FS_OPEN((AT_{type_prefix.upper()}_FS_T *) GraphDescr.{"Privileged" if privileged else ""}Flash, &{dev_var_name}Conf, 0, 0, &Error);'
    else:
        open_statement = f'AT_{type_prefix.upper()}_FS_OPEN(&{dev_var_name}, &{dev_var_name}Conf, {cfg_name}, "{const_file}", &Error);'

    return f'''    {{
        /* {dev_var_name.upper()} Externally managed */
        AT_{type_prefix.upper()}_FS_CONF_T {dev_var_name}Conf;

        int Error;
        AT_{type_prefix.upper()}_FS_CONF_INIT(&{dev_var_name}Conf, {at_mem_area}, 0);
        {open_statement}
        if (Error) {{
            printf("Error opening {dev_var_name.upper()}\\n");
            return -6;
        }}
    }}'''

def gen_ram_ext_def(ram_type):
    dev_var_name = DevVarName(ram_type)
    return f'AT_{dev_var_name.upper()}_T {dev_var_name};'

def gen_ram_ext_init(ram_type):
    dev_var_name = DevVarName(ram_type)
    return f'''{{
        /* {dev_var_name.upper()} Externally managed */
        AT_{dev_var_name.upper()}_CONF_T {dev_var_name}Conf;

        int Error;
        AT_{dev_var_name.upper()}_CONF_INIT(&{dev_var_name}Conf, {ram_type}, 0);
        AT_{dev_var_name.upper()}_OPEN(&{dev_var_name}, &{dev_var_name}Conf, &Error);
        if (Error) {{
            printf("Error opening {dev_var_name.upper()}\\n");
            return -6;
        }}
    }}'''

def need_l3_dev(code_gen):
    return code_gen.opts['l3_ram_ext_managed'] or \
        code_gen.opts["default_input_home_location"] in AT_L3_RAM_DEVICES or \
            any([n.at_options.out_home_mem_loc in AT_L3_RAM_DEVICES for n in code_gen.G.nodes(InputOutputNNNodeBase)])

@stringfunction
# pylint: disable=unused-argument
def generate_main_appl_template(G, gen, test_inputs=None, test_outputs=None, tolerance=0.0, inputs_from_files=False, cmake=False, verbose=True, write_out_to_file=False, skip_emul_code=False):
    '''
${GWT_HEADER}

/* Autotiler includes. */
#include "${gen.project_name}.h"
#include "${gen.project_name}Kernels.h"
#include "gaplib/fs_switch.h"
#include "measurments_utils.h"
${?gen.opts.get("vcd_trace") | "#include <pmsis/platforms/gvsoc.h>"?}

#ifndef STACK_SIZE
#define STACK_SIZE      1024
#endif

${?gen.opts.get("graph_runner_re_entrant") | "CNN_Graph_Descr_T GraphDescr;\\nvoid * GraphCtxt;"?}

${gen.flash_ext_addr} ${gen.project_name}_L3_Flash = 0;
${?gen.opts.get("privileged_l3_flash_device") | f"{gen.flash_ext_addr} {gen.project_name}_L3_PrivilegedFlash = 0;"?}
${gen_flash_ext_def(gen.get_ext_flash_device())}
${gen_flash_ext_def(gen.get_ext_priviledged_flash_device())}
${?need_l3_dev(gen) | gen_ram_ext_def(gen.opts['l3_ram_device'])?}

${gen.generate_main_appl_in_def(test_inputs)}
${gen.generate_main_appl_out_def(test_outputs)}

${gen.generate_main_input_copy(test_inputs, cmake=cmake)}
${gen.generate_main_output_write(write_out_to_file, cmake=cmake)}
${gen.generate_output_check(tolerance, verbose) if test_outputs else ""}

${gen.generate_vfs_config_vars()}

static void cluster(void * arg)
{
    #ifdef PERF
    printf("Start timer\\n");
    gap_cl_starttimer();
    gap_cl_resethwtimer();
    #endif
    int iteration = (int) arg;
    ${gen.project_name}${gen.graph_name_suffix}_ConstructCluster();
GPIO_HIGH();
    ${gen.project_name}${gen.graph_name_suffix}(${?gen.opts.get("graph_runner_re_entrant")|"GraphCtxt, "?}${gen.gen_inout_list()}${?gen.opts.get("graph_runner_re_entrant")|", 0"?});
GPIO_LOW();
    printf("Runner completed: %d\\n", iteration);
}

int main(int argc, char *argv[])
{
    printf("\\n\\n\\t *** NNTOOL ${gen.project_name} Example ***\\n\\n");
    printf("Entering main controller\\n");
${?not skip_emul_code|"#ifndef __EMUL__"?}
    /* Configure And open cluster. */
    OPEN_GPIO_MEAS();
    struct pi_device cluster_dev;
    struct pi_cluster_conf cl_conf;
    pi_cluster_conf_init(&cl_conf);
    cl_conf.cc_stack_size = STACK_SIZE;

    cl_conf.id = 0; /* Set cluster ID. */
                    // Enable the special icache for the master core
    cl_conf.icache_conf = PI_CLUSTER_MASTER_CORE_ICACHE_ENABLE |
                    // Enable the prefetch for all the cores, it's a 9bits mask (from bit 2 to bit 10), each bit correspond to 1 core
                    PI_CLUSTER_ICACHE_PREFETCH_ENABLE |
                    // Enable the icache for all the cores
                    PI_CLUSTER_ICACHE_ENABLE;

    pi_open_from_conf(&cluster_dev, (void *) &cl_conf);
    if (pi_cluster_open(&cluster_dev))
    {
        printf("Cluster open failed !\\n");
        return -4;
    }

    /* Frequency Settings: defined in the Makefile */
    int cur_fc_freq = pi_freq_set(PI_FREQ_DOMAIN_FC, FREQ_FC*1000*1000);
    int cur_cl_freq = pi_freq_set(PI_FREQ_DOMAIN_CL, FREQ_CL*1000*1000);
    int cur_pe_freq = pi_freq_set(PI_FREQ_DOMAIN_PERIPH, FREQ_PE*1000*1000);
    if (cur_fc_freq == -1 || cur_cl_freq == -1 || cur_pe_freq == -1)
    {
        printf("Error changing frequency !\\nTest failed...\\n");
        return -4;
    }
	printf("FC Frequency = %d Hz CL Frequency = %d Hz PERIPH Frequency = %d Hz\\n", 
            pi_freq_get(PI_FREQ_DOMAIN_FC), pi_freq_get(PI_FREQ_DOMAIN_CL), pi_freq_get(PI_FREQ_DOMAIN_PERIPH));

	#ifdef VOLTAGE
	pi_pmu_voltage_set(PI_PMU_VOLTAGE_DOMAIN_CHIP, VOLTAGE);
	pi_pmu_voltage_set(PI_PMU_VOLTAGE_DOMAIN_CHIP, VOLTAGE);
	#endif
	printf("Voltage: %dmV\\n", pi_pmu_voltage_get(PI_PMU_VOLTAGE_DOMAIN_CHIP));
${?not skip_emul_code|"#endif"?}
    ${?gen.opts.get("graph_runner_re_entrant")|gen_graph_descr_setup(gen.get_ext_flash_device(), gen.get_ext_priviledged_flash_device())?}
${gen_flash_ext_init(gen.get_ext_flash_device(), gen.G.name, reentrant=gen.opts.get("graph_runner_re_entrant"))}
${gen_flash_ext_init(gen.get_ext_priviledged_flash_device(), gen.G.name, privileged=True, reentrant=gen.opts.get("graph_runner_re_entrant"))}
    ${?need_l3_dev(gen)|gen_ram_ext_init(gen.opts['l3_ram_device'])?}

    // IMPORTANT - MUST BE CALLED AFTER THE CLUSTER IS SWITCHED ON!!!!
    printf("Constructor\\n");
    int ConstructorErr = ${gen.project_name}${gen.graph_name_suffix}_Construct(${"&GraphDescr" if gen.opts.get("graph_runner_re_entrant") else ("0" if gen.opts.get("graph_warm_construct") else "")});
    if (ConstructorErr)
    {
        printf("Graph constructor exited with error: (%s)\\n", GetAtErrorName(ConstructorErr));
        return -6;
    }
    ${"GraphCtxt = " + gen.project_name + gen.graph_name_suffix + "_AllocCtxt(&GraphDescr, 0, 0, 0, 0, &ConstructorErr);" if gen.opts.get("graph_runner_re_entrant") else ""}

    /*
     * Put here Your input settings
     */
    if (open_inputs()) return -7;
    if (open_outputs()) return -8;
    printf("Call cluster\\n");
${?not skip_emul_code|"#ifndef __EMUL__"?}
    struct pi_cluster_task task;
    pi_cluster_task(&task, (void (*)(void *))cluster, NULL);
    pi_cluster_task_stacks(&task, NULL, SLAVE_STACK_SIZE);
${?not skip_emul_code|"#endif"?}

    int iteration = 0;
    while (iteration < EXPECTED_NUM_ITERATIONS) {
        if (EXPECTED_NUM_ITERATIONS > 1) printf("Iteration: %d of %d\\n", iteration, EXPECTED_NUM_ITERATIONS);
        if (!copy_inputs(iteration)) return -9;
${?not skip_emul_code|"#ifndef __EMUL__"?}
        task.arg = (void *)iteration;
        pi_cluster_send_task_to_cl(&cluster_dev, &task);
${?not skip_emul_code|"""#else
        cluster((void *)iteration);
#endif"""?}
        write_outputs();
        iteration++;
    }
    close_inputs();
    close_outputs();
    ${"int total_errors = check_on_target();" if test_outputs else ""}
    ${(gen.project_name + gen.graph_name_suffix + "_DeAllocCtxt(GraphCtxt, 1, 1, 1, 1);") if gen.opts.get("graph_runner_re_entrant") else ""}
    ${gen.project_name}${gen.graph_name_suffix}_Destruct(${"&GraphDescr, 1, 1" if gen.opts.get("graph_runner_re_entrant") else ("0" if gen.opts.get("graph_warm_construct") else "")});
#ifdef PERF
	{
		unsigned long long int TotalCycles = 0, TotalOper = 0;
		printf("\\n");
		for (unsigned int i=0; i<(sizeof(${gen.opts.get("graph_monitor_cvar_name")})/sizeof(unsigned int)); i++) {
			TotalCycles += ${gen.opts.get("graph_monitor_cvar_name")}[i]; TotalOper += ${gen.opts.get("graph_produce_operinfos_cvar_name")}[i];
		}
		for (unsigned int i=0; i<(sizeof(${gen.opts.get("graph_monitor_cvar_name")})/sizeof(unsigned int)); i++) {
			printf("%45s: Cycles: %12u, Cyc%%: %5.1f%%, Operations: %12u, Op%%: %5.1f%%, Operations/Cycle: %f\\n", ${gen.opts.get("graph_produce_node_cvar_name")}[i], ${gen.opts.get("graph_monitor_cvar_name")}[i], 100*((float) (${gen.opts.get("graph_monitor_cvar_name")}[i]) / TotalCycles), ${gen.opts.get("graph_produce_operinfos_cvar_name")}[i], 100*((float) (${gen.opts.get("graph_produce_operinfos_cvar_name")}[i]) / TotalOper), ((float) ${gen.opts.get("graph_produce_operinfos_cvar_name")}[i])/ ${gen.opts.get("graph_monitor_cvar_name")}[i]);
		}
		printf("\\n");
		printf("%45s: Cycles: %12llu, Cyc%%: 100.0%%, Operations: %12llu, Op%%: 100.0%%, Operations/Cycle: %f\\n", "Total", TotalCycles, TotalOper, ((float) TotalOper)/ TotalCycles);
		printf("\\n");
	}
#endif

    printf("Ended\\n");
    ${"return total_errors;" if test_outputs else "return 0;"}
}

'''

@stringfunction
# pylint: disable=unused-argument
def generate_main_appl_header(G, gen, skip_emul_code=False):
    '''
#ifndef __${gen.project_name}_H__
#define __${gen.project_name}_H__

#define __PREFIX(x) ${gen.project_name} ## x
// Include basic GAP builtins defined in the Autotiler
#include "at_api.h"
${?not skip_emul_code|"""#ifdef __EMUL__
#include <sys/types.h>
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/param.h>
#include <string.h>
#endif"""?}
extern ${gen.flash_ext_addr} ${gen.project_name}_L3_Flash;
${?gen.opts.get("privileged_l3_flash_device")|f"extern {gen.flash_ext_addr} {gen.project_name}_L3_PrivilegedFlash;"?}
#endif
'''

@stringfunction
# pylint: disable=unused-argument
def generate_main_appl_make(G, gen, quantized, open_args=""):
    '''
NNTOOL=nntool
${"MODEL_SQ8=1"  if gen.G.has_expressions or "scaled" in gen.G.quantization.schemes_present or any(qrec.cache.get("ne16")  for qrec in G.quantization.values()) else "# MODEL_SQ8=1"}
${"MODEL_POW2=1" if "symmetric" in gen.G.quantization.schemes_present else "# MODEL_POW2=1"}
${"MODEL_FP16=1" if any(qrec.ktype == "float"  for qrec in G.quantization.values()) else "# MODEL_FP16=1"}
${"MODEL_NE16=1" if any(qrec.cache.get("ne16")  for qrec in G.quantization.values()) else "# MODEL_NE16=1"}

${?not gen.has_constants|"MODEL_HAS_NO_CONSTANTS=1"?}
MODEL_SUFFIX?=
MODEL_PREFIX?=${gen.project_name}
MODEL_PYTHON=python3
MODEL_BUILD=BUILD_MODEL$(MODEL_SUFFIX)

TRAINED_MODEL = ${os.path.split(G.filename)[1]}

MODEL_EXPRESSIONS = ${"$(MODEL_BUILD)/" + gen.opts.get('basic_kernel_source_file')}

NNTOOL_EXTRA_FLAGS += ${open_args}
${?quantized|"MODEL_QUANTIZED=1"?}

# Options for the memory settings: will require
# set l3_flash_device $(MODEL_L3_FLASH)
# set l3_ram_device $(MODEL_L3_RAM)
# in the nntool_script
# FLASH and RAM type
FLASH_TYPE = ${"MRAM" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_MRAMFLASH' else \
               "QSPI" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_QSPIFLASH' else \
               "OSPI" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_OSPIFLASH' else \
               "DEFAULT" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_DEFAULTFLASH' else \
               "HYPER"}
RAM_TYPE   = ${"QSPI" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_QSPIRAM' else \
               "OSPI" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_OSPIRAM' else \
               "DEFAULT" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_DEFAULTRAM' else \
               "HYPER"}

ifeq '$(FLASH_TYPE)' 'HYPER'
    MODEL_L3_FLASH=AT_MEM_L3_HFLASH
else ifeq '$(FLASH_TYPE)' 'MRAM'
    MODEL_L3_FLASH=AT_MEM_L3_MRAMFLASH
    READFS_FLASH = target/chip/soc/mram
else ifeq '$(FLASH_TYPE)' 'QSPI'
    MODEL_L3_FLASH=AT_MEM_L3_QSPIFLASH
    READFS_FLASH = target/board/devices/spiflash
else ifeq '$(FLASH_TYPE)' 'OSPI'
    MODEL_L3_FLASH=AT_MEM_L3_OSPIFLASH
else ifeq '$(FLASH_TYPE)' 'DEFAULT'
    MODEL_L3_FLASH=AT_MEM_L3_DEFAULTFLASH
endif

ifeq '$(RAM_TYPE)' 'HYPER'
    MODEL_L3_RAM=AT_MEM_L3_HRAM
else ifeq '$(RAM_TYPE)' 'QSPI'
    MODEL_L3_RAM=AT_MEM_L3_QSPIRAM
else ifeq '$(RAM_TYPE)' 'OSPI'
    MODEL_L3_RAM=AT_MEM_L3_OSPIRAM
else ifeq '$(RAM_TYPE)' 'DEFAULT'
    MODEL_L3_RAM=AT_MEM_L3_DEFAULTRAM
endif

ifeq '$(TARGET_CHIP_FAMILY)' 'GAP9'
    FREQ_CL?=370
    FREQ_FC?=370
    FREQ_PE?=370
else
    ifeq '$(TARGET_CHIP)' 'GAP8_V3'
    FREQ_CL?=175
    else
    FREQ_CL?=50
    endif
    FREQ_FC?=250
    FREQ_PE?=250
endif

# Memory sizes for cluster L1, SoC L2 and Flash
TARGET_L1_SIZE = ${gen.opts['l1_size']}
TARGET_L2_SIZE = ${gen.opts['l2_size']}
TARGET_L3_SIZE = ${gen.opts['l3_size']}

# Cluster stack size for master core and other cores
CLUSTER_STACK_SIZE=${gen.opts['cluster_stack_size']}
CLUSTER_SLAVE_STACK_SIZE=${gen.opts['cluster_slave_stack_size']}

${?not gen.G.old_dsp_lib|"CONFIG_NEW_TILER_DSP_LIB = 1"?}

NNTOOL_SCRIPT = nntool_script
# define STD_FLOAT if float16 in use
${?gen.std_float_type_define()|"APP_CFLAGS += -DSTD_FLOAT"?}
# load math library if float expressions in use
${?gen.G.has_expressions and "float" in gen.G.quantization.schemes_present|"APP_LDFLAGS += -lm"?}
$(info GEN ... $(CNN_GEN))

'''

@stringfunction
# pylint: disable=unused-argument
def generate_main_appl_make_atproject(G, gen, quantized, model_path, expr_path, tensors_path, gpio_meas):
    '''
NNTOOL=nntool
${"MODEL_SQ8=1"  if gen.G.has_expressions or "scaled" in G.quantization.schemes_present or any(qrec.cache.get("ne16")  for qrec in G.quantization.values()) else "# MODEL_SQ8=1"}
${"MODEL_POW2=1" if "symmetric" in G.quantization.schemes_present else "# MODEL_POW2=1"}
${"MODEL_FP16=1" if "float" in G.quantization.schemes_present else "# MODEL_FP16=1"}
${"MODEL_NE16=1" if any(qrec.cache.get("ne16") for qrec in G.quantization.values()) else "# MODEL_NE16=1"}

${"MODEL_HAS_NO_CONSTANTS=1" if not gen.has_constants else ""}
MODEL_SUFFIX?=
MODEL_PREFIX?=${gen.project_name}
MODEL_PYTHON=python3
MODEL_BUILD=BUILD_MODEL$(MODEL_SUFFIX)

AT_MODEL_PATH=${model_path}
AT_TENSORS_DIR=${tensors_path}

MODEL_EXPRESSIONS = ${expr_path}

${"MODEL_QUANTIZED=1" if quantized else ""}

# Memory sizes for cluster L1, SoC L2 and Flash
TARGET_L1_SIZE = ${gen.opts['l1_size']}
TARGET_L2_SIZE = ${gen.opts['l2_size']}
TARGET_L3_SIZE = ${gen.opts['l3_size']}

# Options for the memory settings: will require
# set l3_flash_device $(MODEL_L3_FLASH)
# set l3_ram_device $(MODEL_L3_RAM)
# in the nntool_script
# FLASH and RAM type
FLASH_TYPE = ${"MRAM" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_MRAMFLASH' else \
               "QSPI" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_QSPIFLASH' else \
               "OSPI" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_OSPIFLASH' else \
               "DEFAULT" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_DEFAULTFLASH' else \
               "HYPER"}
RAM_TYPE   = ${"QSPI" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_QSPIRAM' else \
               "OSPI" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_OSPIRAM' else \
               "DEFAULT" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_DEFAULTRAM' else \
               "HYPER"}

ifeq '$(FLASH_TYPE)' 'HYPER'
    MODEL_L3_FLASH=AT_MEM_L3_HFLASH
else ifeq '$(FLASH_TYPE)' 'MRAM'
    MODEL_L3_FLASH=AT_MEM_L3_MRAMFLASH
    READFS_FLASH = target/chip/soc/mram
else ifeq '$(FLASH_TYPE)' 'QSPI'
    MODEL_L3_FLASH=AT_MEM_L3_QSPIFLASH
    READFS_FLASH = target/board/devices/spiflash
else ifeq '$(FLASH_TYPE)' 'OSPI'
    MODEL_L3_FLASH=AT_MEM_L3_OSPIFLASH
else ifeq '$(FLASH_TYPE)' 'DEFAULT'
    MODEL_L3_FLASH=AT_MEM_L3_DEFAULTFLASH
endif

ifeq '$(RAM_TYPE)' 'HYPER'
    MODEL_L3_RAM=AT_MEM_L3_HRAM
else ifeq '$(RAM_TYPE)' 'QSPI'
    MODEL_L3_RAM=AT_MEM_L3_QSPIRAM
else ifeq '$(RAM_TYPE)' 'OSPI'
    MODEL_L3_RAM=AT_MEM_L3_OSPIRAM
else ifeq '$(RAM_TYPE)' 'DEFAULT'
    MODEL_L3_RAM=AT_MEM_L3_DEFAULTRAM
endif

ifeq '$(TARGET_CHIP_FAMILY)' 'GAP9'
    FREQ_CL?=370
    FREQ_FC?=370
    FREQ_PE?=370
else
    ifeq '$(TARGET_CHIP)' 'GAP8_V3'
    FREQ_CL?=175
    else
    FREQ_CL?=50
    endif
    FREQ_FC?=250
    FREQ_PE?=250
endif

# Cluster stack size for master core and other cores
CLUSTER_STACK_SIZE=${gen.opts['cluster_stack_size']}
CLUSTER_SLAVE_STACK_SIZE=${gen.opts['cluster_slave_stack_size']}

${"APP_CFLAGS += -I" + os.path.split(expr_path)[0] if os.path.split(expr_path)[0] else ""}
${"CFLAGS += -I" + os.path.split(expr_path)[0] if os.path.split(expr_path)[0] else ""}

# define STD_FLOAT if float16 in use
${"APP_CFLAGS += -DSTD_FLOAT" if gen.std_float_type_define() else ""}
# load math library if float expressions in use
${"APP_LDFLAGS += -lm" if gen.G.has_expressions and "float" in gen.G.quantization.schemes_present else ""}
${"APP_CFLAGS += -DGPIO_MEAS" if gpio_meas else ""}

${?not gen.G.old_dsp_lib|"CONFIG_NEW_TILER_DSP_LIB = 1"?}

NNTOOL_SCRIPT = nntool_script
$(info GEN ... $(CNN_GEN))

'''
