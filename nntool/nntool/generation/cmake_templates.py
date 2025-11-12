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

# os import is required even if greyed
import os
from .templet import stringfunction

def make_cmake_list(args):
    return "\n" + "\n".join(f'    {repr(arg)}' for arg in args) + "\n"

@stringfunction
# pylint: disable=unused-argument
def generate_main_cmakelists_config(G, gen, quantized, open_args=""):
    '''
CONFIG_CNN_SQ8=${"y" if gen.G.has_expressions or "scaled" in gen.G.quantization.schemes_present or
                 any(qrec.cache.get("ne16") for qrec in G.quantization.values()) else "n"}
CONFIG_CNN_POW2=${"y" if "symmetric" in gen.G.quantization.schemes_present else "n"}
CONFIG_CNN_FP16=${"y" if any(qrec.ktype == "float"
                  for qrec in G.quantization.values()) else "n"}
CONFIG_CNN_NE16=${"y" if any(qrec.cache.get("ne16")
                  for qrec in G.quantization.values()) else "n"}
CONFIG_MODEL_HAS_NO_CONSTANTS=${"y" if not gen.has_constants else "n"}
CONFIG_MODEL_FLASH_TYPE_${"MRAM" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_MRAMFLASH' else \
               "QSPI" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_QSPIFLASH' else \
               "OSPI" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_OSPIFLASH' else \
               "DEFAULT" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_DEFAULTFLASH' else \
               "HYPER"}=y
CONFIG_MODEL_RAM_TYPE_${"QSPI" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_QSPIRAM' else \
               "OSPI" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_OSPIRAM' else \
               "DEFAULT" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_DEFAULTRAM' else \
               "HYPER"}=y

# Memory sizes for cluster L1, SoC L2 and Flash
CONFIG_MODEL_L1_MEMORY=${gen.opts['l1_size']}
CONFIG_MODEL_L2_MEMORY=${gen.opts['l2_size']}
CONFIG_MODEL_L3_MEMORY=${gen.opts['l3_size']}
CONFIG_MODEL_L2STATIC_MEMORY=${gen.opts['graph_l2_static_memory_budget']}
CONFIG_MODEL_L3STATIC_MEMORY=${gen.opts['graph_l3_static_memory_budget']}
CONFIG_MODEL_LOGLEVEL=${gen.opts['at_loglevel']}
CONFIG_MODEL_GEN_EXTRAARGS="${gen.opts.get('gen_extraargs', '')}"

# Cluster stack size for master core and other cores
CONFIG_CL_MASTER_CORE_STACK_SIZE=${gen.opts['cluster_stack_size']}
CONFIG_CL_SLAVE_CORE_STACK_SIZE=${gen.opts['cluster_slave_stack_size']}

CONFIG_ENABLE_NNTOOL=y
CONFIG_LIB_GAP_LIB=y
CONFIG_LIB_GAP_LIB_IMG_IO=y
CONFIG_LIB_GAP_LIB_WAV_IO=y

CONFIG_DRIVER_HOSTFS=y
CONFIG_DRIVER_READFS=y
CONFIG_DRIVER_LITTLEFS=y
CONFIG_DRIVER_VFS=y

${{
if gen.opts['target'].lower()=="gap9_v2":
  out.append("\\n".join([
    "CONFIG_BOARD_GAP9_V2_VIRTUAL=y",
    "CONFIG_BOARD_GAP9MOD_V1_0_B=n",
    "CONFIG_BOARD_GAP9EVK_V1_3=n",
  ]) + "\\n")
elif gen.opts['target'].lower()=="gap9_evk_audio":
  out.append("\\n".join([
    "CONFIG_BOARD_GAP9_V2_VIRTUAL=n",
    "CONFIG_BOARD_GAP9MOD_V1_0_B=y",
    "CONFIG_BOARD_GAP9EVK_V1_3=y",
  ]) + "\\n")
out.append("\\n".join([
    "CONFIG_DRIVER_TYPE_FLASH=y",
    "CONFIG_DRIVER_TYPE_RAM=y",
]) + "\\n")
}}



# Board settings
CONFIG_PLATFORM_GVSOC=${"y" if gen.opts['platform'].lower()=="gvsoc" else "n"}
CONFIG_PLATFORM_BOARD=${"y" if gen.opts['platform'].lower()=="board" else "n"}
CONFIG_MODEL_EMUL=${"y" if gen.opts['platform'].lower()=="emul" else "n"}
CONFIG_DRIVER_CLUSTERDECOMPRESSOR=${"y" if gen.G.has_compressed_constants else "n"}

# NNTool settings
CONFIG_NNTOOL_EXTRA_FLAGS="${open_args}${"-q" if quantized else ""}"
CONFIG_NNTOOL_SCRIPT_PATH="nntool_script"
CONFIG_NNTOOL_MODEL_PATH="${os.path.split(G.filename)[1]}"
CONFIG_NNTOOL_EXPRESSIONS_SRC="${gen.opts['basic_kernel_source_file']}"

# Autotiler libraries float type
CONFIG_MODEL_FLOAT16_TYPE_IEEE16=${"y" if gen.std_float_type_define() else "n"}
CONFIG_MODEL_FLOAT16_TYPE_BFLOAT16=${"y" if not gen.std_float_type_define() else "n"}
CONFIG_MODEL_DSP_FLOAT16_TYPE_BFLOAT16=${"y" if gen.dsp_std_float_type_define() else "n"}
CONFIG_MODEL_DSP_FLOAT16_TYPE_IEEE16=${"y" if not gen.dsp_std_float_type_define() else "n"}

# OS float printf
CONFIG_FREERTOS_ENABLE_FLOAT_PRINTF=y
CONFIG_FREERTOS_ENABLE_FLOAT_EXPONENT_PRINTF=${"y" if any(qrec.ktype == "float"
                  for qrec in G.quantization.values()) else "n"}

${?not gen.G.old_dsp_lib|"CONFIG_NEW_TILER_DSP_LIB=y"?}
'''

@stringfunction
def emul_cmake_settings():
    '''
if (CONFIG_MODEL_EMUL)
  find_program(CCACHE_FOUND ccache)
  if (CCACHE_FOUND)
      set(CMAKE_C_COMPILER_LAUNCHER   ccache)
      set(CMAKE_CXX_COMPILER_LAUNCHER ccache)
  endif()
  target_link_libraries($${TARGET_NAME} PUBLIC m)
  set_target_properties($${TARGET_NAME} PROPERTIES COMPILE_FLAGS "-m32" LINK_FLAGS "-m32")
  if (NOT CONFIG_MODEL_HAS_NO_CONSTANTS)
    add_custom_command(TARGET $${TARGET_NAME}
      COMMENT "Copy tensors to build directory"
      POST_BUILD
      COMMAND cp $${MODEL_TENSORS} $${CMAKE_CURRENT_BINARY_DIR}
    )
  endif()
  add_custom_target(run $${CMAKE_CURRENT_BINARY_DIR}/$${TARGET_NAME})
endif()
'''

def setupos_string(skip_emul_code):
    if not skip_emul_code:
        return """if (NOT CONFIG_MODEL_EMUL)
  setupos(${TARGET_NAME})
endif ()"""
    return """setupos(${TARGET_NAME})"""

def target_name_string(gen, skip_emul_code):
    if not skip_emul_code:
        return f"""if (CONFIG_MODEL_EMUL)
  set(TARGET_NAME         {gen.project_name}_emul)
else()
  set(TARGET_NAME         {gen.project_name})
endif()
"""
    return f"""set(TARGET_NAME         {gen.project_name})"""

@stringfunction
def generate_at_script_call(target_name, use_vfs1=False, use_vfs2=False):
    '''

###############################################################################
# Build autotiler model from ONNX/TFLite model using NNTOOL API
###############################################################################

add_custom_command(
    OUTPUT $${AT_MODEL_PATH} $${MODEL_EXPRESSIONS} $${AT_TENSORS_DIR}
    COMMENT "Generate the autotiler model, tensors and expressions code: $${AT_MODEL_PATH} $${MODEL_EXPRESSIONS} $${AT_TENSORS_DIR}"
    DEPENDS $${CMAKE_CURRENT_SOURCE_DIR}/gen_${target_name}_at_model.py $${TRAINED_MODEL}
    COMMAND python3 $${CMAKE_CURRENT_SOURCE_DIR}/gen_${target_name}_at_model.py \
--at_model_path=$${AT_MODEL_PATH} \
--tensors_dir=$${AT_TENSORS_DIR} \
--trained_model=$${TRAINED_MODEL}\
${?use_vfs1 and use_vfs2|" --pri_flash_type=AT_MEM_L3_PRI1"?}\
${?use_vfs1 and use_vfs2|" --flash_type=AT_MEM_L3_PRI2"?}\
${?use_vfs1 and not use_vfs2|" --flash_type=AT_MEM_L3_PRI1"?}\
${?not (use_vfs1 or use_vfs2)|"  --flash_type=${MODEL_L3_FLASH}"?}\
 --ram_type=$${MODEL_L3_RAM}
)

add_custom_target(gen_model
    DEPENDS $${AT_MODEL_PATH} $${MODEL_EXPRESSIONS} $${AT_TENSORS_DIR}
)

add_custom_target(clean_model
  COMMENT "clean_model: removing $${AT_MODEL_PATH}"
  COMMAND rm -rf $${AT_MODEL_PATH} $${MODEL_EXPRESSIONS} $${AT_TENSORS_DIR}/*
)

'''

@stringfunction
# pylint: disable=unused-argument
def generate_main_cmakelists(G, gen, quantized, open_args="", gpio_meas=False, skip_emul_code=False, runner_args=None):
    '''
cmake_minimum_required(VERSION 3.16)

###############################################################################
# Application related definitions
###############################################################################
${target_name_string(gen, skip_emul_code)}
set(MAIN                ${gen.project_name}.c)

###############################################################################
# CMake pre initialization
###############################################################################

include($$ENV{GAP_SDK_HOME}/utils/cmake/setup.cmake)

###############################################################################
# Application's kconfig options
###############################################################################

set(NNTOOL_SCRIPT $${CMAKE_SOURCE_DIR}/model/nntool_script)

###############################################################################
# NNTool Variables 
###############################################################################

autotiler_define_gen_names($${TARGET_NAME})

nntool_setup($${TARGET_NAME})
autotiler_setup($${TARGET_NAME})

###############################################################################
# Application dependencies
###############################################################################

list(APPEND TARGET_SRCS $${MAIN}
                        $${CNN_LIB}
                        $${CONFIG_MODEL_BUILDDIR}/$${KERNEL_C}
                        $${CONFIG_MODEL_BUILDDIR}/$${CONFIG_NNTOOL_EXPRESSIONS_SRC}
)

list(APPEND TARGET_INCS -I.
                        -I$${TILER_INC}
                        -I$${TILER_EMU_INC}
                        -I$$ENV{GAP_SDK_HOME}/libs/gap_lib/include
                        -I$$ENV{GAP_SDK_HOME}/utils/power_meas_utils
                          $${CNN_LIB_INCLUDE}
                        -I$${CMAKE_CURRENT_BINARY_DIR}/$${CONFIG_MODEL_BUILDDIR}
                        -I$${CMAKE_CURRENT_SOURCE_DIR})

${"list(APPEND TARGET_CFLAGS   -O3)" if skip_emul_code else \
"""
if (CONFIG_MODEL_EMUL)
list(REMOVE_ITEM TARGET_CFLAGS
  -mno-memcpy)
list(APPEND TARGET_CFLAGS
  -g
  -m32
  -O0
  -fcommon
  -D__EMUL__)
else()
list(APPEND TARGET_CFLAGS   -O3)
endif()
"""}

${?runner_args|f'LIST(APPEND GAPY_RUNNER_ARGS {make_cmake_list(runner_args)})'?}

set(FREQ_CL 370)
set(FREQ_FC 370)
set(FREQ_PE 370)

message(STATUS "Clock speeds - Cluster $${FREQ_CL} FC $${FREQ_FC} Peripheral $${FREQ_PE}")
# math(EXPR FREQ_CL $${CONFIG_FREQUENCY_CLUSTER}/1000000 OUTPUT_FORMAT DECIMAL)
# math(EXPR FREQ_FC $${CONFIG_FREQUENCY_FC}/1000000 OUTPUT_FORMAT DECIMAL)
# math(EXPR FREQ_PE $${CONFIG_FREQUENCY_PERIPH}/1000000 OUTPUT_FORMAT DECIMAL)

list(APPEND TARGET_PREPROCESSOR -DPERF
                                -DAT_MODEL_PREFIX=$${MODEL_PREFIX}
                                -DSTACK_SIZE=$${CONFIG_CL_MASTER_CORE_STACK_SIZE}
                                -DSLAVE_STACK_SIZE=$${CONFIG_CLUSTER_SLAVE_STACK_SIZE}
                                -DFREQ_CL=$${FREQ_CL}
                                -DFREQ_FC=$${FREQ_FC}
                                -DFREQ_PE=$${FREQ_PE})

project($${TARGET_NAME} C ASM)
add_executable($${TARGET_NAME} $${TARGET_SRCS})
${?not skip_emul_code|emul_cmake_settings()?}
target_compile_options($${TARGET_NAME} PUBLIC   $${TARGET_CFLAGS}
                                                $${TARGET_INCS}
                                                $${TARGET_PREPROCESSOR})


###############################################################################
# CMake post initialization
###############################################################################
${setupos_string(skip_emul_code)}

'''

@stringfunction
# pylint: disable=unused-argument
def generate_main_cmakelists_atmodel_config(G, gen, quantized, model_path, usb_serial=None, usb_serial_baud=None):
    '''
CONFIG_CNN_SQ8=${"y" if gen.G.has_expressions or "scaled" in gen.G.quantization.schemes_present or
                 any(qrec.cache.get("ne16") for qrec in G.quantization.values()) else "n"}
CONFIG_CNN_POW2=${"y" if "symmetric" in gen.G.quantization.schemes_present else "n"}
CONFIG_CNN_FP16=${"y" if any(qrec.ktype == "float"
                  for qrec in G.quantization.values()) else "n"}
CONFIG_CNN_NE16=${"y" if any(qrec.cache.get("ne16")
                  for qrec in G.quantization.values()) else "n"}
CONFIG_MODEL_HAS_NO_CONSTANTS=${"y" if not gen.has_constants else "n"}
CONFIG_MODEL_FLASH_TYPE_${"MRAM" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_MRAMFLASH' else \
               "QSPI" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_QSPIFLASH' else \
               "OSPI" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_OSPIFLASH' else \
               "DEFAULT" if gen.opts['l3_flash_device'] == 'AT_MEM_L3_DEFAULTFLASH' else \
               "HYPER"}=y
CONFIG_MODEL_RAM_TYPE_${"QSPI" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_QSPIRAM' else \
               "OSPI" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_OSPIRAM' else \
               "DEFAULT" if gen.opts['l3_ram_device'] == 'AT_MEM_L3_DEFAULTRAM' else \
               "HYPER"}=y

# Memory sizes for cluster L1, SoC L2 and Flash
CONFIG_MODEL_L1_MEMORY=${gen.opts['l1_size']}
CONFIG_MODEL_L2_MEMORY=${gen.opts['l2_size']}
CONFIG_MODEL_L3_MEMORY=${gen.opts['l3_size']}
CONFIG_MODEL_LOGLEVEL=${gen.opts['at_loglevel']}
CONFIG_MODEL_GEN_EXTRAARGS="${gen.opts.get('gen_extraargs', '')}"
CONFIG_MODEL_L2STATIC_MEMORY=${gen.opts['graph_l2_static_memory_budget']}
CONFIG_MODEL_L3STATIC_MEMORY=${gen.opts['graph_l3_static_memory_budget']}

CONFIG_USE_PRIVILEGED_MRAM=${"y" if gen.opts['privileged_l3_flash_device'] else "n"}

# Cluster stack size for master core and other cores
CONFIG_CL_MASTER_CORE_STACK_SIZE=${gen.opts['cluster_stack_size']}
CONFIG_CL_SLAVE_CORE_STACK_SIZE=${gen.opts['cluster_slave_stack_size']}

CONFIG_ENABLE_AUTOTILER=y
CONFIG_LIB_GAP_LIB=y
CONFIG_LIB_GAP_LIB_IMG_IO=y
CONFIG_LIB_GAP_LIB_WAV_IO=y

CONFIG_DRIVER_HOSTFS=y
CONFIG_DRIVER_READFS=y
CONFIG_DRIVER_LITTLEFS=y
CONFIG_DRIVER_VFS=y

${{
if gen.opts['target'].lower()=="gap9_v2":
  out.append("\\n".join([
    "CONFIG_BOARD_GAP9_V2_VIRTUAL=y",
    "CONFIG_BOARD_GAP9MOD_V1_0_B=n",
    "CONFIG_BOARD_GAP9EVK_V1_3=n",
  ]) + "\\n")
elif gen.opts['target'].lower()=="gap9_evk_audio":
  out.append("\\n".join([
    "CONFIG_BOARD_GAP9_V2_VIRTUAL=n",
    "CONFIG_BOARD_GAP9MOD_V1_0_B=y",
    "CONFIG_BOARD_GAP9EVK_V1_3=y",
  ]) + "\\n")
out.append("\\n".join([
    "CONFIG_DRIVER_TYPE_FLASH=y",
    "CONFIG_DRIVER_TYPE_RAM=y",
]) + "\\n")
}}

# Board settings
CONFIG_PLATFORM_GVSOC=${"y" if gen.opts['platform'].lower()=="gvsoc" else "n"}
CONFIG_PLATFORM_BOARD=${"y" if gen.opts['platform'].lower()=="board" else "n"}
CONFIG_MODEL_EMUL=${"y" if gen.opts['platform'].lower()=="emul" else "n"}
CONFIG_DRIVER_CLUSTERDECOMPRESSOR=${"y" if gen.G.has_compressed_constants else "n"}

${?gen.memory_configuration and not gen.memory_configuration.use_ssbl|"CONFIG_BOOT_NO_FSBL_SSBL=y"?}

# Autotiler libraries float type
CONFIG_MODEL_FLOAT16_TYPE_IEEE16=${"y" if gen.std_float_type_define() else "n"}
CONFIG_MODEL_FLOAT16_TYPE_BFLOAT16=${"y" if not gen.std_float_type_define() else "n"}

# OS float printf
CONFIG_FREERTOS_ENABLE_FLOAT_PRINTF=y
CONFIG_FREERTOS_ENABLE_FLOAT_EXPONENT_PRINTF=${"y" if any(qrec.ktype == "float"
                  for qrec in G.quantization.values()) else "n"}
${{
if usb_serial:
  out.append("\\n".join(
  [
    "CONFIG_IO_TYPE_UART=y",
    "CONFIG_IO_TYPE_SEMIHOSTING=n",
    "CONFIG_IO_UART_FLOW_CONTROL=n"
  ]) + "\\n")
  if usb_serial_baud:
    out.append("CONFIG_IO_UART_BAUDRATE=" + str(usb_serial_baud))

}}
${?not gen.G.old_dsp_lib|"CONFIG_NEW_TILER_DSP_LIB=y"?}
'''

@stringfunction
# pylint: disable=unused-argument
def generate_main_cmakelists_atmodel(G, gen, quantized, model_path, expr_path, tensors_path, gpio_meas, skip_emul_code=False, rules_to_gen_at_model=False, runner_args=None):
    '''
cmake_minimum_required(VERSION 3.16)


###############################################################################
# Application related definitions
###############################################################################
${target_name_string(gen, skip_emul_code)}
set(MAIN                ${gen.project_name}.c)

${?rules_to_gen_at_model|f"""set(TRAINED_MODEL       ${{CMAKE_CURRENT_SOURCE_DIR}}/{os.path.split(gen.G.filename)[1]})
set(AT_MODEL_PATH       ${{CMAKE_CURRENT_BINARY_DIR}}/{model_path})
set(AT_TENSORS_DIR      ${{CMAKE_CURRENT_BINARY_DIR}}/{tensors_path})
set(MODEL_EXPRESSIONS   ${{CMAKE_CURRENT_BINARY_DIR}}/{expr_path})
""" ?}
${?not rules_to_gen_at_model|f"""set(AT_MODEL_PATH       ${{CMAKE_CURRENT_SOURCE_DIR}}/{model_path})
set(AT_TENSORS_DIR      ${{CMAKE_CURRENT_SOURCE_DIR}}/{tensors_path})
set(MODEL_EXPRESSIONS   ${{CMAKE_CURRENT_SOURCE_DIR}}/{expr_path})
""" ?}

###############################################################################
# CMake pre initialization
###############################################################################

include($$ENV{GAP_SDK_HOME}/utils/cmake/setup.cmake)

###############################################################################
# Autotiler Project Setup
###############################################################################

${{
  out.append(gen.cmake_autotiler_add_model(gen.project_name, "${AT_MODEL_PATH}", "${MODEL_EXPRESSIONS}", "${AT_TENSORS_DIR}"))
}}

${?rules_to_gen_at_model|\
  generate_at_script_call(
    gen.project_name,
    use_vfs1=gen.memory_configuration,
    use_vfs2=gen.memory_configuration and gen.memory_configuration.get_priviledged_flash())?}

###############################################################################
# Application dependencies
###############################################################################


list(TRANSFORM KERNEL_C PREPEND $${CONFIG_MODEL_BUILDDIR}/)
list(APPEND TARGET_SRCS $${MAIN}
                        $${CNN_LIB}
                        $${KERNEL_C}
                        $${MODEL_EXPRESSIONS}
)

list(APPEND TARGET_INCS -I.
                        -I$${TILER_INC}
                        -I$${TILER_EMU_INC}
                        -I$$ENV{GAP_SDK_HOME}/libs/gap_lib/include
                        -I$$ENV{GAP_SDK_HOME}/utils/power_meas_utils
                          $${CNN_LIB_INCLUDE}
                        -I$${CMAKE_CURRENT_BINARY_DIR}/$${CONFIG_MODEL_BUILDDIR}
                        -I$${CMAKE_CURRENT_SOURCE_DIR}
                        -I$${CMAKE_CURRENT_SOURCE_DIR}/${os.path.split(expr_path)[0]})

${"list(APPEND TARGET_CFLAGS   -O3)" if skip_emul_code else \
"""if (CONFIG_MODEL_EMUL)
list(REMOVE_ITEM TARGET_CFLAGS
  -mno-memcpy)
list(APPEND TARGET_CFLAGS
  -g
  -m32
  -O0
  -fcommon
  -D__EMUL__)
else()
list(APPEND TARGET_CFLAGS   -O3)
endif()"""}

set(FREQ_CL ${int(gen.opts['cl_freq']/1000/1000)})
set(FREQ_FC ${int(gen.opts['fc_freq']/1000/1000)})
set(FREQ_PE ${int(gen.opts['periph_freq']/1000/1000)})

message(STATUS "Clock speeds - Cluster $${FREQ_CL} FC $${FREQ_FC} Peripheral $${FREQ_PE}")
# math(EXPR FREQ_CL $${CONFIG_FREQUENCY_CLUSTER}/1000000 OUTPUT_FORMAT DECIMAL)
# math(EXPR FREQ_FC $${CONFIG_FREQUENCY_FC}/1000000 OUTPUT_FORMAT DECIMAL)
# math(EXPR FREQ_PE $${CONFIG_FREQUENCY_PERIPH}/1000000 OUTPUT_FORMAT DECIMAL)

list(APPEND TARGET_PREPROCESSOR -DPERF
                                -DAT_MODEL_PREFIX=$${MODEL_PREFIX}
                                -DSTACK_SIZE=$${CONFIG_CL_MASTER_CORE_STACK_SIZE}
                                -DSLAVE_STACK_SIZE=$${CONFIG_CL_SLAVE_CORE_STACK_SIZE}
                                -DFREQ_CL=$${FREQ_CL}
                                -DFREQ_FC=$${FREQ_FC}
                                -DFREQ_PE=$${FREQ_PE}
)
${?gpio_meas|"list(APPEND TARGET_PREPROCESSOR -DGPIO_MEAS)"?}
${?gen.opts['voltage']|f"list(APPEND TARGET_PREPROCESSOR -DVOLTAGE={gen.opts['voltage']})"?}
${?runner_args|f'LIST(APPEND GAPY_RUNNER_ARGS {make_cmake_list(runner_args)})'?}

project($${TARGET_NAME} C ASM)

add_executable($${TARGET_NAME} $${TARGET_SRCS})
target_link_libraries($${TARGET_NAME} PUBLIC m)
${?not skip_emul_code|emul_cmake_settings()?}
target_compile_options($${TARGET_NAME} PUBLIC   $${TARGET_CFLAGS}
                                                $${TARGET_INCS}
                                                $${TARGET_PREPROCESSOR})

###############################################################################
# CMake post initialization
###############################################################################
${setupos_string(skip_emul_code)}

'''
