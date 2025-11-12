cmake_minimum_required(VERSION 3.19)

###############################################################################
# Panel Control
###############################################################################
set(TARGET_NAME "main")

###############################################################################
# CMake pre initialization
###############################################################################

set(CONFIG_GAP_SDK_HOME $ENV{GAP_SDK_HOME})
include($ENV{GAP_SDK_HOME}/utils/cmake/setup.cmake)

###############################################################################
# Options
###############################################################################
set(BUFF_SIZE                                         10000)
set(FUNCTION_TYPE                                     "log")
set(DTYPE                                                 2)

if (FUNCTION_TYPE STREQUAL "log")
    if (DTYPE EQUAL 0)
    set(BASIC_KERNEL    "Log_f32")
    elseif(DTYPE EQUAL 1)
    set(BASIC_KERNEL    "Log_f16")
    elseif(DTYPE EQUAL 2)
    set(BASIC_KERNEL    "Log_f16a")
    endif()
endif()
message(">>>>>>>>>>>>>>> Log function: ${BASIC_KERNEL}")

###############################################################################
# Ground truth generation
###############################################################################
set(INPUT_FILE     "${CMAKE_CURRENT_BINARY_DIR}/InFile.dat")
set(GROUND_TRUTH    "${CMAKE_CURRENT_BINARY_DIR}/OutGt.dat")
set(OUTPUT_FILE   "${CMAKE_CURRENT_BINARY_DIR}/OutFile.dat")

set(PYTHON_SCRIPT ${CMAKE_SOURCE_DIR}/gen_groundtruth.py)
add_custom_target(
    init_data
    COMMENT "Create Gt: ${INPUT_FILE} ${GROUND_TRUTH}"
    WORKING_DIRECTORY   ${CMAKE_SOURCE_DIR}
    DEPENDS             ${PYTHON_SCRIPT}
    COMMAND             python ${PYTHON_SCRIPT}
                                --buff_size ${BUFF_SIZE}
                                --input_file ${INPUT_FILE}
                                --output_file ${GROUND_TRUTH}
                                --function ${FUNCTION_TYPE}
                                --dtype ${DTYPE}
)

###############################################################################
# App sources
###############################################################################
list(APPEND TARGET_SRCS
        main.c
        ${CMAKE_SOURCE_DIR}/../PiecewiseMathf32.c
        ${CMAKE_SOURCE_DIR}/../PiecewiseMathf16.c
        ${CMAKE_SOURCE_DIR}/../PiecewiseMathf16a.c
)

list(APPEND TARGET_INCS
        -I$ENV{GAP_H_INC}
        -I${CMAKE_SOURCE_DIR}/../
        -I${CMAKE_SOURCE_DIR}/../../
        -I${CMAKE_SOURCE_DIR}/../../../Emulation
)

list(APPEND TARGET_CFLAGS
        -DINPUT_FILE=${INPUT_FILE}
        -DGROUND_TRUTH=${GROUND_TRUTH}
        -DOUTPUT_FILE=${OUTPUT_FILE}
        -DBUFF_SIZE=${BUFF_SIZE}
        -DBASIC_KERNEL=${BASIC_KERNEL}
        -DDTYPE=${DTYPE}
        -O3
)

project(${TARGET_NAME} C ASM)
add_executable(${TARGET_NAME} ${TARGET_SRCS})

add_dependencies(${TARGET_NAME} init_data)

target_compile_options(${TARGET_NAME} PUBLIC   ${TARGET_CFLAGS}
                                                ${TARGET_INCS}
                                                ${TARGET_PREPROCESSOR})
###############################################################################
# CMake post initialization
###############################################################################
setupos(${TARGET_NAME})
