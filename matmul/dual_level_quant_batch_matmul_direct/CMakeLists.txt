cmake_minimum_required(VERSION 3.16)

# ============================================================================
# Ascend C SDK paths (detect before project() to set compiler)
# ============================================================================
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME $ENV{ASCEND_HOME_PATH})
elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME $ENV{ASCEND_TOOLKIT_HOME})
elseif(DEFINED ENV{ASCEND_HOME})
    set(ASCEND_HOME $ENV{ASCEND_HOME})
elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
    set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
else()
    message(FATAL_ERROR "ASCEND_HOME not found. Source set_env.sh first.")
endif()

# Find BiSheng compiler (required for -xasc and Ascend C headers)
find_program(BISHENG_COMPILER
    NAMES bisheng clang++
    PATHS
        ${ASCEND_HOME}/tools/ccec_compiler/bin
        ${ASCEND_HOME}/x86_64-linux/llvm/bin
    NO_DEFAULT_PATH
)
if(BISHENG_COMPILER)
    set(CMAKE_CXX_COMPILER ${BISHENG_COMPILER})
    message(STATUS "Using BiSheng compiler: ${BISHENG_COMPILER}")
else()
    message(FATAL_ERROR "BiSheng compiler not found. Source CANN set_env.sh first.")
endif()

project(dual_level_quant_batch_matmul_direct LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Target architecture
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend350" CACHE STRING "SoC version")
endif()

if(SOC_VERSION STREQUAL "ascend350" OR SOC_VERSION STREQUAL "ascend950")
    set(NPU_ARCH "dav-3510")
elseif(SOC_VERSION STREQUAL "ascend910b")
    set(NPU_ARCH "dav-2201")
else()
    set(NPU_ARCH "dav-3510")
endif()

message(STATUS "ASCEND_HOME: ${ASCEND_HOME}")
message(STATUS "SOC_VERSION: ${SOC_VERSION}")
message(STATUS "NPU_ARCH: ${NPU_ARCH}")

# ============================================================================
# Include paths
# ============================================================================
set(ASCEND_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_HOME}/x86_64-linux/include
    ${ASCEND_HOME}/x86_64-linux/include/ascendc
    ${ASCEND_HOME}/x86_64-linux/asc/include
    ${ASCEND_HOME}/x86_64-linux/asc/include/interface
    ${ASCEND_HOME}/x86_64-linux/asc/include/basic_api
    ${ASCEND_HOME}/x86_64-linux/asc/include/adv_api
    ${ASCEND_HOME}/x86_64-linux/asc/include/tiling
    ${ASCEND_HOME}/x86_64-linux/asc/include/utils
    ${ASCEND_HOME}/x86_64-linux/asc/impl/basic_api
    ${ASCEND_HOME}/x86_64-linux/ascendc/include/basic_api/impl
    ${ASCEND_HOME}/x86_64-linux/pkg_inc/op_common
    ${ASCEND_HOME}/x86_64-linux/pkg_inc/op_common/op_host
    ${ASCEND_HOME}/x86_64-linux/pkg_inc/op_common/op_kernel
)

# ============================================================================
# Library paths
# ============================================================================
set(ASCEND_LIB_DIRS
    ${ASCEND_HOME}/x86_64-linux/lib64
    ${ASCEND_HOME}/x86_64-linux/asc/lib
    ${ASCEND_HOME}/x86_64-linux/lib64/device/lib64
)

# ============================================================================
# Compile flags: all sources use -xasc for Ascend C dual-pass compilation
# ============================================================================

# All .cpp files need -xasc for the host/device dual pass
add_compile_options(-xasc --npu-arch=${NPU_ARCH})

# ============================================================================
# Main executable
# ============================================================================
add_executable(dlqbmm_direct
    main.cpp
    dual_level_quant_batch_matmul_host_tiling.cpp
    dual_level_quant_batch_matmul_launcher.cpp
)

target_include_directories(dlqbmm_direct PRIVATE
    ${ASCEND_INCLUDE_DIRS}
)

target_link_directories(dlqbmm_direct PRIVATE
    ${ASCEND_LIB_DIRS}
)

target_link_libraries(dlqbmm_direct PRIVATE
    ascendcl
    platform
    register
    tiling_api
    runtime
    m
)

# ============================================================================
# Install
# ============================================================================
install(TARGETS dlqbmm_direct RUNTIME DESTINATION bin)
