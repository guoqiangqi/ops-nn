cmake_minimum_required(VERSION 3.16)
project(MaskedScatter VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================================
# 1. CANN Environment
# ============================================================================
set(CANN_HOME "$ENV{ASCEND_CANN_HOME}" CACHE PATH "CANN installation path")
if(NOT CANN_HOME)
    set(CANN_HOME "/home/ma-user/Ascend/cann-8.5.0")
endif()

message(STATUS "CANN_HOME: ${CANN_HOME}")

if(NOT EXISTS "${CANN_HOME}")
    message(FATAL_ERROR "CANN not found at ${CANN_HOME}. Set ASCEND_CANN_HOME env var.")
endif()

# ============================================================================
# 2. Compute Unit (SoC)
# ============================================================================
set(ASCEND_COMPUTE_UNIT "Ascend910B" CACHE STRING "Target SoC: Ascend910B")
set(ASCEND_OP_NAME "MaskedScatter" CACHE STRING "Operator name")

# ============================================================================
# 3. Kernel sources for CCE compiler
# ============================================================================
set(KERNEL_SRCS
    masked_scatter.cpp
    CACHE INTERNAL "Kernel source files"
)

# Compute Unit short name for directories
set(CU_SHORT "ascend910b")

# ============================================================================
# 3. CCE Compiler (Ascend C kernel compiler)
# CANN 8.5.0: /tools/ccec_compiler/bin/ccec (or bisheng)
# ============================================================================
if(EXISTS "${CANN_HOME}/tools/ccec_compiler/bin/ccec")
    set(CCE_CC "${CANN_HOME}/tools/ccec_compiler/bin/ccec")
elseif(EXISTS "${CANN_HOME}/tools/ccec_compiler/bin/bisheng")
    set(CCE_CC "${CANN_HOME}/tools/ccec_compiler/bin/bisheng")
elseif(EXISTS "${CANN_HOME}/compiler/ccec_compiler/bin/ccec")
    set(CCE_CC "${CANN_HOME}/compiler/ccec_compiler/bin/ccec")
else()
    message(FATAL_ERROR "CCE compiler not found. Check CANN installation.")
endif()
message(STATUS "CCE compiler: ${CCE_CC}")

# ============================================================================
# 4. CCE Kernel Include Paths
# NOTE: ge/inc does NOT exist in CANN 8.5.0 — removed
#       ops/ops.h and ops/kernel_ops.h — removed (may not exist)
# ============================================================================
set(CCE_INCLUDE_PATHS
    "${CMAKE_SOURCE_DIR}/op_kernel"
    "${CANN_HOME}/aarch64-linux/ascendc/include"
    "${CANN_HOME}/aarch64-linux/ascendc/include/basic_api"
    "${CANN_HOME}/aarch64-linux/ascendc/include/highlevel_api"
    "${CANN_HOME}/aarch64-linux/ascendc/include/aicpu_api"
    "${CANN_HOME}/aarch64-linux/include"
    "${CANN_HOME}/aarch64-linux/include/graph"
)

# ============================================================================
# 5. Host Include Paths
# NOTE: ge/inc, ops/ops.h removed — use local stubs instead
# ============================================================================
set(HOST_INCLUDE_PATHS
    "${CMAKE_SOURCE_DIR}/op_host"
    "${CMAKE_SOURCE_DIR}/op_kernel"
    "${CMAKE_SOURCE_DIR}/op_host/include"
    "${CANN_HOME}/opp/built-in"
    "${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe"
    "${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/kernel"
    "${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/kernel/plugin"
    "${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/kernel/tiling"
    "${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/kernel/config"
    "${CANN_HOME}/pkg_inc/base"
    "${CANN_HOME}/pkg_inc/op_common"
    "${CANN_HOME}/aarch64-linux/include"
    "${CANN_HOME}/aarch64-linux/include/graph"
    "${CANN_HOME}/aarch64-linux/ascendc/include"
    "${CANN_HOME}/aarch64-linux/ascendc/include/basic_api"
    "${CANN_HOME}/aarch64-linux/ascendc/include/highlevel_api"
)

# ============================================================================
# 6. Build subdirectories
# ============================================================================
add_subdirectory(op_host)
add_subdirectory(op_kernel)
add_subdirectory(examples)
# add_subdirectory(tests)  # requires full CANN mock environment

message(STATUS "MaskedScatter CMake configure done.")
message(STATUS "  ASCEND_COMPUTE_UNIT = ${ASCEND_COMPUTE_UNIT}")
message(STATUS "  ASCEND_OP_NAME     = ${ASCEND_OP_NAME}")
message(STATUS "  CCE compiler        = ${CCE_CC}")
message(STATUS "  CU_SHORT            = ${CU_SHORT}")
