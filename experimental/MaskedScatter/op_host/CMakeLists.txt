cmake_minimum_required(VERSION 3.16)
message(STATUS "=== MaskedScatter op_host CMakeLists ===")

# ============================================================================
# Compiler Flags
# ============================================================================
set(HOST_CXX_FLAGS
    -O3
    -std=c++14
    -fPIC
    -Wall
    -Wextra
    -D_GLIBCXX_USE_CXX11_ABI=0
)

# ============================================================================
# Include Paths
# ============================================================================
# Local stubs (for standalone build without full CANN headers)
set(LOCAL_INC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/register
    ${CMAKE_CURRENT_SOURCE_DIR}/include/tiling
    ${CMAKE_CURRENT_SOURCE_DIR}/include/util
    ${CMAKE_CURRENT_SOURCE_DIR}/include/log
    ${CMAKE_SOURCE_DIR}/op_kernel
)

# CANN built-in headers (if available)
# NOTE: ge/inc does NOT exist in CANN 8.5.0 — those types are in stubs
set(CANN_INC
    ${CANN_HOME}/opp/built-in
    ${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe
    ${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/inc
    ${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/kernel
    ${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/kernel/plugin
    ${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/kernel/tiling
    ${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/kernel/config
    ${CANN_HOME}/pkg_inc/base
    ${CANN_HOME}/pkg_inc/op_common
    ${CANN_HOME}/aarch64-linux/include
    ${CANN_HOME}/aarch64-linux/include/graph
    ${CANN_HOME}/aarch64-linux/ascendc/include
    ${CANN_HOME}/aarch64-linux/ascendc/include/basic_api
    ${CANN_HOME}/aarch64-linux/ascendc/include/highlevel_api
)

# Combine: local stubs first, then CANN (local stubs take priority)
set(HOST_INCLUDE_PATHS ${LOCAL_INC} ${CANN_INC})

# ============================================================================
# Source Files
# ============================================================================
set(HOST_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/masked_scatter_def.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/masked_scatter_infershape.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/masked_scatter_tiling.cpp
)

# ============================================================================
# Build static library
# ============================================================================
add_library(mask_scatter_host STATIC ${HOST_SRCS})

target_include_directories(mask_scatter_host
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CANN_INC}
)

target_compile_options(mask_scatter_host PRIVATE ${HOST_CXX_FLAGS})

set_target_properties(mask_scatter_host PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME "mask_scatter_host"
)

# ============================================================================
# Install
# ============================================================================
install(TARGETS mask_scatter_host
    ARCHIVE DESTINATION lib/host
    LIBRARY DESTINATION lib/host
)

# Install config files (json/ini) — avoid install(DIRECTORY FILES_MATCHING) CMake quirks
install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/${CU_SHORT}/masked_scatter_binary.json
    ${CMAKE_CURRENT_SOURCE_DIR}/${CU_SHORT}/masked_scatter_simplified_key.ini
    DESTINATION lib/host/${CU_SHORT}
)

message(STATUS "  op_host: ${HOST_SRCS}")
message(STATUS "  HOST_INCLUDE: ${LOCAL_INC}")
