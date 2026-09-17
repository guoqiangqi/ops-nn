# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
set(PKG_NAME npu_vf_testkits)
project(${PKG_NAME} VERSION 1.0.0)

# CMake >= 3.31 默认向链接器传递 --dependency-file 参数
# （CMAKE_LINK_DEPENDS_USE_LINKER=ON）。毕昇链接器（cce-ld）不支持该参数，
# 链接 _C.so 时会报 "ignoring unkown argurment: --dependency-file=..." 而失败，
# 这里显式关闭。该变量用于初始化 LINK_DEPENDS_USE_LINKER 目标属性，
# 必须在所有 add_library()/add_executable() 之前设置；对 CMake < 3.31 无副作用。
set(CMAKE_LINK_DEPENDS_USE_LINKER FALSE)

# The operator this testkit exists for. It sits three levels up -- tests/st/npu-vf-testkits.
# Its kernel and its gert-free host headers are compiled from there, never copied: a copy would let
# the testkit go green on code that is no longer what ships.
get_filename_component(SLL_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../.. ABSOLUTE)
if(NOT EXISTS "${SLL_ROOT}/op_kernel/arch35/single_layer_lstm.cpp")
    message(FATAL_ERROR "SingleLayerLstm source not found at ${SLL_ROOT}; check the testkit layout")
endif()
message(STATUS "SingleLayerLstm root: ${SLL_ROOT}")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(cmake/ascend.cmake)
include(cmake/python.cmake)
include(cmake/torch.cmake)
include(cmake/torch_npu.cmake)
include(cmake/func.cmake)

set(NPU_VF_FORWARD_BACKEND "aclnn" CACHE STRING "Forward route: aclnn, l0op, raw_diagnostic")
set_property(CACHE NPU_VF_FORWARD_BACKEND PROPERTY STRINGS aclnn l0op raw_diagnostic)
if(NOT NPU_VF_FORWARD_BACKEND MATCHES "^(aclnn|l0op|raw_diagnostic)$")
    message(FATAL_ERROR "Unknown NPU_VF_FORWARD_BACKEND=${NPU_VF_FORWARD_BACKEND}")
endif()
set(NPU_VF_FORWARD_L0 OFF)
if(NPU_VF_FORWARD_BACKEND STREQUAL "l0op")
    set(NPU_VF_FORWARD_L0 ON)
endif()
if(NPU_VF_FORWARD_BACKEND STREQUAL "aclnn")
    add_compile_definitions(NPU_VF_FORWARD_ACLNN=1)
endif()
if(NPU_VF_FORWARD_L0)
    add_compile_definitions(NPU_VF_FORWARD_L0=1)
endif()

# NPU architecture
set(NPU_ARCH "ascend910b" CACHE STRING "NPU architecture")
set_property(CACHE NPU_ARCH PROPERTY STRINGS "ascend910b" "ascend910_93" "ascend950")

# Map NPU_ARCH to Bisheng --npu-arch flag (CANN 9.0.0 实测验证)
# ascend910b / ascend910_93 → dav-2201 (910B 和 910_93 共享 AICore 微架构 c220，
#   bisheng 的 --npu-arch 使用内部标识 dav-2201，而非架构族名 dav-c220)
# ascend950                  → dav-3510 (950PR AICore 微架构 c310，内部标识 dav-3510)
unset(BISHENG_NPU_ARCH)
if(NPU_ARCH STREQUAL "ascend910b" OR NPU_ARCH STREQUAL "ascend910_93")
    set(BISHENG_NPU_ARCH "dav-2201")
elseif(NPU_ARCH STREQUAL "ascend950")
    set(BISHENG_NPU_ARCH "dav-3510")
else()
    message(FATAL_ERROR "Unsupported NPU_ARCH: ${NPU_ARCH}. Supported values: ascend910b, ascend910_93, ascend950")
endif()
message(STATUS "NPU_ARCH: ${NPU_ARCH} -> Bisheng --npu-arch=${BISHENG_NPU_ARCH}")

set(EXTENSION_MODULE_NAME "npu_vf_testkits" CACHE STRING "Extension module name")

# 输出目录
set(DIST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dist)

# include directories
set(INCLUDE_DIRECTORIES
    ${Python3_INCLUDE_DIRS}
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_PATH}
    ${ASCEND_INCLUDE_DIRS}
    ${ASCEND_DIR}/include/aclnn
    ${SLL_ROOT}/op_api
    ${SLL_ROOT}/../../common/inc
    ${SLL_ROOT}/../../common/inc/op_api
    ${SLL_ROOT}/../dynamic_rnn/op_api
)

# link directories
set(LINK_DIRECTORIES
    ${TORCH_NPU_LIB_PATH}
    ${ASCEND_DIR}/lib64
)

# link libraries
set(LINK_LIBRARIES
    ${TORCH_LIBRARIES}
    torch_npu
    ascendcl
    platform
    register
    tiling_api
    runtime
)
if(NOT NPU_VF_FORWARD_BACKEND STREQUAL "raw_diagnostic")
    list(APPEND LINK_LIBRARIES nnopbase dl)
endif()

# compile options
set(COMPILE_OPTIONS
    ${TORCH_CXX_FLAGS}
    -O3
    -fdiagnostics-color=always
    -w
    -DEXTENSION_MODULE_NAME=${EXTENSION_MODULE_NAME}
)

# 初始化全局变量
set(ALL_KERNEL_SRCS "" CACHE INTERNAL "All kernel source files")
set(ALL_KERNEL_INCLUDE_DIRS "" CACHE INTERNAL "All kernel include directories")
set(ALL_PLUGIN_SRCS "" CACHE INTERNAL "All plugin source files")
set(ALL_PLUGIN_INCLUDE_DIRS "" CACHE INTERNAL "All plugin include directories")

# 添加算子目录(自注册)
add_subdirectory(csrc)

message(STATUS "Registered kernel sources: ${ALL_KERNEL_SRCS}")
message(STATUS "Registered kernel include dirs: ${ALL_KERNEL_INCLUDE_DIRS}")
message(STATUS "Registered plugin sources: ${ALL_PLUGIN_SRCS}")
message(STATUS "Registered plugin include dirs: ${ALL_PLUGIN_INCLUDE_DIRS}")

# ========== Kernel编译(bisheng) ==========
set(_SAVED_CMAKE_C_COMPILER ${CMAKE_C_COMPILER})
set(_SAVED_CMAKE_CXX_COMPILER ${CMAKE_CXX_COMPILER})
set(_SAVED_CMAKE_LINKER ${CMAKE_LINKER})
set(_SAVED_CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS})

set(CMAKE_C_COMPILER ${BISHENG})
set(CMAKE_CXX_COMPILER ${BISHENG})
set(CMAKE_LINKER ${BISHENG})
unset(CMAKE_CXX_FLAGS)

set(KERNEL_COMPILE_FLAGS "--npu-arch=${BISHENG_NPU_ARCH} -xasc")
set_source_files_properties(${ALL_KERNEL_SRCS} PROPERTIES LANGUAGE CXX COMPILE_FLAGS "${KERNEL_COMPILE_FLAGS}")

set(KERNEL_TARGET all_kernels_obj)
set(KERNEL_OBJECTS "")
if(ALL_KERNEL_SRCS)
add_library(${KERNEL_TARGET} OBJECT ${ALL_KERNEL_SRCS})
target_include_directories(${KERNEL_TARGET} PRIVATE ${ALL_KERNEL_INCLUDE_DIRS} ${INCLUDE_DIRECTORIES})
set(KERNEL_OBJECTS $<TARGET_OBJECTS:${KERNEL_TARGET}>)
endif()

set(CMAKE_C_COMPILER ${_SAVED_CMAKE_C_COMPILER})
set(CMAKE_CXX_COMPILER ${_SAVED_CMAKE_CXX_COMPILER})
set(CMAKE_LINKER ${_SAVED_CMAKE_LINKER})
set(CMAKE_CXX_FLAGS ${_SAVED_CMAKE_CXX_FLAGS})

# ========== Plugin编译(g++) ==========
set(PLUGIN_TARGET all_plugins_obj)
add_library(${PLUGIN_TARGET} OBJECT ${ALL_PLUGIN_SRCS})
target_compile_options(${PLUGIN_TARGET} PRIVATE ${COMPILE_OPTIONS})
target_include_directories(${PLUGIN_TARGET} PRIVATE ${ALL_PLUGIN_INCLUDE_DIRS} ${INCLUDE_DIRECTORIES})

# ========== 创建共享库 ==========
set(EXTENSION_CPP ${CMAKE_CURRENT_SOURCE_DIR}/csrc/extension.cpp)
add_library(_C SHARED
    ${EXTENSION_CPP}
    ${KERNEL_OBJECTS}
    $<TARGET_OBJECTS:${PLUGIN_TARGET}>
)
set_target_properties(_C PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    PREFIX ""
    SUFFIX ".abi3.so"
    OUTPUT_NAME "_C"
)
target_compile_definitions(_C PRIVATE Py_LIMITED_API=0x03080000)
target_compile_options(_C PRIVATE ${COMPILE_OPTIONS})
target_include_directories(_C PRIVATE ${INCLUDE_DIRECTORIES})
target_link_directories(_C PRIVATE ${LINK_DIRECTORIES})
target_link_libraries(_C PRIVATE ${LINK_LIBRARIES})

add_custom_command(TARGET _C POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
    $<TARGET_FILE:_C>
    ${CMAKE_CURRENT_SOURCE_DIR}/${EXTENSION_MODULE_NAME}/$<TARGET_FILE_NAME:_C>
    COMMENT "Copying compiled extension to ${EXTENSION_MODULE_NAME}/"
)
