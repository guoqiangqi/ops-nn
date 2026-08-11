# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# =============================================================================
# ascend_requant_package/CMakeLists.txt
# =============================================================================
#
# ROLE: Top-level CMake build script for the AscendRequant vendor operator package.
#   This file orchestrates the complete build pipeline for a CANN custom operator:
#   1. Compile host-side sources (tiling, graph, proto) into libascend_all_ops.so
#   2. Run op_build (CANN's operator build tool) to auto-generate stubs
#   3. Overwrite auto-generated stubs with hand-written implementations
#   4. Build object libraries (tiling, opapi, proto) separately
#   5. Package everything into an NPU vendor operator package via npu_op_package
#   6. Build Ascend C kernel sources via npu_op_kernel_library
#
# OPERATOR NAME VARIANTS:
#   PascalCase   : AscendRequant      (used in OP_TYPE, class names, package_name)
#   snake_case   : ascend_requant     (used in filenames, function names, namespaces)
#   UPPER_SNAKE  : ASCEND_REQUANT     (used in header guards, TPL macros)
#   camelCase    : ascendRequant      (unused in this package, shown for completeness)
#
# NAME REPLACEMENT RULES (to create FooBar operator):
#   AscendRequant → FooBar
#   ascend_requant → foo_bar
#   ASCEND_REQUANT → FOO_BAR
#   Scale → Foo (where Scale appears alone, e.g. package_name suffix)
#
# =============================================================================

cmake_minimum_required(VERSION 3.16.0)
project(custom_op_prj)

# find_package(ASC REQUIRED) loads the CANN ASC CMake module,
# which provides macros: npu_op_package, npu_op_library, npu_op_kernel_sources, etc.
# These macros handle vendor operator packaging and integration with CANN.
find_package(ASC REQUIRED)

# Target hardware compute unit. 'ascend950' targets the Ascend 950 series NPU.
# For a new operator targeting a different chip, change this to the appropriate
# compute unit name (e.g., ascend910b, ascend310p).
set(ASCEND_COMPUTE_UNIT ascend950)

# Package name in PascalCase. This must match the OP_TYPE registered in code.
# To create FooBar, change to: set(package_name FooBar)
set(package_name AscendRequant)

# CANN SDK 路径：-DCANN_HOME > $ASCEND_HOME_PATH > $ASCEND_TOOLKIT_HOME > 报错
if(NOT DEFINED CANN_HOME)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(CANN_HOME $ENV{ASCEND_HOME_PATH})
    elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(CANN_HOME $ENV{ASCEND_TOOLKIT_HOME})
    else()
        message(FATAL_ERROR
            "CANN_HOME not set. Pass -DCANN_HOME=<cann>, or source <CANN>/set_env.sh"
        )
    endif()
endif()
set(CANN_INC ${CANN_HOME}/include)
set(CANN_ARCH_INC ${CANN_HOME}/x86_64-linux/include)
set(CANN_LIB ${CANN_HOME}/lib64)

# Auto-generated files directory. op_build writes generated stubs here.
set(AUTO_GEN_DIR ${CMAKE_BINARY_DIR}/autogen)

# =============================================================================
# SOURCE FILE COLLECTION
# =============================================================================

# host_tiling_srcs: Host-side tiling and shape inference sources.
# These are compiled into libascend_all_ops.so for op_build consumption.
# To create FooBar, rename the source files accordingly:
#   foo_bar_def.cpp, foo_bar_infershape.cpp, foo_bar_tiling_arch35.cpp
file(GLOB host_tiling_srcs
    op_host/ascend_requant_def.cpp
    op_host/ascend_requant_infershape.cpp
    op_host/arch35/ascend_requant_tiling_arch35.cpp
)

# host_graph_srcs: Graph IR inference and operator proto sources.
# Used by the graph engine (GE) to infer shapes/types at graph construction time.
# To create FooBar, rename: foo_bar_graph_infer.cpp, foo_bar_proto.cc
file(GLOB host_graph_srcs
    op_graph/ascend_requant_graph_infer.cpp
    op_graph/ascend_requant_proto.cc
)

# opapi_srcs: ACLNN (Ascend C Library Neural Network) API sources.
# Uses the op_build-generated stub at ${AUTO_GEN_DIR}/aclnn_ascend_requant.cpp
#   which implements aclnnAscendRequantGetWorkspaceSize / aclnnAscendRequant via the
#   Nnopbase* framework (no hand-written L0 l0op::AscendRequant needed).
set(opapi_srcs
    ${AUTO_GEN_DIR}/aclnn_ascend_requant.cpp
)

# =============================================================================
# STEP 1: op_build — Auto-generates aic-*-ops-info.ini and stub files
# =============================================================================
# op_build is CANN's operator build tool. It takes libascend_all_ops.so
# (compiled from host sources) and generates:
#   - Operator info .ini files used by CANN runtime for kernel dispatch
#   - Stub .h/.cpp files for op_proto, aclnn_scale, etc.
# The stubs will be overwritten in Step 2 with hand-written implementations.

file(MAKE_DIRECTORY ${AUTO_GEN_DIR})

# Compiler flags for host-side shared library.
# -fPIC: Position-independent code, required for shared libraries.
# -shared: Build a shared library instead of executable.
# -std=c++17: Use C++17 standard.
# -D_GLIBCXX_USE_CXX11_ABI=0: Use old C++11 ABI for CANN compatibility.
# -DBUILD_SOC_VERSION=Ascend950: Define the target SOC for conditional compilation.
# -I flags: Include paths for CANN headers and project sources.
set(HOST_OPS_CXX_FLAGS
    -g -fPIC -shared -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -O0
    -I ${CMAKE_CURRENT_SOURCE_DIR}
    -I ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    -I ${CANN_INC}
    -I ${CANN_ARCH_INC}
    -I ${CANN_ARCH_INC}/pkg_inc
    -I ${CANN_HOME}/x86_64-linux/pkg_inc/base
    -D BUILD_SOC_VERSION=Ascend950
)

# Linker flags for host-side shared library.
# -lexe_graph: Link graph execution library.
# -lregister: Link operator registration library.
# -ltiling_api: Link tiling API library.
# -lc_sec: Link security library.
# -Wl,-rpath,${CANN_LIB}: Set runtime library search path.
set(HOST_OPS_LINK_FLAGS
    -L ${CANN_LIB}
    -lexe_graph -lregister -ltiling_api -lc_sec
    -Wl,-rpath,${CANN_LIB}
)

# execute_process: Runs an external command during CMake configuration.
# This compiles host_tiling_srcs + host_graph_srcs into libascend_all_ops.so.
# COMMAND: The compiler invocation.
# RESULT_VARIABLE: Stores the exit code.
# OUTPUT_VARIABLE: Captures stdout.
# ERROR_VARIABLE: Captures stderr for error reporting.
message(STATUS "Opbuild: compiling libascend_all_ops.so ...")
execute_process(
    COMMAND ${CMAKE_CXX_COMPILER} ${HOST_OPS_CXX_FLAGS}
            ${host_tiling_srcs} ${host_graph_srcs}
            ${HOST_OPS_LINK_FLAGS}
            -o ${AUTO_GEN_DIR}/libascend_all_ops.so
    RESULT_VARIABLE _build_ret
    OUTPUT_VARIABLE _build_out
    ERROR_VARIABLE  _build_err
)
if(NOT _build_ret EQUAL 0)
    message(FATAL_ERROR "Failed to compile libascend_all_ops.so: ${_build_err}")
endif()

# Run op_build tool:
#   OPS_PRODUCT_NAME: Set to the target compute unit.
#   LD_LIBRARY_PATH: Ensure CANN libraries are findable at runtime.
#   op_build takes: (1) the compiled .so, (2) output directory, (3) compute unit.
# This generates stub files and operator info in AUTO_GEN_DIR.
message(STATUS "Opbuild: running op_build ...")
execute_process(
    COMMAND
        ${CMAKE_COMMAND} -E env
            "OPS_PRODUCT_NAME=${ASCEND_COMPUTE_UNIT}"
            "LD_LIBRARY_PATH=${CANN_LIB}:$ENV{LD_LIBRARY_PATH}"
        ${CANN_HOME}/tools/opbuild/op_build
            ${AUTO_GEN_DIR}/libascend_all_ops.so
            ${AUTO_GEN_DIR}
            "--compute_unit=${ASCEND_COMPUTE_UNIT}"
    RESULT_VARIABLE _opb_ret
    OUTPUT_VARIABLE _opb_out
    ERROR_VARIABLE  _opb_err
)
if(NOT _opb_ret EQUAL 0)
    message(FATAL_ERROR "op_build failed: ${_opb_err}")
endif()
message(STATUS "Opbuild done.")

# =============================================================================
# STEP 2: Overwrite auto-generated op_proto stubs with hand-written implementations
# =============================================================================
# configure_file with COPYONLY copies source files as-is to destination.
# Only op_proto.h/.cc (graph IR registration) need to be overwritten — the ACLNN
# API stubs (aclnn_ascend_requant.{h,cpp}) generated by op_build are kept as-is
# and compiled directly from ${AUTO_GEN_DIR}.
# Destination names (op_proto.h, op_proto.cc) are CANN convention and
# should NOT be changed.

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_graph/ascend_requant_proto.h
    ${AUTO_GEN_DIR}/op_proto.h
    COPYONLY
)
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_graph/ascend_requant_proto.cc
    ${AUTO_GEN_DIR}/op_proto.cc
    COPYONLY
)

# =============================================================================
# STEP 3: Set global properties for npu_op_library macros
# =============================================================================
# These global properties tell the ASC CMake macros where to find
# auto-generated files and how to organize the vendor package.

# ASCENDC_AUTO_GEN_PATH: Path where op_build placed generated files.
# npu_op_library macros use this to locate auto-generated stubs.
set_property(GLOBAL PROPERTY ASCENDC_AUTO_GEN_PATH ${AUTO_GEN_DIR})

# _ASC_PKG_{package_name}_CODE_GEN_DIRS: Package-specific code gen directories.
# This is the CANN convention for telling the build system where each
# vendor package's generated code lives.
set_property(GLOBAL PROPERTY _ASC_PKG_${package_name}_CODE_GEN_DIRS ${AUTO_GEN_DIR})

# =============================================================================
# STEP 4: Object libraries for separate compilation
# =============================================================================
# Object libraries compile source files to .o without linking.
# This allows the final npu_op_library targets to reuse the object files
# without recompiling.

# cust_optiling_obj: Tiling object library.
# Contains host tiling sources + graph inference (used at graph compile time).
# To create FooBar: rename to foo_bar_optiling_obj (or any name you prefer).
add_library(cust_optiling_obj OBJECT ${host_tiling_srcs} op_graph/ascend_requant_graph_infer.cpp)
target_include_directories(cust_optiling_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CANN_INC}
    ${CANN_ARCH_INC}
    ${CANN_ARCH_INC}/pkg_inc
    ${CANN_HOME}/x86_64-linux/pkg_inc/base
)
target_compile_options(cust_optiling_obj PRIVATE -fPIC)
# OP_TILING_LIB: Macro definition that enables tiling-specific code paths.
target_compile_definitions(cust_optiling_obj PRIVATE
    BUILD_SOC_VERSION=Ascend950
    OP_TILING_LIB
    _GLIBCXX_USE_CXX11_ABI=0
)

# cust_opapi_obj: Operator API object library.
# Compiles the op_build-generated ${AUTO_GEN_DIR}/aclnn_ascend_requant.cpp
# (Nnopbase* framework stub). Links against opapi (CANN's operator API framework library)
# at final link time, which provides the Nnopbase* symbols.
# ${AUTO_GEN_DIR} is added to include path so the autogen aclnn_ascend_requant.h stub is found.
add_library(cust_opapi_obj OBJECT ${opapi_srcs})
target_include_directories(cust_opapi_obj PRIVATE
    ${AUTO_GEN_DIR}
    ${CANN_HOME}/include/aclnn
    ${CANN_INC}
    ${CANN_ARCH_INC}
    ${CANN_ARCH_INC}/aclnn
    ${CANN_ARCH_INC}/aclnnop
    ${CANN_HOME}/x86_64-linux/pkg_inc/aicpu
)
target_compile_options(cust_opapi_obj PRIVATE -fPIC)
target_compile_definitions(cust_opapi_obj PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
)

# cust_proto_obj: Graph proto object library.
# Contains ALL host sources: tiling, infershape, graph inference, proto.
# Used by the graph engine for IR-level operator definition.
set(proto_srcs ${host_tiling_srcs} ${host_graph_srcs})
add_library(cust_proto_obj OBJECT ${proto_srcs})
target_include_directories(cust_proto_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CANN_INC}
    ${CANN_ARCH_INC}
    ${CANN_ARCH_INC}/pkg_inc
    ${CANN_HOME}/x86_64-linux/pkg_inc/base
)
target_compile_options(cust_proto_obj PRIVATE -fPIC)
target_compile_definitions(cust_proto_obj PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
)

# =============================================================================
# STEP 5: Vendor packaging via npu_op_package and npu_op_library
# =============================================================================
# npu_op_package: Creates a vendor operator package with the given name.
#   TYPE RUN: Runtime package (as opposed to development package).
#   CONFIG INSTALL_PATH: Where the package will be installed.
#   To create FooBar: change package_name → FooBar.
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

# npu_op_library: Declares a library for the operator package.
#   TILING type: Used for tiling computation (graph compilation phase).
#   target_sources with $<TARGET_OBJECTS:...>: Reuses pre-compiled object files.
npu_op_library(cust_optiling TILING)
target_sources(cust_optiling PUBLIC $<TARGET_OBJECTS:cust_optiling_obj>)

# npu_op_library ACLNN type: Used for the public ACLNN C API.
# Links against opapi (the CANN operator API framework).
npu_op_library(cust_opapi ACLNN)
target_sources(cust_opapi PUBLIC $<TARGET_OBJECTS:cust_opapi_obj>)
target_include_directories(cust_opapi PRIVATE
    ${CANN_HOME}/include/aclnn
)
target_link_directories(cust_opapi PUBLIC ${CANN_LIB})
target_link_libraries(cust_opapi PUBLIC opapi)

# npu_op_library GRAPH type: Used for graph-engine proto registration.
npu_op_library(cust_op_proto GRAPH)
target_sources(cust_op_proto PUBLIC $<TARGET_OBJECTS:cust_proto_obj>)

# npu_op_package_add: Associates libraries with the operator package.
# The three libraries cover: tiling (compile-time), opapi (runtime API), proto (graph IR).
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)

# =============================================================================
# STEP 6: Kernel compilation
# =============================================================================
# npu_op_kernel_sources: Declares Ascend C kernel source files.
#   OP_TYPE: Must match the PascalCase operator type name registered in code.
#   KERNEL_DIR: Directory containing kernel source files.
#   KERNEL_FILE: The main kernel entry point file (contains __global__ kernel).
#   To create FooBar: change OP_TYPE to FooBar, update KERNEL_FILE name.
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AscendRequant
    KERNEL_DIR op_kernel
    KERNEL_FILE ascend_requant_apt.cpp
)

# Preserve codegen artifacts (.sh / _param.json / .py) for trace_codegen.py.
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# npu_op_kernel_library: Compiles Ascend C kernels into device code.
#   SRC_BASE: Base directory for resolving relative source paths.
#   TILING_LIBRARY: Associates the tiling library with this kernel.
#   The kernel binary will be compiled using the Ascend C compiler.
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# Add the compiled kernel library to the operator package.
# This makes the kernel binary available to the CANN runtime for kernel dispatch.
npu_op_package_add(${package_name}
    LIBRARY
        ascendc_kernels
)

# =============================================================================
# STEP 7: Unified Tiling UT (merged public + branch-0 + branch-1)
# =============================================================================
# Compiles the unified tiling test (test_ascend_requant_tiling.cpp) which
# #includes "ascend_requant_tiling_arch35.cpp" directly (same-source
# compilation). The -DASCEND_REQUANT_TILING_UT macro excludes the CANN
# IMPL_OP_OPTILING registration + orchestrator code (which would otherwise
# pull in CANN link dependencies not needed for the UT).
#
# Validates with an independent oracle:
#   - public_api (DESIGN §9): PadAndSqueeze / CheckBroadcastShape /
#     FindSplitAxis / MultiCoreSplit / MapRankToTemplate / Validate*
#   - branch_api::ComputeBranchTiling<4> (DESIGN-BRANCH-0.md §2, RANK=4)
#   - branch_api::ComputeBranchTiling<8> (DESIGN-BRANCH-1.md §2, RANK=8,
#     NDDMA ND=5 outer flat loop path)
# =============================================================================
set(UT_NAME ascend_requant_tiling_ut)
add_executable(${UT_NAME}
    tests/ut/op_host/test_ascend_requant_tiling.cpp
)
target_include_directories(${UT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch35
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/arch35
    ${CANN_INC}
    ${CANN_ARCH_INC}
)
target_compile_options(${UT_NAME} PRIVATE -std=c++17)
target_compile_definitions(${UT_NAME} PRIVATE ASCEND_REQUANT_TILING_UT)
target_link_libraries(${UT_NAME} PRIVATE gtest gtest_main pthread)

# Tie UT to the `binary` target so `make binary package` builds it.
if(TARGET binary)
    add_dependencies(binary ${UT_NAME})
endif()
