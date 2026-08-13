# =============================================================================
# inplace_apply_ftrl_v2_package/tests/tiling/CMakeLists.txt
# =============================================================================
#
# ROLE: CMake build configuration for the InplaceApplyFtrlV2 tiling unit test.
#   This test directly exercises the host-side tiling function without
#   requiring a device or full operator execution. It validates:
#   - Tiling data computation (split axis, multicore distribution, strides)
#   - Edge cases (empty tensors, unsupported dtypes, negative axis)
#   - Different input counts (with/without bias)
#   - Different shapes (1D, 2D, 4D, scalar)
#   - blockDim correctness
#
#   The test builds two targets:
#   1. inplace_apply_ftrl_v2_op_host_ut_lib: a shared library containing the operator's
#      host-side sources (def, infershape, tiling, graph infer)
#   2. test_tiling: the test executable that loads the .so and calls the
#      tiling function through the CANN registry
#
#   Linking uses library archives (.a files) to make the compiled operator
#   symbols available, since the tiling functions are registered via macros
#   that need static initialization.
#
# OPERATOR NAME VARIANTS:
#   PascalCase   : InplaceApplyFtrlV2   — op type string, function names in sources
#   snake_case   : inplace_apply_ftrl_v2  — project name, library name, filename
#   UPPER_SNAKE  : INPLACE_APPLY_FTRL_V2  — (not used directly)
#
# NAME REPLACEMENT RULES (to create FooBar test):
#   test_tiling_inplace_apply_ftrl_v2 → test_tiling_foo_bar       (project name)
#   InplaceApplyFtrlV2 → FooBar                                 (kOpType string)
#   inplace_apply_ftrl_v2 → foo_bar                               (library name, filenames)
#   inplace_apply_ftrl_v2_op_host_ut_lib → foo_bar_op_host_ut_lib  (library name)
#   test_tiling → test_tiling                            (executable name, or rename)
#   arch35 → suitable arch directory for new operator
#
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(test_tiling_inplace_apply_ftrl_v2 VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Position-independent code is required for shared libraries
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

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

# Detect host architecture (x86_64, aarch64, etc.)
if(NOT DEFINED ASCEND_HOST_ARCH)
    execute_process(COMMAND uname -m
        OUTPUT_VARIABLE _UNAME_M OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(ASCEND_HOST_ARCH ${_UNAME_M})
endif()
set(ASCEND_HOST_LINUX "${ASCEND_HOST_ARCH}-linux")

# CANN include and library paths
set(CANN_INC ${CANN_HOME}/${ASCEND_HOST_LINUX}/include)
set(CANN_PKG_INC ${CANN_HOME}/${ASCEND_HOST_LINUX}/pkg_inc)
set(CANN_LIB ${CANN_HOME}/lib64)

message(STATUS "CANN_HOME: ${CANN_HOME}")
message(STATUS "CANN include: ${CANN_INC}")
message(STATUS "CANN lib: ${CANN_LIB}")

# PKG_DIR: root of the operator package (../../ from this file)
set(PKG_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../..)

# Compile options for the test
add_compile_options(
    -Wall                          # Enable all warnings
    -Wno-deprecated-declarations    # Suppress deprecation warnings from CANN headers
    -Wno-unused-variable            # Suppress unused variable warnings
    -fno-access-control             # Allow access to private members (for testing)
)

# Common CANN include directories used by all targets
set(CANN_COMMON_INCLUDE_DIRS
    ${CANN_INC}
    ${CANN_PKG_INC}
    ${CANN_PKG_INC}/base
)

# =============================================================================
# Target 1: op_host shared library
# =============================================================================
# This shared library contains all the InplaceApplyFtrlV2 operator host-side code:
# definition, shape inference, tiling, and graph inference.
# The test executable loads this .so and looks up the tiling function via
# the operator implementation registry.
#
# Sources:
#   op_host/inplace_apply_ftrl_v2_def.cpp           — operator definition (OpDef)
#   op_host/inplace_apply_ftrl_v2_infershape.cpp     — shape inference
#   op_host/arch35/inplace_apply_ftrl_v2_tiling_arch35.cpp — tiling computation
#   op_graph/inplace_apply_ftrl_v2_graph_infer.cpp   — graph inference (for registry completeness)
set(OP_HOST_SO inplace_apply_ftrl_v2_op_host_ut_lib)
add_library(${OP_HOST_SO} SHARED
    ${PKG_DIR}/op_host/inplace_apply_ftrl_v2_def.cpp
    ${PKG_DIR}/op_host/inplace_apply_ftrl_v2_infershape.cpp
    ${PKG_DIR}/op_host/arch35/inplace_apply_ftrl_v2_tiling_arch35.cpp
    ${PKG_DIR}/op_graph/inplace_apply_ftrl_v2_graph_infer.cpp
)
target_include_directories(${OP_HOST_SO} PRIVATE
    ${CANN_COMMON_INCLUDE_DIRS}
    ${PKG_DIR}/op_kernel       # For tiling struct headers
    ${PKG_DIR}/op_graph
)
# BUILD_SOC_VERSION and OP_TILING_LIB: match the main build for compatibility
target_compile_definitions(${OP_HOST_SO} PRIVATE
    BUILD_SOC_VERSION=Ascend950
    OP_TILING_LIB
    _GLIBCXX_USE_CXX11_ABI=0
)
target_link_directories(${OP_HOST_SO} PRIVATE ${CANN_LIB})
# Link static archive libraries explicitly:
#   librt2_registry.a: operator registration runtime
#   libtiling_api.a: tiling API framework
# These are linked as whole-archive to ensure all weak symbols are included.
# libopp_registry.so, libregister.so, libc_sec.so: shared runtime dependencies.
target_link_libraries(${OP_HOST_SO} PRIVATE
    -Wl,--no-as-needed
    -Wl,--whole-archive
        ${CANN_LIB}/librt2_registry.a
        ${CANN_LIB}/libtiling_api.a
    -Wl,--no-whole-archive
    ${CANN_LIB}/libopp_registry.so
    ${CANN_LIB}/libregister.so
    ${CANN_LIB}/libc_sec.so
)
# Set rpath so the .so can find CANN libraries at runtime
set_target_properties(${OP_HOST_SO} PROPERTIES
    INSTALL_RPATH "${CANN_LIB}"
    BUILD_WITH_INSTALL_RPATH TRUE
)

# =============================================================================
# Target 2: tiling unit test executable
# =============================================================================
# The test executable loads the op_host .so at runtime, looks up the tiling
# function via the operator registry, constructs test input shapes and
# platform info, calls the tiling function, and validates the output.
set(UT_EXE test_tiling)
add_executable(${UT_EXE} test_tiling.cpp)
target_include_directories(${UT_EXE} PRIVATE
    ${CANN_COMMON_INCLUDE_DIRS}
    ${PKG_DIR}/op_kernel       # For tiling struct headers used in test assertions
    ${PKG_DIR}/op_kernel/arch35
)
target_compile_definitions(${UT_EXE} PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
)
target_link_directories(${UT_EXE} PRIVATE ${CANN_LIB})
target_link_libraries(${UT_EXE} PRIVATE
    ${CANN_LIB}/libopp_registry.so    # Operator registry for looking up tiling functions
    ${CANN_LIB}/libmetadef.so         # Metadata definitions for CANN types
    ${CANN_LIB}/libplatform.so        # Platform info utilities
    ${CANN_LIB}/libc_sec.so           # Security library
    dl                                # POSIX dlopen/dlsym for dynamic library loading
)
# Set rpath: $ORIGIN (current dir, where .so is) + CANN lib dir
set_target_properties(${UT_EXE} PROPERTIES
    INSTALL_RPATH "$ORIGIN;${CANN_LIB}"
    BUILD_WITH_INSTALL_RPATH TRUE
)
