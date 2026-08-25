# =============================================================================
# tests/ut/CMakeLists.txt — 公共 + Branch-0 + Branch-1 TilingUT 构建配置
#
# 合并后的单文件 tiling（inplace_apply_ftrl_v2_tiling_arch35.cpp）由各 test_*.cpp
# 通过 #include 直接纳入本 TU（定义 INPLACE_APPLY_FTRL_V2_UT_MODE 跳过 host runtime），
# 保证 UT 测的就是真实公式源且不依赖 CANN runtime / .so loading。
# UT 纯函数调用 + 独立 oracle 逐字段比较。
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(test_inplace_apply_ftrl_v2_tiling VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN SDK 路径
if(NOT DEFINED CANN_HOME)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(CANN_HOME $ENV{ASCEND_HOME_PATH})
    elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(CANN_HOME $ENV{ASCEND_TOOLKIT_HOME})
    else()
        message(FATAL_ERROR "CANN_HOME not set. source <CANN>/set_env.sh")
    endif()
endif()

if(NOT DEFINED ASCEND_HOST_ARCH)
    execute_process(COMMAND uname -m
        OUTPUT_VARIABLE _UNAME_M OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(ASCEND_HOST_ARCH ${_UNAME_M})
endif()
set(ASCEND_HOST_LINUX "${ASCEND_HOST_ARCH}-linux")

set(CANN_INC ${CANN_HOME}/${ASCEND_HOST_LINUX}/include)

# PKG_ROOT: operator package root (../../ from this file)
set(PKG_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)

# UT executable name
set(UT_NAME inplace_apply_ftrl_v2_public_tiling_ut)

# Sources: UT（合并后的 tiling 由 test_*.cpp 内 #include 纳入，无需单独列源）
add_executable(${UT_NAME}
    test_inplace_apply_ftrl_v2_public_tiling.cpp
)

target_include_directories(${UT_NAME} PRIVATE
    ${CANN_INC}                                    # graph/types.h
    ${PKG_ROOT}/op_host/arch35                     # inplace_apply_ftrl_v2_tiling_arch35.cpp
    ${PKG_ROOT}/op_kernel/arch35                   # inplace_apply_ftrl_v2_tiling_data.h
    ${PKG_ROOT}/op_kernel
    ${PKG_ROOT}
)

target_compile_options(${UT_NAME} PRIVATE
    -Wall
    -Wno-unused-variable
    -Wno-unused-parameter
    -Wno-deprecated-declarations
    -fno-access-control
)

target_compile_definitions(${UT_NAME} PRIVATE
    BUILD_SOC_VERSION=Ascend950
)

# gtest: use system-installed (new C++ ABI). UT does NOT link CANN runtime,
# only needs graph/types.h enum values, so old ABI is not required.
target_link_directories(${UT_NAME} PRIVATE
    /usr/lib64
    /usr/local/lib64
)
target_link_libraries(${UT_NAME} PRIVATE
    gtest
    gtest_main
    pthread
)

# Wire UT into the `binary` target so build.sh compiles it
if(TARGET binary)
    add_dependencies(binary ${UT_NAME})
endif()

# Output to tests/ut/ for easy discovery
set_target_properties(${UT_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
