# ----------------------------------------------------------------------------------------------------------
# Standalone registry-invoke 算子工程 —— 顶层 CMakeLists（由 op-scaffold.sh 占位符替换生成）。
# 仅靠 $ASCEND_HOME_PATH（find_package(ASC)）构建，无 ops-nn 树依赖（无 add_modules_sources）。
# 模型来源：ascendc-registry-invoke-template/references/add_example + 已上板验证的 ada spike。
#
# 占位符：gemma_rms_norm_v2(算子名/目录名) GemmaRmsNormV2(OpDef OP_TYPE) custom_gemma_rms_norm_v2(custom_<op>) ascend950(ascend950)
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16.0)
project(gemma_rms_norm_v2_op_prj)
find_package(ASC REQUIRED)

# 主机架构检测（aarch64 / x86_64），定位 $ASCEND_HOME_PATH/<arch>-linux/...
# 优先级：-DASCEND_HOST_ARCH > `uname -m`
if(NOT DEFINED ASCEND_HOST_ARCH)
    execute_process(COMMAND uname -m
        OUTPUT_VARIABLE _UNAME_M
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(ASCEND_HOST_ARCH ${_UNAME_M})
endif()
set(ASCEND_HOST_LINUX "${ASCEND_HOST_ARCH}-linux")
message(STATUS "ASCEND_HOST_ARCH: ${ASCEND_HOST_ARCH} (ASCEND_HOST_LINUX=${ASCEND_HOST_LINUX})")

# 架构代际：arch35=ascend950，arch22=ascend910b/_93（scaffold 默认 ascend950）。
set(ARCH35_COMPUTE_UNITS ascend950)
set(ARCH22_COMPUTE_UNITS ascend910b ascend910_93)

if(NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    set(ASCEND_COMPUTE_UNIT ascend950)
endif()
message(STATUS "ASCEND_COMPUTE_UNIT: ${ASCEND_COMPUTE_UNIT}")

set(package_name custom_gemma_rms_norm_v2)

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
    add_subdirectory(op_host)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")
    add_subdirectory(op_kernel)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_graph")
    add_subdirectory(op_graph)
endif()

# cmake 默认 'all' 不构建 kernel binary。用：bash build.sh --soc=ascend950
message(WARNING "cmake 'make' does NOT build kernel binary by default. Use: bash build.sh --soc=ascend950")
