cmake_minimum_required(VERSION 3.16)
project(softmax LANGUAGES CXX)

# 设置系统前缀
set(SYSTEM_PREFIX ${CMAKE_SYSTEM_PROCESSOR}-linux)

# ================================== ACLNN Operator Build ==================================
find_package(ASC REQUIRED)

if(NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    message(FATAL_ERROR "ASCEND_COMPUTE_UNIT is not set. Pass -DASCEND_COMPUTE_UNIT=<soc_version> to cmake.")
endif()

set(package_name custom_ops)

# 输出目录
set(DIST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dist)

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${DIST_DIR}
        PACKAGE_NAME custom_ops
)

# 初始化全局变量
set(ALL_HOST_OPS_SRCS "" CACHE INTERNAL "All host source files")
set(ALL_API_OPS_SRCS "" CACHE INTERNAL "All API source files")
set(ALL_KERNEL_OPS_INFO "" CACHE INTERNAL "All kernel info")
set(ALL_TILING_INCLUDE_DIRS "" CACHE INTERNAL "All tiling include directories")
set(ALL_API_INCLUDE_DIRS "" CACHE INTERNAL "All API include directories")

# 添加 Host 端源文件
list(APPEND ALL_HOST_OPS_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/softmax_def.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/softmax_infershape.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/softmax_tiling.cpp
)

# 添加 API 端源文件
list(APPEND ALL_API_OPS_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_api/softmax.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_api/softmax_aclnn.cpp
)

# 添加 Kernel 信息 (格式: OP_TYPE|KERNEL_DIR|KERNEL_FILE)
list(APPEND ALL_KERNEL_OPS_INFO
    "Softmax|op_kernel/arch35|softmax_kernel.cpp"
)

# 设置 Tiling include 目录
list(APPEND ALL_TILING_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

# 设置 API include 目录
list(APPEND ALL_API_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_api
)

message(STATUS "Building custom ops for: ${ASCEND_COMPUTE_UNIT}")
message(STATUS "Registered host sources: ${ALL_HOST_OPS_SRCS}")
message(STATUS "Registered API sources: ${ALL_API_OPS_SRCS}")
message(STATUS "Registered kernel info: ${ALL_KERNEL_OPS_INFO}")
message(STATUS "Registered tiling include dirs: ${ALL_TILING_INCLUDE_DIRS}")
message(STATUS "Registered API include dirs: ${ALL_API_INCLUDE_DIRS}")

# ================================== 构建库 ==================================

# Run autogen
npu_op_code_gen(
    SRC ${ALL_HOST_OPS_SRCS}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    COMPILE_OPTIONS
        -I$ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/include
        -I$ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/asc/include/tiling
        -I$ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc
        -I$ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc/op_common
        -I$ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc/base
)

# Tiling library
npu_op_library(cust_optiling TILING ${ALL_HOST_OPS_SRCS})
target_include_directories(cust_optiling PRIVATE
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/include
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/asc/include/tiling
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc/base
    ${ALL_TILING_INCLUDE_DIRS}
)

# ACLNN API library
npu_op_library(cust_opapi ACLNN ${ALL_API_OPS_SRCS})
target_include_directories(cust_opapi PRIVATE
    ${ALL_API_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/arch35
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/include
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/include/aclnn
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/asc
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/asc/include
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/asc/include/interface
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/asc/include/basic_api
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/asc/impl/basic_api
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/asc/impl/utils
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/ascendc/include/basic_api/impl
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc/base
)

# Graph proto library (InferShape + OpDef registration)
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ALL_HOST_OPS_SRCS}
    ${proto_src}
)
target_include_directories(cust_op_proto PRIVATE
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/include
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/asc/include/tiling
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/pkg_inc/base
    ${ALL_TILING_INCLUDE_DIRS}
)

# Kernel sources - 从注册信息生成
foreach(KERNEL_INFO ${ALL_KERNEL_OPS_INFO})
    string(REPLACE "|" ";" KERNEL_PARTS ${KERNEL_INFO})
    list(GET KERNEL_PARTS 0 KERNEL_OP_TYPE)
    list(GET KERNEL_PARTS 1 KERNEL_DIR)
    list(GET KERNEL_PARTS 2 KERNEL_FILE)
    message(STATUS "Adding kernel: ${KERNEL_OP_TYPE}, dir=${KERNEL_DIR}, file=${KERNEL_FILE}")

    npu_op_kernel_sources(all_kernels
        OP_TYPE ${KERNEL_OP_TYPE}
        KERNEL_DIR ${KERNEL_DIR}
        KERNEL_FILE ${KERNEL_FILE}
    )
endforeach()

# Kernel library
npu_op_kernel_library(all_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name}
    LIBRARY cust_optiling cust_opapi cust_op_proto all_kernels
)

# 将 libopapi.so 声明为 libcust_opapi.so 的 NEEDED 依赖
if(TARGET ${package_name}_ascendc_cust_opapi)
    target_link_directories(${package_name}_ascendc_cust_opapi PRIVATE
        $ENV{ASCEND_HOME_PATH}/${SYSTEM_PREFIX}/lib64
    )
    target_link_libraries(${package_name}_ascendc_cust_opapi PRIVATE opapi)
    message(STATUS "Added libopapi.so as NEEDED dependency of libcust_opapi.so")
endif()
