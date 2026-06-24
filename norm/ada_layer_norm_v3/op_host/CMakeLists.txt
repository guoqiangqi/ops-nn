# ----------------------------------------------------------------------------------------------------------
# op_host standalone build（glob 扫源，算子无关）。
# def/infershape glob *_def.cpp / *_infershape.cpp；tiling 按 SoC 选 arch35/arch22 子目录再 glob。
# op_api(ACLNN) 仅当 op_api/ 有 .cpp 时才编（空则走 autogen aclnn，档A；有则 cust_opapi，档B）。
# ----------------------------------------------------------------------------------------------------------

# 工程根（上一层）：让 tiling 的 `../../tiling`、`../../op_kernel` 相对 include 解析。
set(REPO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)

file(GLOB host_ops_def_srcs        ${CMAKE_CURRENT_SOURCE_DIR}/*_def.cpp)
file(GLOB host_ops_infershape_srcs ${CMAKE_CURRENT_SOURCE_DIR}/*_infershape.cpp)

# Tiling：按 SoC 先选 arch 子目录再 glob（arch35=ascend950，否则 arch22）。
if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
    file(GLOB host_ops_tiling_srcs ${CMAKE_CURRENT_SOURCE_DIR}/arch35/*_tiling*.cpp)
else()
    file(GLOB host_ops_tiling_srcs ${CMAKE_CURRENT_SOURCE_DIR}/arch22/*_tiling*.cpp)
endif()

set(host_ops_srcs
    ${host_ops_def_srcs}
    ${host_ops_infershape_srcs}
    ${host_ops_tiling_srcs}
)

# 公共 include 根（CANN 标准头 + 工程自带 tiling/ 与 op_kernel/ 头库）。
set(OP_HOST_INCLUDES
    ${REPO_ROOT}
    ${REPO_ROOT}/tiling
    ${REPO_ROOT}/op_kernel
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include
    # `#include "log/log.h"` 在 include/op_common/ 下（ops-nn 风格裸 include）。
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include/op_common
    # `#include "util/shape_util.h"` 在 include/op_common/op_host/ 下。
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include/op_common/op_host
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/asc/include
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/asc/include/tiling
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/base
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/exe_graph
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/graph
)

set(SECURE_COMPILE_OPTIONS -fPIC -fstack-protector-all)
set(SECURE_LINK_OPTIONS -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack)

# Autogen：从 OpDef 产 op_proto.cc / binary 配置 / aclnn 头。
# codegen helper 硬编码 -std=c++11；放 -std=c++17 在后令其生效（tiling-key 多语句 constexpr 需 C++14+）。
npu_op_code_gen(
    SRC ${host_ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    COMPILE_OPTIONS
        -std=c++17
        -I${REPO_ROOT}
        -I${REPO_ROOT}/tiling
        -I${REPO_ROOT}/op_kernel
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include/op_common
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include/op_common/op_host
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/asc/include
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/asc/include/tiling
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/op_common
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/base
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/exe_graph
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/graph
)

# Tiling 库
npu_op_library(cust_optiling TILING ${host_ops_srcs})
target_include_directories(cust_optiling PRIVATE ${OP_HOST_INCLUDES})
target_compile_options(cust_optiling PRIVATE ${SECURE_COMPILE_OPTIONS})
target_link_options(cust_optiling PRIVATE ${SECURE_LINK_OPTIONS})

# Graph proto 库（autogen op_proto.cc + op_graph/*_proto.h）
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH ${host_ops_srcs} ${proto_src})
target_include_directories(cust_op_proto PRIVATE ${OP_HOST_INCLUDES})
target_compile_options(cust_op_proto PRIVATE ${SECURE_COMPILE_OPTIONS})
target_link_options(cust_op_proto PRIVATE ${SECURE_LINK_OPTIONS})

set(PKG_LIBS cust_optiling cust_op_proto)

# ACLNN 库（档B）：仅当 op_api/ 有手写 .cpp 时编。空则走 autogen aclnn（档A）。
set(op_api_dir ${REPO_ROOT}/op_api)
file(GLOB op_api_srcs ${op_api_dir}/*.cpp)
if(op_api_srcs)
    npu_op_library(cust_opapi ACLNN ${op_api_srcs})
    target_include_directories(cust_opapi PRIVATE
        ${op_api_dir}
        $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include
        $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include/aclnn
        $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/asc/include
        $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc
        $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/op_common
        $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/base
        $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/aicpu
    )
    target_compile_options(cust_opapi PRIVATE ${SECURE_COMPILE_OPTIONS})
    target_link_options(cust_opapi PRIVATE ${SECURE_LINK_OPTIONS})
    list(APPEND PKG_LIBS cust_opapi)
endif()

npu_op_package_add(${package_name} LIBRARY ${PKG_LIBS})
