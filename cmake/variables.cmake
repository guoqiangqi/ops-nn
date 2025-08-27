# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

set(COMMON_NAME common_${PKG_NAME})
set(OPHOST_NAME ophost_${PKG_NAME})
set(OPAPI_NAME opapi_${PKG_NAME})
set(GRAPH_PLUGIN_NAME graph_plugin_${PKG_NAME})
# interface, 用于收集aclnn/aclnn_inner/aclnn_exclude的def文件
add_library(${OPHOST_NAME}_opdef_aclnn_obj INTERFACE)
add_library(${OPHOST_NAME}_opdef_aclnn_inner_obj INTERFACE)
add_library(${OPHOST_NAME}_opdef_aclnn_exclude_obj INTERFACE)

set(OP_CATEGORY_LIST "activation" "conv" "foreach" "fusedop" "index" "loss" "matmul" "norm" "optim" "pooling" "quant" "rnn")

# config variables
option(ENABLE_CCACHE              "Enable ccache capability"        ON)
option(PREPARE_BUILD              "Prepare Build"                   OFF)
option(ENABLE_CUSTOM              "Enable build custom"             OFF)
option(ENABLE_PACKAGE             "Enable build package"            OFF)
set(ASCEND_COMPUTE_UNIT           "ascend910b"                      CACHE   STRING   "soc that need to be compiled")
set(ASCEND_OP_NAME                "ALL"                             CACHE   STRING   "operators that need to be compiled")
set(vendor_name                   "customize"                       CACHE   STRING   "vendor name")

# 获取基础 CANN 路径
if(CUSTOM_ASCEND_CANN_PACKAGE_PATH)
  set(ASCEND_CANN_PACKAGE_PATH ${CUSTOM_ASCEND_CANN_PACKAGE_PATH})
elseif(DEFINED ENV{ASCEND_HOME_PATH})
  set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
elseif(DEFINED ENV{ASCEND_OPP_PATH})
  get_filename_component(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_OPP_PATH}/.." ABSOLUTE)
else()
  set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/latest")
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH}")

# python
if(NOT DEFINED ASCEND_PYTHON_EXECUTABLE)
  set(ASCEND_PYTHON_EXECUTABLE python3 CACHE STRING "")
endif()

# soc
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
  message(FATAL_ERROR "ASCEND_COMPUTE_UNIT not set!")
endif()

# src path
get_filename_component(OPS_NN_DIR                 "${CMAKE_CURRENT_SOURCE_DIR}"                 REALPATH)
get_filename_component(OPS_NN_CMAKE_DIR           "${OPS_NN_DIR}/cmake"                         REALPATH)
get_filename_component(OPS_NN_COMMON_INC          "${OPS_NN_DIR}/common/include"                REALPATH)
get_filename_component(OPS_NN_OP_COMMON_INC       "${OPS_NN_COMMON_INC}/op_common"              REALPATH)
get_filename_component(OPS_NN_UTILS_KERNEL_INC    "${OPS_NN_COMMON_INC}/opapi"                  REALPATH)
get_filename_component(OPS_KERNEL_BINARY_SCRIPT   "${OPS_NN_DIR}/scripts/kernel/binary_script"  REALPATH)
get_filename_component(OPS_KERNEL_BINARY_CONFIG   "${OPS_NN_DIR}/scripts/kernel/binary_config"  REALPATH)

# install path
if(ENABLE_CUSTOM)
  # custom package install path
  set(ACLNN_INC_INSTALL_DIR           packages/vendors/${vendor_name}/op_api/include)
  set(ACLNN_LIB_INSTALL_DIR           packages/vendors/${vendor_name}/op_api/lib)
  set(OPS_INFO_INSTALL_DIR            packages/vendors/${vendor_name}/op_impl/ai_core/tbe/config)
  set(IMPL_INSTALL_DIR                packages/vendors/${vendor_name}/op_impl/ai_core/tbe/${vendor_name}_impl/ascendc)
  set(IMPL_DYNAMIC_INSTALL_DIR        packages/vendors/${vendor_name}/op_impl/ai_core/tbe/${vendor_name}_impl/dynamic)
  set(BIN_KERNEL_INSTALL_DIR          packages/vendors/${vendor_name}/op_impl/ai_core/tbe/kernel)
  set(BIN_KERNEL_CONFIG_INSTALL_DIR   packages/vendors/${vendor_name}/op_impl/ai_core/tbe/kernel/config)
  set(OPTILING_INSTALL_DIR            packages/vendors/${vendor_name}/op_impl/ai_core/tbe/op_tiling/)
  set(OPTILING_LIB_INSTALL_DIR        packages/vendors/${vendor_name}/op_impl/ai_core/tbe/op_tiling/lib/linux/${CMAKE_SYSTEM_PROCESSOR})
  set(OPPROTO_INC_INSTALL_DIR         packages/vendors/${vendor_name}/op_proto/inc)
  set(OPPROTO_LIB_INSTALL_DIR         packages/vendors/${vendor_name}/op_proto/lib/linux/${CMAKE_SYSTEM_PROCESSOR})
else()
  # built-in package install path
endif()

# util path
set(ASCEND_TENSOR_COMPILER_PATH ${ASCEND_CANN_PACKAGE_PATH}/compiler)
set(ASCEND_CCEC_COMPILER_PATH ${ASCEND_TENSOR_COMPILER_PATH}/ccec_compiler/bin)
set(OP_BUILD_TOOL ${ASCEND_CANN_PACKAGE_PATH}/tools/opbuild/op_build)

# output path
set(ASCEND_AUTOGEN_PATH     ${CMAKE_BINARY_DIR}/autogen)
set(ASCEND_KERNEL_SRC_DST   ${CMAKE_BINARY_DIR}/tbe/ascendc)
set(ASCEND_KERNEL_CONF_DST  ${CMAKE_BINARY_DIR}/tbe/config)
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})
file(MAKE_DIRECTORY ${ASCEND_KERNEL_SRC_DST})
file(MAKE_DIRECTORY ${ASCEND_KERNEL_CONF_DST})
set(CUSTOM_COMPILE_OPTIONS "custom_compile_options.ini")
set(CUSTOM_OPC_OPTIONS "custom_opc_options.ini")
execute_process(
  COMMAND rm -rf ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS}
  COMMAND rm -rf ${ASCEND_AUTOGEN_PATH}/${CUSTOM_OPC_OPTIONS}
  COMMAND touch ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS}
  COMMAND touch ${ASCEND_AUTOGEN_PATH}/${CUSTOM_OPC_OPTIONS}
)

# pack path
set(CMAKE_INSTALL_PREFIX ${CMAKE_BINARY_DIR}/../build_out)

set(OPAPI_INCLUDE
  ${C_SEC_INCLUDE}
  ${PLATFORM_INC_DIRS}
  ${OPBASE_INC_DIRS}
  ${METADEF_INCLUDE_DIRS}
  ${NNOPBASE_INCLUDE_DIRS}
  ${NPURUNTIME_INCLUDE_DIRS}
  ${JSON_INCLUDE}
  ${OPS_NN_DIR}
  ${OPS_NN_DIR}/common/include
  ${OPS_NN_DIR}/common/include/common
  ${TOP_DIR}/output/${PRODUCT}/aclnnop_resource
  ${OPS_NN_DIR}/inner/ops_legacy/op_api
)

set(OP_TILING_INCLUDE
  ${C_SEC_INCLUDE}
  ${PLATFORM_INC_DIRS}
  ${JSON_INCLUDE}
  ${OPBASE_INC_DIRS}
  ${METADEF_INCLUDE_DIRS}
  ${TILINGAPI_INC_DIRS}
  ${NPURUNTIME_INCLUDE_DIRS}
  ${OPBASE_INC_DIRS}
  ${OPS_NN_DIR}
  ${OPS_NN_DIR}/common/include
  ${OPS_NN_DIR}/inner/ops_legacy/op_tiling
)

set(OP_PROTO_INCLUDE
  ${C_SEC_INCLUDE}
  ${METADEF_INCLUDE_DIRS}
  ${OPBASE_INC_DIRS}
  ${NPURUNTIME_INCLUDE_DIRS}
  ${OPS_NN_DIR}/matmul
  ${OPS_NN_DIR}/common/include
)
