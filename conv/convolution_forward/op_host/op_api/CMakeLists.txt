# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

cmake_minimum_required(VERSION 3.14)
message(STATUS "Built conv forward op_api")

if(ENABLE_TEST STREQUAL "")
  if(("${COMPILER_TYPE}" STREQUAL "llvm") AND ("${PRODUCT_SIDE}" STREQUAL "device"))
    target_sources(opapi PRIVATE aclnn_convolution.cpp convolution.cpp aclnn_quant_convolution.cpp quant_convolution.cpp convolution_util.cpp)
  else()
    if(BUILD_OPEN_PROJECT)
      target_sources(opapi PRIVATE aclnn_convolution.cpp convolution.cpp aclnn_quant_convolution.cpp quant_convolution.cpp convolution_util.cpp)
    else()
      target_sources(opapi PRIVATE aclnn_convolution.cpp convolution.cpp aclnn_quant_convolution.cpp quant_convolution.cpp convolution_util.cpp)
    endif()
  endif()
  target_include_directories(opapi PRIVATE
    ${_opapi_include}
    ${OPS_DIR}/built-in/op_api/inc/level2
    ${OPS_DIR}/built-in/op_api/inc/level0
    ${OPS_DIR}/ops-conv/common/op_host/op_api
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OPS_DIR}/built-in/op_api/src/level2
    )
  target_include_directories(aclnn_ops_infer PRIVATE
    ${_opapi_include}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OPS_DIR}/ops-conv/common/op_host/op_api
    ${OPS_DIR}/built-in/op_api/src/level2
  )
  target_include_directories(aclnn_ops_train PRIVATE
    ${_opapi_include}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OPS_DIR}/ops-conv/common/op_host/op_api
    ${OPS_DIR}/built-in/op_api/src/level2
  )

  if(NOT BUILD_OPEN_PROJECT)
    get_filename_component(BINARY_ABSOLUTE_PATH ${CMAKE_CURRENT_BINARY_DIR} ABSOLUTE)
    add_custom_target(preprocess_for_conv_static
      COMMAND echo "Start insert head-file to convolution api l0 code for Static Compile"
      COMMAND rm -rf ${CMAKE_CURRENT_BINARY_DIR}/autogen && mkdir -p ${CMAKE_CURRENT_BINARY_DIR}/autogen
      COMMAND cp -rf ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp ${CMAKE_CURRENT_BINARY_DIR}/autogen
      COMMAND cp -rf ${CMAKE_CURRENT_SOURCE_DIR}/*.h ${CMAKE_CURRENT_BINARY_DIR}/autogen
      COMMAND ${HI_PYTHON} -B ${OPS_DIR}/built-in/kernel/binary_script/build_opp_kernel_static.py InsertIni -p=${BINARY_ABSOLUTE_PATH}/autogen
    )
    add_dependencies(aclnn_ops_train_static preprocess_for_conv_bp_static)
    file(GLOB _conv_aclnn_static_files "${CMAKE_CURRENT_BINARY_DIR}/autogen/*.cpp")
    target_sources(aclnn_ops_train_static PRIVATE ${_conv_aclnn_static_files})
    target_include_directories(aclnn_ops_train_static PRIVATE ${_opapi_include}
                               ${OPS_DIR}/built-in/op_api/inc/level2
                               ${OPS_DIR}/built-in/op_api/inc/level0
                               ${CMAKE_CURRENT_SOURCE_DIR}
                               ${OPS_DIR}/ops-conv/common/op_host/op_api
                               ${OPS_DIR}/built-in/op_api/src/level2
                               )
    target_include_directories(aclnn_ops_infer_static PRIVATE
        ${_opapi_include}
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${OPS_DIR}/ops-conv/common/op_host/op_api
        ${OPS_DIR}/built-in/op_api/src/level2
    )
  endif()

  target_sources(aclnn_ops_train PRIVATE aclnn_convolution.cpp convolution.cpp aclnn_quant_convolution.cpp quant_convolution.cpp convolution_util.cpp)

elseif(UT_TEST_ALL OR OP_API_UT)
  if(("${COMPILER_TYPE}" STREQUAL "llvm") AND ("${PRODUCT_SIDE}" STREQUAL "device"))
    target_sources(opapi_llt PRIVATE aclnn_convolution.cpp convolution.cpp aclnn_quant_convolution.cpp quant_convolution.cpp convolution_util.cpp)
  else()
    target_sources(opapi_llt PRIVATE aclnn_convolution.cpp convolution.cpp aclnn_quant_convolution.cpp quant_convolution.cpp convolution_util.cpp)
  endif()
  target_sources(aclnn_ops_train_llt PRIVATE aclnn_convolution.cpp convolution.cpp aclnn_quant_convolution.cpp quant_convolution.cpp convolution_util.cpp)

  target_include_directories(opapi_llt PRIVATE
    ${_opapi_include}
    ${OPS_DIR}/built-in/op_api/inc/level2
    ${OPS_DIR}/built-in/op_api/inc/level0
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OPS_DIR}/ops-conv/common/op_host/op_api
    ${OPS_DIR}/built-in/op_api/src/level2
  )
  target_include_directories(aclnn_ops_infer_llt PRIVATE
    ${_opapi_include}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OPS_DIR}/ops-conv/common/op_host/op_api
    ${OPS_DIR}/built-in/op_api/src/level2
  )
  target_include_directories(aclnn_ops_train_llt PRIVATE
    ${_opapi_include}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OPS_DIR}/ops-conv/common/op_host/op_api
    ${OPS_DIR}/built-in/op_api/src/level2
  )
endif()
