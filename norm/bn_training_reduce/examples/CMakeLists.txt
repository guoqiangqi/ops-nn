# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.16)
project(bn_training_reduce_examples LANGUAGES CXX)

if(NOT DEFINED ASCEND_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_PATH "$ENV{ASCEND_HOME_PATH}")
    elseif(DEFINED ENV{ASCEND_OPP_PATH})
        get_filename_component(ASCEND_PATH "$ENV{ASCEND_OPP_PATH}" DIRECTORY)
    else()
        message(FATAL_ERROR "Source CANN set_env.sh or pass -DASCEND_PATH=<CANN root>")
    endif()
endif()

add_executable(test_geir_bn_training_reduce test_geir_bn_training_reduce.cpp)
target_compile_features(test_geir_bn_training_reduce PRIVATE cxx_std_17)
target_include_directories(test_geir_bn_training_reduce PRIVATE
    "${ASCEND_PATH}/include"
    "${ASCEND_PATH}/include/experiment"
    "${ASCEND_PATH}/compiler/include"
    "${ASCEND_PATH}/compiler/include/ge"
    "${ASCEND_PATH}/compiler/include/graph"
    "${ASCEND_PATH}/opp/built-in/op_proto/inc")
foreach(lib IN ITEMS graph ge_runner graph_base ascendcl c_sec)
    find_library(BN_${lib}_LIBRARY NAMES ${lib}
        HINTS "${ASCEND_PATH}/lib64" "${ASCEND_PATH}/compiler/lib64"
              "${ASCEND_PATH}/compiler/lib64/stub" "${ASCEND_PATH}/runtime/lib64")
    if(NOT BN_${lib}_LIBRARY)
        message(FATAL_ERROR "Missing ${lib}; select a complete CANN SDK with -DASCEND_PATH")
    endif()
    target_link_libraries(test_geir_bn_training_reduce PRIVATE "${BN_${lib}_LIBRARY}")
endforeach()
