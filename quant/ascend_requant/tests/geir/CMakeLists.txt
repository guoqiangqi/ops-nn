# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)
project(ascend_requant_geir_st LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT DEFINED CANN_HOME)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(CANN_HOME "$ENV{ASCEND_HOME_PATH}")
    elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(CANN_HOME "$ENV{ASCEND_TOOLKIT_HOME}")
    else()
        message(FATAL_ERROR
            "CANN_HOME is required; pass -DCANN_HOME=<cann> or source set_env.sh")
    endif()
endif()

if(NOT DEFINED GEIR_VENDOR_DIR)
    message(FATAL_ERROR
        "GEIR_VENDOR_DIR is required and must name the isolated installed vendor")
endif()
if(NOT IS_ABSOLUTE "${GEIR_VENDOR_DIR}")
    message(FATAL_ERROR "GEIR_VENDOR_DIR must be absolute: ${GEIR_VENDOR_DIR}")
endif()
if(NOT IS_DIRECTORY "${GEIR_VENDOR_DIR}")
    message(FATAL_ERROR "GEIR_VENDOR_DIR does not exist: ${GEIR_VENDOR_DIR}")
endif()

set(GEIR_COMMON_INCLUDES
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CANN_HOME}/x86_64-linux/include"
    "${CANN_HOME}/x86_64-linux/include/graph"
    "${CANN_HOME}/x86_64-linux/include/ge"
    "${CANN_HOME}/x86_64-linux/pkg_inc"
    "${CANN_HOME}/opp/built-in/op_proto/inc"
    "${GEIR_VENDOR_DIR}/op_proto/inc"
)

set(GEIR_COMMON_LIBRARIES
    graph
    ge_runner
    graph_base
)

link_directories("${CANN_HOME}/x86_64-linux/lib64")

# The route target deliberately has no manifest or registry-callback source.
# It can be built and run before the complete GEIR case matrix exists.
add_executable(geir_route
    route_main.cpp
)
target_include_directories(geir_route PRIVATE ${GEIR_COMMON_INCLUDES})
target_link_libraries(geir_route PRIVATE ${GEIR_COMMON_LIBRARIES})

# The suite target owns manifest execution and the installed V1 dtype callback.
add_executable(geir_suite
    suite_main.cpp
)
target_include_directories(geir_suite PRIVATE ${GEIR_COMMON_INCLUDES})
target_link_libraries(geir_suite PRIVATE
    ${GEIR_COMMON_LIBRARIES}
    opp_registry
    metadef
    dl
)
