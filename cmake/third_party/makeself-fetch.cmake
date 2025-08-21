# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

# makeself开源软件，无需修改，-D指定
if (DEFINED ENV{MAKESELF_PATH})
set(MAKESELF_PATH "$ENV{MAKESELF_PATH}")
message(STATUS "Using environment variable MAKESELF_PATH: ${MAKESELF_PATH}")
else ()
set(MAKESELF_PATH "/usr/path/" CACHE FILEPATH "Path to makeself")
message(STATUS "Using MAKESELF_PATH: ${MAKESELF_PATH}")
endif ()
# 默认配置的makeself还是不存在则下载
if (NOT EXISTS "${MAKESELF_PATH}/makeself.sh" OR NOT EXISTS "${MAKESELF_PATH}/makeself-header.sh")
set(MAKESELF_URL "https://gitcode.com/cann-src-third-party/makeself/releases/download/release-2.5.0-patch1.0/makeself-release-2.5.0-patch1.tar.gz")
set(MAKESELF_NAME "makeself")
set(MAKESELF_PKG_ARCHIVE "${CMAKE_BINARY_DIR}/${MAKESELF_NAME}.tar.gz")
set(MAKESELF_SRC_DIR "${CMAKE_BINARY_DIR}/${MAKESELF_NAME}")
message(STATUS "Downloading ${MAKESELF_NAME} from ${MAKESELF_URL}")
execute_process(
    COMMAND wget ${MAKESELF_URL} -O ${MAKESELF_PKG_ARCHIVE}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    RESULT_VARIABLE WGET_RESULT
    OUTPUT_VARIABLE WGET_OUTPUT
    ERROR_VARIABLE WGET_ERROR
)
if(NOT WGET_RESULT EQUAL 0)
    message(FATAL_ERROR "wget ${MAKESELF_NAME} failed: ${WGET_ERROR}")
endif()
execute_process(
    COMMAND ${CMAKE_COMMAND} -E tar xzf ${MAKESELF_PKG_ARCHIVE}
    COMMAND ${CMAKE_COMMAND} -E tar xzf ${MAKESELF_PKG_ARCHIVE}
    COMMAND ${CMAKE_COMMAND} -E tar xzf ${MAKESELF_PKG_ARCHIVE}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    RESULT_VARIABLE TAR_RESULT
    OUTPUT_VARIABLE TAR_OUTPUT
    ERROR_VARIABLE TAR_ERROR
)
if(NOT TAR_RESULT EQUAL 0)
    message(FATAL_ERROR "extract ${MAKESELF_NAME} failed: ${TAR_ERROR}")
endif()
set(MAKESELF_PATH "${CMAKE_BINARY_DIR}/makeself-release-2.5.0")
message(STATUS "set makeself success.")
endif()
if (NOT EXISTS "${MAKESELF_PATH}/makeself.sh")
message(FATAL_ERROR "Script not found at: ${MAKESELF_PATH}/makeself.sh\n"
    "Set environment variable: export MAKESELF_PATH=/valid/path\n"
    "Or pass CMake option: -DMAKESELF_PATH=/valid/path")
endif ()
if (NOT EXISTS "${MAKESELF_PATH}/makeself-header.sh")
message(FATAL_ERROR "Script not found at: ${MAKESELF_PATH}/makeself-header.sh\n"
    "Please download the makeself-header.sh file and place it in the same directory as makeself.sh.")
endif ()
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/makeself)
configure_file(${MAKESELF_PATH}/makeself.sh
${CMAKE_BINARY_DIR}/makeself/makeself.sh
COPYONLY)
configure_file(${MAKESELF_PATH}/makeself-header.sh
${CMAKE_BINARY_DIR}/makeself/makeself-header.sh
COPYONLY)
execute_process(
    COMMAND chmod 700 "${CMAKE_BINARY_DIR}/makeself/makeself.sh"
    COMMAND chmod 700 "${CMAKE_BINARY_DIR}/makeself/makeself-header.sh"
    RESULT_VARIABLE CHMOD_RESULT
    ERROR_VARIABLE CHMOD_ERROR
)