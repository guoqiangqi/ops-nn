# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.14)
project(glu_kernel_ut)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set CANN environment
if(NOT DEFINED ASCEND_HOME_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    else()
        message(FATAL_ERROR "ASCEND_HOME_PATH is not set. Please set it via -DASCEND_HOME_PATH or environment variable.")
    endif()
endif()

message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")

set(ASCEND_DRIVER_PATH ${ASCEND_HOME_PATH}/driver)

# Find GTest
find_package(GTest QUIET)
if(NOT GTest_FOUND)
    message(STATUS "GTest not found via find_package, trying manual search...")
    find_path(GTEST_INCLUDE_DIR gtest/gtest.h
        PATHS /usr/include /usr/local/include
    )
    find_library(GTEST_LIBRARY gtest
        PATHS /usr/lib /usr/local/lib /usr/lib64 /usr/local/lib64
    )
    find_library(GTEST_MAIN_LIBRARY gtest_main
        PATHS /usr/lib /usr/local/lib /usr/lib64 /usr/local/lib64
    )
    if(GTEST_INCLUDE_DIR AND GTEST_LIBRARY AND GTEST_MAIN_LIBRARY)
        set(GTEST_FOUND TRUE)
        set(GTEST_INCLUDE_DIRS ${GTEST_INCLUDE_DIR})
        set(GTEST_LIBRARIES ${GTEST_LIBRARY} ${GTEST_MAIN_LIBRARY})
        message(STATUS "Found GTest manually: ${GTEST_LIBRARIES}")
    else()
        message(FATAL_ERROR "GTest not found. Please install: sudo apt-get install libgtest-dev")
    endif()
endif()

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/aclnn
    ${ASCEND_DRIVER_PATH}/include
    ${GTEST_INCLUDE_DIRS}
)

# Link directories
link_directories(
    ${ASCEND_HOME_PATH}/lib64
    ${ASCEND_DRIVER_PATH}/lib64
)

# Compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -Wall -Wextra")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC")

# Add test executable - simplified version (interface testing)
add_executable(test_glu_kernel_v2
    test_glu_kernel_v2.cpp
)

# Link libraries
target_link_libraries(test_glu_kernel_v2
    ${GTEST_LIBRARIES}
    pthread
    ascendcl
    acl_op_compiler
)

# Enable testing
enable_testing()
add_test(NAME GluKernelInterfaceTest COMMAND test_glu_kernel_v2)

message(STATUS "=== GLU Kernel UT configuration completed ===")
message(STATUS "Build with: cd build && cmake .. && make -j")
message(STATUS "Run with: ./test_glu_kernel_v2")
message(STATUS "")
message(STATUS "Note: This version tests the kernel interface without executing the actual kernel.")
message(STATUS "For full kernel execution testing, see README_KERNEL_UT.md")
