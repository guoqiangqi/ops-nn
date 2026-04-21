# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0
# ----------------------------------------------------------------------------
# NOTE: op_host and tests are added by the framework (experimental/index/CMakeLists.txt)
# Only add examples/ here (has its own CMakeLists.txt)

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)

foreach(SUB_DIR ${CURRENT_DIRS})
 # Skip op_host and tests — framework (experimental/index/CMakeLists.txt) handles them
 if(SUB_DIR STREQUAL "op_host" OR SUB_DIR STREQUAL "tests" OR SUB_DIR STREQUAL "op_kernel")
 continue()
 endif()

 if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
 add_subdirectory(${SUB_DIR})
 endif()
endforeach()
