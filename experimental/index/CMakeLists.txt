# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0
# ----------------------------------------------------------------------------

set(OPTEST_NAME optest_${PKG_NAME})

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUB_DIR ${CURRENT_DIRS})
  # 如果指定了 ASCEND_OP_NAME，只处理匹配的算子
  if(NOT "${ASCEND_OP_NAME}" STREQUAL "")
    list(FIND ASCEND_OP_NAME ${SUB_DIR} _IDX)
    if(_IDX EQUAL -1)
      continue()
    endif()
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
    add_subdirectory(${SUB_DIR})
  else()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/op_host/CMakeLists.txt")
      add_subdirectory(${SUB_DIR}/op_host)
    endif()
  endif()
endforeach()
