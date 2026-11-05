# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

if(UT_TEST_ALL OR OP_API_UT)
  file(
    GLOB SUBDIRECTORIES
    LIST_DIRECTORIES true
    RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/*
    )
  foreach(SUBDIR ${SUBDIRECTORIES})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${SUBDIR}/CMakeLists.txt)
      add_subdirectory(${SUBDIR})
    endif()
  endforeach()
  gen_aclnn_with_opdef()

  ## add opapi so
  add_library(${OPHOST_NAME}_opapi SHARED
          $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_obj>>
          $<$<TARGET_EXISTS:opbuild_gen_aclnn_all>:$<TARGET_OBJECTS:opbuild_gen_aclnn_all>>
          )
  target_sources(${OPHOST_NAME}_opapi PRIVATE ${CMAKE_SOURCE_DIR}/tests/ut/empty.cpp)
  target_link_libraries(${OPHOST_NAME}_opapi PRIVATE
          $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
          opapi_math_stub
          )

  ## make ophost ut exe
  set(OP_API_UT_COMMON_INC ${CMAKE_CURRENT_SOURCE_DIR}/op_api_ut_common/inc CACHE STRING "opapi ut common include path" FORCE)
  set(OP_API_UT_EXE ${PKG_NAME}_op_api_ut)
  add_executable(${OP_API_UT_EXE}
          ut_main.cpp
          $<$<TARGET_EXISTS:${OP_API_MODULE_NAME}_cases_obj>:$<TARGET_OBJECTS:${OP_API_MODULE_NAME}_cases_obj>>
          )
  # L0 symbols stay private in the product library. Reuse its single production
  # object in the test executable to exercise failure propagation without exporting an ABI.
  if((UT_TEST_ALL OR NOT ASCEND_OP_NAME OR "convolution_forward" IN_LIST ASCEND_OP_NAME)
      AND TARGET ${OPHOST_NAME}_opapi_obj)
    get_target_property(_conv_l0_sources ${OPHOST_NAME}_opapi_obj SOURCES)
    list(FILTER _conv_l0_sources INCLUDE REGEX "/convolution[.]cpp$")
    list(LENGTH _conv_l0_sources _conv_l0_source_count)
    if(NOT _conv_l0_source_count EQUAL 1)
      message(FATAL_ERROR "Convolution L0 UT requires exactly one production convolution.cpp object")
    endif()
    set(_conv_l0_objects "$<FILTER:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_obj>,INCLUDE,/convolution[.]cpp[.]o$>")
    target_sources(${OP_API_UT_EXE} PRIVATE "${_conv_l0_objects}")
    target_link_libraries(${OP_API_UT_EXE} PRIVATE unified_dlog)
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/convolution_l0_ut_objects.txt"
        CONTENT "${_conv_l0_objects}\n")
  endif()
  target_compile_definitions(${OP_API_UT_EXE} PRIVATE
          LOG_CPP
          )
  target_compile_options(${OP_API_UT_EXE} PUBLIC -fPIE -fno-access-control)
  target_include_directories(${OP_API_UT_EXE} PRIVATE
          ${OP_API_UT_COMMON_INC}
          ${HI_PYTHON_INC}
          ${ASCEND_DIR}/include
          ${ASCEND_DIR}/pkg_inc
          )
  add_dependencies(${OP_API_UT_EXE}
          ophost_${PKG_NAME}_ut
  )
  target_link_directories(${OP_API_UT_EXE} PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)
  target_link_libraries(${OP_API_UT_EXE} PRIVATE
          $<$<TARGET_EXISTS:ophost_${PKG_NAME}_ut>:$<TARGET_OBJECTS:ophost_${PKG_NAME}_ut>>
          $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
          -Wl,--whole-archive
          -Wl,--as-needed
              op_api_ut_common
              ${OPHOST_NAME}_opapi
              nnopbase
          -Wl,--no-as-needed
          graph
          gtest
          -Wl,--no-whole-archive
          platform
          register
          opp_registry
          rt2_registry
          error_manager
          c_sec
          ${CMAKE_DL_LIBS}
          )
  ## exec ophost ut exe
  if(ENABLE_UT_EXEC)
    if (EXISTS ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64/libopapi_math.so)
        set(API_PATH ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64/libopapi_math.so)
    endif()
    if(ENABLE_ASAN)
      execute_process(
        COMMAND ${CMAKE_C_COMPILER} -print-file-name=libasan.so
        OUTPUT_VARIABLE LIBASAN_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE result
      )
      if(NOT result EQUAL 0)
        message(FATAL_ERROR "compiler not support asan, please disable asan")
      endif()

      execute_process(
        COMMAND ${CMAKE_C_COMPILER} -print-file-name=libstdc++.so
        OUTPUT_VARIABLE LIBSTDC_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE stdc_result
      )
      if(NOT stdc_result EQUAL 0)
        message(FATAL_ERROR "not find libstdc++.so, please confirm.")
      endif()
      add_custom_command(
          TARGET ${OP_API_UT_EXE}
          POST_BUILD
          COMMAND
              ${CMAKE_COMMAND} -E env LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}
              LD_PRELOAD=${LIBASAN_PATH}:${LIBSTDC_PATH}:${API_PATH}
              ASAN_OPTIONS=detect_leaks=0
              ./${OP_API_UT_EXE}
              COMMENT "Run ops op_api utest with asan"
      )
    else()
      add_custom_command(
              TARGET ${OP_API_UT_EXE}
              POST_BUILD
              COMMAND
              ${CMAKE_COMMAND} -E env LD_PRELOAD=${API_PATH} LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH} ./${OP_API_UT_EXE}
              COMMENT "Run ops op_api utest"
      )
    endif()
  endif()
endif()
