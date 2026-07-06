cmake_minimum_required(VERSION 3.16)
project(opbase_objects LANGUAGES CXX)

# Import source file lists from opbase's own cmake/variables.cmake,
# substituting the correct source path before evaluation.
set(_d "")
string(APPEND _d "$")
file(READ ${OPBASE_SOURCE_PATH}/cmake/variables.cmake _opbase_vars_raw)
string(REPLACE "${_d}{CMAKE_CURRENT_SOURCE_DIR}" "${OPBASE_SOURCE_PATH}"
       _opbase_vars_fixed "${_opbase_vars_raw}")
string(REPLACE " CACHE" "" _opbase_vars_fixed "${_opbase_vars_fixed}")
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/_opbase_variables.cmake "${_opbase_vars_fixed}")
include(${CMAKE_CURRENT_BINARY_DIR}/_opbase_variables.cmake)

if(OPS_BASE_INFER_SRC)
  add_library(ops_base_infer_objs OBJECT ${OPS_BASE_INFER_SRC})
  target_include_directories(ops_base_infer_objs PRIVATE ${OP_PROTO_INCLUDE})
  target_compile_options(ops_base_infer_objs PRIVATE
    $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1>
    -Dgoogle=ascend_private
    -fvisibility=hidden
  )
  target_link_libraries(ops_base_infer_objs PRIVATE
    $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
    $<BUILD_INTERFACE:dlog_headers>
  )
endif()

if(OPS_BASE_TILING_SRC)
  add_library(ops_base_tiling_objs OBJECT ${OPS_BASE_TILING_SRC})
  target_include_directories(ops_base_tiling_objs PRIVATE ${OP_TILING_INCLUDE})
  target_compile_options(ops_base_tiling_objs PRIVATE
    $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1>
    -Dgoogle=ascend_private
    -fvisibility=hidden
    -fno-strict-aliasing
  )
  target_link_libraries(ops_base_tiling_objs PRIVATE
    $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
    $<BUILD_INTERFACE:dlog_headers>
    tiling_api
  )
endif()

if(OPS_BASE_UTIL_SRC)
  add_library(ops_base_util_objs OBJECT ${OPS_BASE_UTIL_SRC})
  target_include_directories(ops_base_util_objs PRIVATE ${OP_TILING_INCLUDE})
  target_compile_options(ops_base_util_objs PRIVATE
    $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1>
    -Dgoogle=ascend_private
    -fvisibility=hidden
  )
  target_link_libraries(ops_base_util_objs PRIVATE
    $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
    $<BUILD_INTERFACE:dlog_headers>
  )
endif()
