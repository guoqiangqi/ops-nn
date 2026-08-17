# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

cmake_minimum_required(VERSION 3.14)

project(ACLNN_DSQ_EXAMPLE)

add_compile_options(-std=c++11)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "./bin")
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

add_executable(opapi_test
               test_aclnn_dequant_situ_quant.cpp)

add_executable(test_perf_dequant_situ_quant
               test_perf_aclnn_dequant_situ_quant.cpp)

if(NOT "$ENV{ASCEND_CUSTOM_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_CUSTOM_PATH})
else()
    set(ASCEND_PATH "$ENV{ASCEND_HOME_PATH}")
endif()

set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
    ${INCLUDE_BASE_DIR}
    ${INCLUDE_BASE_DIR}/aclnn
    ${ASCEND_PATH}/opp/vendors/custom_nn/op_api/include
)

target_link_libraries(opapi_test PRIVATE
                      ${ASCEND_PATH}/lib64/libascendcl.so
                      ${ASCEND_PATH}/lib64/libnnopbase.so
                      ${ASCEND_PATH}/lib64/libopapi_math.so
                      ${ASCEND_PATH}/lib64/libopapi_nn.so
                      ${ASCEND_PATH}/opp/vendors/custom_nn/op_api/lib/libcust_opapi.so)

target_link_libraries(test_perf_dequant_situ_quant PRIVATE
                      ${ASCEND_PATH}/lib64/libascendcl.so
                      ${ASCEND_PATH}/lib64/libnnopbase.so
                      ${ASCEND_PATH}/lib64/libopapi_math.so
                      ${ASCEND_PATH}/lib64/libopapi_nn.so
                      ${ASCEND_PATH}/opp/vendors/custom_nn/op_api/lib/libcust_opapi.so)

install(TARGETS opapi_test test_perf_dequant_situ_quant DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
