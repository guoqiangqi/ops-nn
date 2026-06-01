cmake_minimum_required(VERSION 3.16)
project(gemma_rms_norm_cust_profiling LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()
if(NOT ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "/home/developer/Ascend/cann-9.0.0-beta.2")
endif()
message(STATUS "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}")

set(CUSTOM_NN_DIR "${ASCEND_HOME_PATH}/vendors/custom_nn")

include_directories(
    ${ASCEND_HOME_PATH}/x86_64-linux/include
    ${ASCEND_HOME_PATH}/runtime/include
    ${CUSTOM_NN_DIR}/op_api/include
    ${CUSTOM_NN_DIR}/op_api/include/aclnnop
)

link_directories(
    ${ASCEND_HOME_PATH}/x86_64-linux/lib64
    ${ASCEND_HOME_PATH}/runtime/lib64
    ${CUSTOM_NN_DIR}/op_api/lib
)

add_executable(profile_harness profile_harness.cpp)
target_link_libraries(profile_harness
    PRIVATE cust_opapi nnopbase opapi ascendcl pthread dl)
target_compile_options(profile_harness PRIVATE -Wall -Wno-unused-result)
