cmake_minimum_required(VERSION 3.10)
project(aclnn_soft_shrink_grad_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_MOCK "Use mock aclnn for testing without real operator" OFF)

if(USE_MOCK)
    add_definitions(-DUSE_MOCK_ACLNN)
    message(STATUS "Building with MOCK aclnn")
else()
    message(STATUS "Building with REAL aclnn - NPU output vs CPU golden comparison")
endif()

if(NOT USE_MOCK)
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ASCEND_HOME_PATH not set!")
    endif()

    set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
    message(STATUS "CANN_ROOT: ${CANN_ROOT}")

    find_path(CUSTOM_OP_INCLUDE_DIR
        NAMES aclnn_soft_shrink_grad.h
        PATHS
            ${CANN_ROOT}/opp/vendors/soft_shrink_grad/op_api/include
            $ENV{HOME}/Ascend/opp/vendors/soft_shrink_grad/op_api/include
    )

    if(CUSTOM_OP_INCLUDE_DIR)
        message(STATUS "Found custom operator include dir: ${CUSTOM_OP_INCLUDE_DIR}")
    else()
        message(FATAL_ERROR "Custom operator include directory not found. Install the operator first.")
    endif()
endif()

add_executable(test_aclnn_soft_shrink_grad test_aclnn_soft_shrink_grad.cpp)

if(NOT USE_MOCK)
    target_include_directories(test_aclnn_soft_shrink_grad PRIVATE
        ${CANN_ROOT}/include
        ${CUSTOM_OP_INCLUDE_DIR}
    )

    find_library(CUSTOM_OP_LIBRARY cust_opapi
        PATHS
            ${CANN_ROOT}/opp/vendors/soft_shrink_grad/op_api/lib
            $ENV{HOME}/Ascend/opp/vendors/soft_shrink_grad/op_api/lib
    )

    target_link_libraries(test_aclnn_soft_shrink_grad
        ${CANN_ROOT}/lib64/libascendcl.so
        ${CANN_ROOT}/lib64/libopapi.so
        ${CANN_ROOT}/lib64/libnnopbase.so
        ${CUSTOM_OP_LIBRARY}
    )
endif()
