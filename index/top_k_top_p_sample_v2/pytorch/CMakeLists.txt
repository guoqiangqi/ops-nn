cmake_minimum_required(VERSION 3.16)

if(NOT BUILD_PYTORCH_BINDING)
    message(STATUS "Skipping pytorch binding build (BUILD_PYTORCH_BINDING not set)")
    return()
endif()

find_package(ASC REQUIRED)
project(top_k_top_p_sample_v2_pytorch LANGUAGES ASC CXX)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_NPU_PATH
)
set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include)

if(DEFINED ASCEND_CANN_PACKAGE_LINUX_PATH AND NOT "${ASCEND_CANN_PACKAGE_LINUX_PATH}" STREQUAL "")
    set(CANN_LINUX_PATH ${ASCEND_CANN_PACKAGE_LINUX_PATH})
elseif(DEFINED ASC_HOME)
    set(CANN_LINUX_PATH ${ASC_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux)
elseif(DEFINED ENV{ASCEND_HOME_PATH})
    set(CANN_LINUX_PATH $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux)
else()
    message(FATAL_ERROR "Cannot determine CANN platform path. Set ASCEND_HOME_PATH env var or ensure find_package(ASC) sets ASCEND_CANN_PACKAGE_LINUX_PATH")
endif()
message(STATUS "CANN_LINUX_PATH: ${CANN_LINUX_PATH}")

set(CANN_INCLUDE_DIRS
    ${CANN_LINUX_PATH}/include
    ${CANN_LINUX_PATH}/include/aclnn
    ${CANN_LINUX_PATH}/include/acl
)

if(NOT DEFINED CUST_OPP_PATH)
    if(DEFINED ENV{ASCEND_CUSTOM_OPP_PATH})
        set(CUST_OPP_PATH "$ENV{ASCEND_CUSTOM_OPP_PATH}/custom_nn")
    elseif(DEFINED ASC_HOME AND EXISTS "${ASC_HOME}/opp/vendors/custom_nn")
        set(CUST_OPP_PATH "${ASC_HOME}/opp/vendors/custom_nn")
    elseif(DEFINED ENV{ASCEND_HOME_PATH} AND EXISTS "$ENV{ASCEND_HOME_PATH}/opp/vendors/custom_nn")
        set(CUST_OPP_PATH "$ENV{ASCEND_HOME_PATH}/opp/vendors/custom_nn")
    else()
        set(CUST_OPP_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../build_out/install/packages/vendors/custom_nn")
    endif()
endif()
set(CUST_OPP_LIB_DIR "${CUST_OPP_PATH}/op_api/lib")

add_library(custom_ops_tktpsv2 SHARED
    top_k_top_p_sample_v2.asc
)

target_include_directories(custom_ops_tktpsv2 PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
    ${CANN_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/op_api
)

target_link_libraries(custom_ops_tktpsv2 PRIVATE
    torch_npu
    Python3::Python
    ${TORCH_LIBRARIES}
    ${CUST_OPP_LIB_DIR}/libcust_opapi.so
)

target_link_directories(custom_ops_tktpsv2 PRIVATE
    ${TORCH_NPU_PATH}/lib
    ${CANN_LINUX_PATH}/lib64
    ${CUST_OPP_LIB_DIR}
)

set_target_properties(custom_ops_tktpsv2 PROPERTIES
    BUILD_RPATH "${CUST_OPP_LIB_DIR}"
    INSTALL_RPATH "${CUST_OPP_LIB_DIR}"
)

target_compile_options(custom_ops_tktpsv2 PRIVATE
    ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
