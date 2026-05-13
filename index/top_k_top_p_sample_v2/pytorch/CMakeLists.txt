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

set(CANN_INCLUDE_DIRS
    ${ASCEND_CANN_PACKAGE_LINUX_PATH}/include
    ${ASCEND_CANN_PACKAGE_LINUX_PATH}/include/aclnn
    ${ASCEND_CANN_PACKAGE_LINUX_PATH}/include/acl
)

set(CANN_LIB_DIRS
    ${ASCEND_CANN_PACKAGE_LINUX_PATH}/lib64
)

add_library(custom_ops_tktpsv2 SHARED
    top_k_top_p_sample_v2.asc
)

target_include_directories(custom_ops_tktpsv2 PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
    ${CANN_INCLUDE_DIRS}
)

target_link_libraries(custom_ops_tktpsv2 PRIVATE
    torch_npu
    Python3::Python
    ${TORCH_LIBRARIES}
    ${CANN_LIB_DIRS}/libopapi.so
)

target_link_directories(custom_ops_tktpsv2 PRIVATE
    ${TORCH_NPU_PATH}/lib
    ${CANN_LIB_DIRS}
)

target_compile_options(custom_ops_tktpsv2 PRIVATE
    ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
