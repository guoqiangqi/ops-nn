cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(group_norm_silu_quant_pytorch LANGUAGES ASC CXX)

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
    ${ASC_HOME}/aarch64-linux/include
    ${ASC_HOME}/aarch64-linux/include/aclnn
    ${ASC_HOME}/aarch64-linux/include/acl
)

add_library(custom_ops SHARED
    group_norm_silu_quant.asc
)

target_include_directories(custom_ops PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
    ${CANN_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/op_api
)

set(CUST_OPP_PATH "/usr1/z00813531/env/group_norm_silu_quant/vendors/custom_nn")
set(CUST_OPP_LIB_DIR "${CUST_OPP_PATH}/op_api/lib")

target_link_libraries(custom_ops PRIVATE
    torch_npu
    Python3::Python
    ${TORCH_LIBRARIES}
    ${CUST_OPP_LIB_DIR}/libcust_opapi.so
)

target_link_directories(custom_ops PRIVATE
    ${TORCH_NPU_PATH}/lib
    ${ASC_HOME}/aarch64-linux/lib64
    ${CUST_OPP_LIB_DIR}
)

set_target_properties(custom_ops PROPERTIES
    BUILD_RPATH "${CUST_OPP_LIB_DIR}"
    INSTALL_RPATH "${CUST_OPP_LIB_DIR}"
)

target_compile_options(custom_ops PRIVATE
    ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
