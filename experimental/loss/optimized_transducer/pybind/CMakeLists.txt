cmake_minimum_required(VERSION 3.14)
project(optimized_transducer_ascend_ops)

set(CMAKE_CXX_STANDARD 14)  # PyTorch 2.1 使用 C++14
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 Python
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)

# 查找 pybind11
execute_process(
    COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 CONFIG REQUIRED)

# 查找 PyTorch
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
list(APPEND CMAKE_PREFIX_PATH ${TORCH_CMAKE_PREFIX})
find_package(Torch REQUIRED)

# 获取 torch_npu 路径
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch_npu; import os; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_VARIABLE TORCH_NPU_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

# Ascend 路径
set(ASCEND_HOME "$ENV{ASCEND_HOME_PATH}")
if(NOT ASCEND_HOME)
    set(ASCEND_HOME "/home/ma-user/Ascend/ascend-toolkit/latest")
endif()

set(CUSTOM_OP_PATH "${ASCEND_HOME}/opp/vendors/custom_nn/op_api")

message(STATUS "ASCEND_HOME: ${ASCEND_HOME}")
message(STATUS "TORCH_NPU_PATH: ${TORCH_NPU_PATH}")
message(STATUS "CUSTOM_OP_PATH: ${CUSTOM_OP_PATH}")

# 包含目录
include_directories(
    ${ASCEND_HOME}/include
    ${ASCEND_HOME}/include/aclnn
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_PATH}/include
    ${TORCH_NPU_PATH}/include/third_party/acl/inc
    ${CUSTOM_OP_PATH}/include
)

# 链接目录
link_directories(
    ${ASCEND_HOME}/lib64
    ${TORCH_NPU_PATH}/lib
    ${CUSTOM_OP_PATH}/lib
)

# 创建模块
pybind11_add_module(optimized_transducer_ascend_ops pybind_wrapper.cpp)

# 链接库
target_link_libraries(optimized_transducer_ascend_ops PRIVATE
    ${TORCH_LIBRARIES}
    torch_npu
    ascendcl
    nnopbase
    opapi
    cust_opapi
)

# 获取 PyTorch ABI 设置
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
    OUTPUT_VARIABLE TORCH_CXX11_ABI
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
message(STATUS "TORCH_CXX11_ABI: ${TORCH_CXX11_ABI}")

target_compile_options(optimized_transducer_ascend_ops PRIVATE
    -D_GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}
)

# RPATH 设置
set_target_properties(optimized_transducer_ascend_ops PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "${ASCEND_HOME}/lib64;${TORCH_NPU_PATH}/lib;${CUSTOM_OP_PATH}/lib"
)