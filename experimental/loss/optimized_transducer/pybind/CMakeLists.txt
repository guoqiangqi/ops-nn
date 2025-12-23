cmake_minimum_required(VERSION 3.18)
project(optimized_transducer_ascend_ops)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# 设置默认构建类型
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Release/Debug)" FORCE)
endif()

#================================
# Ascend 环境配置
#================================
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME "$ENV{ASCEND_HOME_PATH}" CACHE PATH "Ascend installation path" FORCE)
else()
    set(ASCEND_HOME "/usr/local/Ascend/latest" CACHE PATH "Ascend installation path")
endif()

message(STATUS "ASCEND_HOME = ${ASCEND_HOME}")

# 使用 Ascend 自带 bisheng 编译器以规避 GCC 版本限制
set(BISHENG "${ASCEND_HOME}/compiler/ccec_compiler/bin/bisheng")
if(EXISTS "${BISHENG}")
    set(CMAKE_C_COMPILER   ${BISHENG})
    set(CMAKE_CXX_COMPILER ${BISHENG})
endif()

# Python 配置
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
message(STATUS "Python3_EXECUTABLE   = ${Python3_EXECUTABLE}")

# Torch 配置
execute_process(
    COMMAND python3 -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(Torch_DIR "${TORCH_CMAKE_PATH}/Torch")
find_package(Torch REQUIRED)
message(STATUS "Torch_DIR       = ${TORCH_DIR}")

# Torch-NPU 配置
execute_process(
    COMMAND python3 -c "import torch_npu, os; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_VARIABLE TORCH_NPU_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(TORCH_NPU_INCLUDE_PATH "${TORCH_NPU_PATH}/include")
set(TORCH_NPU_LIB_PATH     "${TORCH_NPU_PATH}/lib")

message(STATUS "TORCH_NPU_PATH         = ${TORCH_NPU_PATH}")
message(STATUS "TORCH_NPU_INCLUDE_DIR  = ${TORCH_NPU_INCLUDE_PATH}")
message(STATUS "TORCH_NPU_LIB_DIR      = ${TORCH_NPU_LIB_PATH}")

# 包含目录
set(INCLUDE_DIRS
    ${Python3_INCLUDE_DIRS}
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_PATH}
    ${ASCEND_HOME}/include
    ${ASCEND_HOME}/include/aclnn
    ${ASCEND_HOME}/opp/vendors/custom_nn/op_api/include
    ${ASCEND_HOME}/opp/vendors/custom_nn/op_api/include/aclnnop
)

# 链接目录
set(LINK_DIRS
    ${TORCH_NPU_LIB_PATH}
    ${ASCEND_HOME}/lib64
    ${ASCEND_HOME}/opp/vendors/custom_nn/op_api/lib
)

# 链接库
set(LINK_LIBS
    ${TORCH_LIBRARIES}
    torch_npu
    ${ASCEND_HOME}/lib64/libascendcl.so
    ${ASCEND_HOME}/lib64/libnnopbase.so
    ${ASCEND_HOME}/lib64/libopapi.so
    cust_opapi
)

# 编译选项
set(COMPILE_OPTIONS
    ${TORCH_CXX_FLAGS}
    -O2
    -fdiagnostics-color=always
    -w
)

# 获取 Python 模块后缀
execute_process(
    COMMAND python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')"
    OUTPUT_VARIABLE PYTHON_MODULE_SUFFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
message(STATUS "Python module suffix: ${PYTHON_MODULE_SUFFIX}")

# 创建共享库
add_library(optimized_transducer_ascend_ops SHARED pybind_wrapper.cpp)

set_target_properties(optimized_transducer_ascend_ops PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    PREFIX ""
    SUFFIX "${PYTHON_MODULE_SUFFIX}"
    OUTPUT_NAME "optimized_transducer_ascend_ops"
)

# 定义 TORCH_EXTENSION_NAME (pybind11 需要)
target_compile_definitions(optimized_transducer_ascend_ops PRIVATE
    TORCH_EXTENSION_NAME=optimized_transducer_ascend_ops
)

target_compile_options(optimized_transducer_ascend_ops PRIVATE ${COMPILE_OPTIONS})
target_include_directories(optimized_transducer_ascend_ops PRIVATE ${INCLUDE_DIRS})
target_link_directories(optimized_transducer_ascend_ops PRIVATE ${LINK_DIRS})
target_link_libraries(optimized_transducer_ascend_ops PRIVATE ${LINK_LIBS})

# RPATH 设置
set_target_properties(optimized_transducer_ascend_ops PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "${ASCEND_HOME}/lib64;${TORCH_NPU_LIB_PATH}"
)

