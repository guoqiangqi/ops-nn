cmake_minimum_required(VERSION 3.16)
# ops-nn discovers nested CMake files. Build this test adapter only standalone.
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    return()
endif()
project(chunk_loss_grad_pytorch LANGUAGES CXX)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
execute_process(COMMAND ${Python3_EXECUTABLE} -c
    "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(Torch REQUIRED HINTS ${TORCH_PREFIX})
execute_process(COMMAND ${Python3_EXECUTABLE} -c
    "import pathlib, torch_npu; print(pathlib.Path(torch_npu.__file__).parent)"
    OUTPUT_VARIABLE NPU_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
add_library(chunk_loss_grad_torch SHARED chunk_loss_grad.cpp)
target_compile_features(chunk_loss_grad_torch PRIVATE cxx_std_20)
target_compile_options(chunk_loss_grad_torch PRIVATE ${TORCH_CXX_FLAGS} -O2)
target_include_directories(chunk_loss_grad_torch PRIVATE ${TORCH_INCLUDE_DIRS}
    ${NPU_ROOT}/include ${NPU_ROOT}/include/third_party/acl/inc
    $ENV{ASCEND_HOME_PATH}/include ${Python3_INCLUDE_DIRS})
target_link_libraries(chunk_loss_grad_torch PRIVATE ${TORCH_LIBRARIES}
    ${NPU_ROOT}/lib/libtorch_npu.so Python3::Python dl)
