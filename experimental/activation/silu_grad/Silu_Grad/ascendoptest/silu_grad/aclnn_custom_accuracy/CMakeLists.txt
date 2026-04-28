# CMake lowest version requirement
cmake_minimum_required(VERSION 3.5.1)

# Project information
project(acl_execute_silu_grad)

# Compile options
add_compile_options(-std=c++11 -fstack-protector-all -D_FORTIFY_SOURCE=2 -O2)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-z,relro,-z,now,-z,noexecstack")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "./")

set(INC_PATH $ENV{DDK_PATH})

if (NOT DEFINED ENV{DDK_PATH})
    set(INC_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    message(STATUS "set default INC_PATH: ${INC_PATH}")
else ()
    message(STATUS "env INC_PATH: ${INC_PATH}")
endif()

set(LIB_PATH $ENV{NPU_HOST_LIB})

# Dynamic libraries in the stub directory can only be used for compilation
if (NOT DEFINED ENV{NPU_HOST_LIB})
    set(LIB_PATH "/usr/local/Ascend/ascend-toolkit/latest/acllib/lib64/stub/")
    set(LIB_PATH1 "/usr/local/Ascend/ascend-toolkit/latest/atc/lib64/stub/")
    message(STATUS "set default LIB_PATH: ${LIB_PATH}")
else ()
    message(STATUS "env LIB_PATH: ${LIB_PATH}")
endif()

set(CUST_PKG_PATH "/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/op_api")
message(STATUS "Using custom operator package path: ${CUST_PKG_PATH}")

include_directories(
    ${INC_PATH}/runtime/include
    ${INC_PATH}/atc/include
    ${CUST_PKG_PATH}/include
)

link_directories(
    ${LIB_PATH}
    ${LIB_PATH1}
    ${CUST_PKG_PATH}/lib
)

# Add the executable target
add_executable(execute_silu_grad_op
    aclnn_silu_grad.cpp
)

# Link necessary libraries to the executable
target_link_libraries(execute_silu_grad_op
    ascendcl
    acl_op_compiler
    nnopbase
    stdc++
    cust_opapi
)

# This command is useful if you want 'make install' to do something.
# In our simple case, it just copies the executable to the build directory.
install(TARGETS execute_silu_grad_op DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
