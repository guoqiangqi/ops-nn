# CMake lowest version requirement
cmake_minimum_required(VERSION 3.5.1)

# Project information
project(acl_execute_smooth_l1_loss)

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

# Prefer environment-provided custom opp path (e.g. installed vendor package) and fallback to generator argument
if (DEFINED ENV{ASCEND_CUSTOM_OPP_PATH})
    set(CUST_PKG_PATH $ENV{ASCEND_CUSTOM_OPP_PATH})
    message(STATUS "env ASCEND_CUSTOM_OPP_PATH: ${CUST_PKG_PATH}")
else ()
    set(CUST_PKG_PATH "/usr/local/Ascend/cann-9.0.0-beta.1/opp/vendors/custom_nn/op_api")
    message(STATUS "set default CUST_PKG_PATH: ${CUST_PKG_PATH}")
endif()
if (EXISTS ${CUST_PKG_PATH}/lib)
    set(CMAKE_BUILD_RPATH "${CUST_PKG_PATH}/lib")
    set(CMAKE_INSTALL_RPATH "${CUST_PKG_PATH}/lib")
endif()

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
    add_executable(execute_smooth_l1_loss_op
        aclnn_smooth_l1_loss.cpp
    )

    # Link necessary libraries to the executable
    target_link_libraries(execute_smooth_l1_loss_op
    ascendcl
    acl_op_compiler
    nnopbase
    stdc++
    cust_opapi
)
    

    # This command is useful if you want 'make install' to do something.
    # In our simple case, it just copies the executable to the build directory.
    install(TARGETS execute_smooth_l1_loss_op DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
    