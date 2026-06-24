cmake_minimum_required(VERSION 3.16)
project(fused_linear_silu_example CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

if(NOT DEFINED ENV{ASCEND_INSTALL_PATH})
    set(ASCEND_INSTALL_PATH "/usr/local/Ascend/cann")
else()
    set(ASCEND_INSTALL_PATH "$ENV{ASCEND_INSTALL_PATH}")
endif()

if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(ASCEND_ARCH "aarch64-linux")
elseif(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "x86_64")
    set(ASCEND_ARCH "x86_64-linux")
else()
    message(FATAL_ERROR "Unsupported host architecture: ${CMAKE_HOST_SYSTEM_PROCESSOR}")
endif()

if(DEFINED ENV{FUSED_LINEAR_SILU_VENDOR_PATH})
    set(CUSTOM_VENDOR_PATH "$ENV{FUSED_LINEAR_SILU_VENDOR_PATH}")
elseif(EXISTS "${ASCEND_INSTALL_PATH}/opp/vendors/custom_nn_nn")
    set(CUSTOM_VENDOR_PATH "${ASCEND_INSTALL_PATH}/opp/vendors/custom_nn_nn")
else()
    set(CUSTOM_VENDOR_PATH "${ASCEND_INSTALL_PATH}/opp/vendors/custom_nn")
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/../inc
    ${ASCEND_INSTALL_PATH}/include
    ${ASCEND_INSTALL_PATH}/${ASCEND_ARCH}/include
    ${CUSTOM_VENDOR_PATH}/op_api/include
)

link_directories(
    ${ASCEND_INSTALL_PATH}/lib64
    ${ASCEND_INSTALL_PATH}/${ASCEND_ARCH}/lib64
    ${ASCEND_INSTALL_PATH}/${ASCEND_ARCH}/devlib
    ${CUSTOM_VENDOR_PATH}/op_api/lib
)

add_executable(execute_fused_linear_silu_op
    main.cpp
    common.cpp
    op_runner.cpp
)

target_link_libraries(execute_fused_linear_silu_op
    nnopbase
    ascendcl
    cust_opapi
)

set_target_properties(execute_fused_linear_silu_op PROPERTIES
    BUILD_RPATH "${ASCEND_INSTALL_PATH}/lib64;${ASCEND_INSTALL_PATH}/${ASCEND_ARCH}/lib64;${CUSTOM_VENDOR_PATH}/op_api/lib"
)
