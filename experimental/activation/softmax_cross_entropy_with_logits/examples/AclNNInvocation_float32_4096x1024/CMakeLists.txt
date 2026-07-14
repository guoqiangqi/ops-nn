cmake_minimum_required(VERSION 3.16)
project(softmax_cross_entropy_with_logits_case LANGUAGES CXX)

if(NOT DEFINED ASCEND_HOME_PATH OR ASCEND_HOME_PATH STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
    elseif(DEFINED ENV{ASCEND_INSTALL_PATH} AND NOT "$ENV{ASCEND_INSTALL_PATH}" STREQUAL "")
        set(ASCEND_HOME_PATH "$ENV{ASCEND_INSTALL_PATH}")
    else()
        message(FATAL_ERROR "Set ASCEND_HOME_PATH or ASCEND_INSTALL_PATH to the CANN Toolkit root")
    endif()
endif()

if(ASCEND_HOME_PATH MATCHES "cann-9\.0\.0-beta\.2")
    message(FATAL_ERROR "CANN beta.2 is not supported: ${ASCEND_HOME_PATH}")
endif()

set(ASCEND_ARCH_PATH "${ASCEND_HOME_PATH}/aarch64-linux")
set(ACLNN_HEADER "${ASCEND_ARCH_PATH}/include/aclnnop/aclnn_softmax_cross_entropy_with_logits.h")
if(NOT EXISTS "${ACLNN_HEADER}")
    message(FATAL_ERROR "ACLNN header not found: ${ACLNN_HEADER}")
endif()

foreach(lib_name ascendcl opapi acl_op_compiler nnopbase)
    find_library(${lib_name}_LIBRARY NAMES ${lib_name} PATHS "${ASCEND_ARCH_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
endforeach()

add_executable(execute_test_op main.cpp)
target_compile_features(execute_test_op PRIVATE cxx_std_17)
target_compile_options(execute_test_op PRIVATE -Wall -Wextra -Werror)
target_link_options(execute_test_op PRIVATE -Wl,--no-as-needed)
target_include_directories(execute_test_op PRIVATE "${ASCEND_ARCH_PATH}/include")
target_link_libraries(execute_test_op PRIVATE
    "${ascendcl_LIBRARY}"
    "${opapi_LIBRARY}"
    "${acl_op_compiler_LIBRARY}"
    "${nnopbase_LIBRARY}"
    dl pthread rt)
set_target_properties(execute_test_op PROPERTIES
    BUILD_RPATH "${ASCEND_ARCH_PATH}/lib64"
    INSTALL_RPATH "${ASCEND_ARCH_PATH}/lib64")
