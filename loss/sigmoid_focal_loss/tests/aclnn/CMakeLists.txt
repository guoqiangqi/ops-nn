cmake_minimum_required(VERSION 3.16)

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    return()
endif()

project(sigmoid_focal_loss_aclnn_st LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED CANN_HOME)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(CANN_HOME "$ENV{ASCEND_HOME_PATH}")
    elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(CANN_HOME "$ENV{ASCEND_TOOLKIT_HOME}")
    else()
        message(FATAL_ERROR "Set CANN_HOME or source the CANN environment")
    endif()
endif()

if(NOT DEFINED CUSTOM_OP_ROOT)
    message(FATAL_ERROR "Set CUSTOM_OP_ROOT to the isolated package vendor directory")
endif()

find_library(CUST_OPAPI_LIBRARY
    NAMES cust_opapi
    PATHS "${CUSTOM_OP_ROOT}/op_api/lib"
    NO_DEFAULT_PATH
    REQUIRED
)

add_executable(test_aclnn_sigmoid_focal_loss_validation
    test_aclnn_sigmoid_focal_loss_validation.cpp
)
target_compile_options(test_aclnn_sigmoid_focal_loss_validation PRIVATE -Wall -Wextra -Werror)
target_include_directories(test_aclnn_sigmoid_focal_loss_validation PRIVATE
    "${CUSTOM_OP_ROOT}/op_api/include"
    "${CANN_HOME}/include"
    "${CANN_HOME}/x86_64-linux/include"
    "${CANN_HOME}/x86_64-linux/include/aclnnop"
)
target_link_directories(test_aclnn_sigmoid_focal_loss_validation PRIVATE
    "${CANN_HOME}/lib64"
)
target_link_libraries(test_aclnn_sigmoid_focal_loss_validation PRIVATE
    "${CUST_OPAPI_LIBRARY}"
    ascendcl
    nnopbase
    opapi
)
set_target_properties(test_aclnn_sigmoid_focal_loss_validation PROPERTIES
    BUILD_RPATH "${CUSTOM_OP_ROOT}/op_api/lib;${CANN_HOME}/lib64"
)

enable_testing()
add_test(NAME aclnn_schema COMMAND test_aclnn_sigmoid_focal_loss_validation --list)
set_tests_properties(aclnn_schema PROPERTIES
    PASS_REGULAR_EXPRESSION "positive=2 negative=31 api_name=aclnnSigmoidFocalLoss"
)
add_test(NAME aclnn_positive_defaults COMMAND test_aclnn_sigmoid_focal_loss_validation --positive)
add_test(NAME aclnn_negative_validation COMMAND test_aclnn_sigmoid_focal_loss_validation --negative)
