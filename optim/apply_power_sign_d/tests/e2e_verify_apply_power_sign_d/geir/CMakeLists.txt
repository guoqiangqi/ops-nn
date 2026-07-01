cmake_minimum_required(VERSION 3.14)

project(GE_IR_E2E_VERIFY)

if(NOT "$ENV{ASCEND_OPP_PATH}" STREQUAL "")
    get_filename_component(ASCEND_PATH $ENV{ASCEND_OPP_PATH} DIRECTORY)
elseif(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")

file(GLOB files CONFIGURE_DEPENDS
     test_geir_apply_power_sign_d_d.cpp
)

add_executable(test_geir_apply_power_sign_d ${files})

find_library(ACL_LIBRARY ascendcl
    PATHS
        ${ASCEND_PATH}/lib64
        ${ASCEND_PATH}/aarch64-linux/lib64
)
find_library(NNOPBASE_LIBRARY nnopbase
    PATHS
        ${ASCEND_PATH}/lib64
        ${ASCEND_PATH}/aarch64-linux/lib64
)
find_library(CUST_OPAPI_LIBRARY cust_opapi
    PATHS
        ${ASCEND_PATH}/opp/vendors/custom_nn/op_api/lib
        ${ASCEND_PATH}/vendors/custom_nn/op_api/lib
)

if(NOT ACL_LIBRARY)
    message(FATAL_ERROR "未找到 libascendcl.so，请检查 CANN 安装")
endif()
if(NOT CUST_OPAPI_LIBRARY)
    message(FATAL_ERROR "未找到 libcust_opapi.so，请确认自定义算子包已安装")
endif()

target_link_libraries(test_geir_apply_power_sign_d PRIVATE
     ${ACL_LIBRARY}
     ${NNOPBASE_LIBRARY}
     ${CUST_OPAPI_LIBRARY}
)

target_include_directories(test_geir_apply_power_sign_d PRIVATE
     ${ASCEND_PATH}/include
     ${ASCEND_PATH}/opp/vendors/custom_nn/op_api/include
     ${ASCEND_PATH}/vendors/custom_nn/op_api/include
     ${CMAKE_CURRENT_SOURCE_DIR}
)
