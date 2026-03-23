cmake_minimum_required(VERSION 3.14)

project(ACLNN_EXAMPLE)

add_compile_options(-std=c++11)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")    

set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

add_executable(test_aclnn_rms_norm_dynamic_mx_quant              
test_aclnn_rms_norm_dynamic_mx_quant.cpp)         

if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")      
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
    ${INCLUDE_BASE_DIR}
    ${ASCEND_PATH}/x86_64-linux/include
)

target_link_libraries(test_aclnn_rms_norm_dynamic_mx_quant PRIVATE             
    ${ASCEND_PATH}/lib64/libascendcl.so
    ${ASCEND_PATH}/lib64/libnnopbase.so
    ${ASCEND_PATH}/lib64/libopapi_nn.so
)

install(TARGETS test_aclnn_rms_norm_dynamic_mx_quant DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
