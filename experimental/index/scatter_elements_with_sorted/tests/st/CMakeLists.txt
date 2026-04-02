cmake_minimum_required(VERSION 3.10)
project(aclnn_scatter_elements_with_sorted_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_MOCK "Use mock aclnn for testing without real operator" OFF)

if(USE_MOCK)
    add_definitions(-DUSE_MOCK_ACLNN)
    message(STATUS "Building with MOCK aclnn + CPU golden - full test validation without NPU")
else()
    message(STATUS "Building with REAL aclnn - NPU output vs CPU golden comparison")
endif()

if(NOT USE_MOCK)
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH environment variable is not set!")
    endif()
    if(NOT EXISTS "$ENV{ASCEND_HOME_PATH}")
        message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH directory does not exist!")
    endif()

    set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
    set(ASCENDCL_INCLUDE_DIRS ${CANN_ROOT}/include)
    set(ASCENDCL_LIBRARIES ${CANN_ROOT}/lib64/libascendcl.so)
    set(CANN_INCLUDE_DIRS ${CANN_ROOT}/include)
    set(CANN_LIBRARIES ${CANN_ROOT}/lib64/libopapi.so)

    message(STATUS "CANN_ROOT: ${CANN_ROOT}")
endif()

add_executable(test_aclnn_scatter_elements_with_sorted test_aclnn_scatter_elements_with_sorted.cpp)

if(NOT USE_MOCK)
    find_path(CUSTOM_OP_INCLUDE_DIR
        NAMES aclnn_scatter_elements_with_sorted.h
        PATHS
            ${CANN_ROOT}/opp/vendors/custom_nn/op_api/include
            /usr/local/Ascend/opp/vendors/custom_nn/op_api/include
            $ENV{HOME}/Ascend/opp/vendors/custom_nn/op_api/include
            ${CANN_ROOT}/opp/vendors/scatter_elements_with_sorted_custom/op_api/include
            /usr/local/Ascend/opp/vendors/scatter_elements_with_sorted_custom/op_api/include
            $ENV{HOME}/Ascend/opp/vendors/scatter_elements_with_sorted_custom/op_api/include
    )

    if(CUSTOM_OP_INCLUDE_DIR)
        message(STATUS "Found custom operator include dir: ${CUSTOM_OP_INCLUDE_DIR}")
    else()
        message(FATAL_ERROR "Custom operator include directory not found. Please install the operator first.")
    endif()

    target_include_directories(test_aclnn_scatter_elements_with_sorted PRIVATE
        ${ASCENDCL_INCLUDE_DIRS}
        ${CANN_INCLUDE_DIRS}
        ${CUSTOM_OP_INCLUDE_DIR}
    )

    find_library(CUSTOM_OP_LIBRARY cust_opapi
        PATHS
            ${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib
            /usr/local/Ascend/opp/vendors/custom_nn/op_api/lib
            $ENV{HOME}/Ascend/opp/vendors/custom_nn/op_api/lib
            ${CANN_ROOT}/opp/vendors/scatter_elements_with_sorted_custom/op_api/lib
            /usr/local/Ascend/opp/vendors/scatter_elements_with_sorted_custom/op_api/lib
            $ENV{HOME}/Ascend/opp/vendors/scatter_elements_with_sorted_custom/op_api/lib
    )

    if(NOT CUSTOM_OP_LIBRARY)
        message(WARNING "cust_opapi library not found, using default linkage")
    endif()

    target_link_libraries(test_aclnn_scatter_elements_with_sorted
        ${ASCENDCL_LIBRARIES}
        ${CANN_LIBRARIES}
        ${CANN_ROOT}/lib64/libnnopbase.so
        ${CUSTOM_OP_LIBRARY}
    )
endif()

# Performance comparison: aclnnScatter (built-in) vs ScatterElementsWithSorted (custom)
if(NOT USE_MOCK)
    add_executable(perf_comparison perf_comparison.cpp)
    target_include_directories(perf_comparison PRIVATE
        ${ASCENDCL_INCLUDE_DIRS}
        ${CANN_INCLUDE_DIRS}
        ${CUSTOM_OP_INCLUDE_DIR}
    )
    target_link_libraries(perf_comparison
        ${ASCENDCL_LIBRARIES}
        ${CANN_LIBRARIES}
        ${CANN_ROOT}/lib64/libnnopbase.so
        ${CUSTOM_OP_LIBRARY}
    )
    # 100-case comprehensive performance benchmark
    add_executable(perf_benchmark_100 perf_benchmark_100.cpp)
    target_include_directories(perf_benchmark_100 PRIVATE
        ${ASCENDCL_INCLUDE_DIRS}
        ${CANN_INCLUDE_DIRS}
        ${CUSTOM_OP_INCLUDE_DIR}
    )
    target_link_libraries(perf_benchmark_100
        ${ASCENDCL_LIBRARIES}
        ${CANN_LIBRARIES}
        ${CANN_ROOT}/lib64/libnnopbase.so
        ${CUSTOM_OP_LIBRARY}
    )
endif()

install(TARGETS test_aclnn_scatter_elements_with_sorted DESTINATION bin)
