cmake_minimum_required(VERSION 3.16)
project(scatter_add_tests)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED CANN_HOME)
    set(CANN_HOME $ENV{ASCEND_HOME_PATH})
    if(NOT CANN_HOME)
        set(CANN_HOME "/home/developer/Ascend/cann-8.5.0")
    endif()
endif()

include_directories(
    ${CANN_HOME}/aarch64-linux/include
    ${CANN_HOME}/aarch64-linux/include/exe_graph
    ${CANN_HOME}/pkg_inc/op_common
    ${CANN_HOME}/pkg_inc/base
)

find_package(GTest REQUIRED)

add_executable(test_scatter_add_infershape test_scatter_add_infershape.cpp)
target_link_libraries(test_scatter_add_infershape
    GTest::GTest
    GTest::Main
    opbase_infer_objs
    pthread
)

add_executable(test_scatter_add_tiling test_scatter_add_tiling.cpp)
target_link_libraries(test_scatter_add_tiling
    GTest::GTest
    GTest::Main
    opbase_tiling_objs
    pthread
)
