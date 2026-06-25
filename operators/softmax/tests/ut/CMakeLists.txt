cmake_minimum_required(VERSION 3.16)

# GTest
find_package(GTest REQUIRED)
include_directories(${GTEST_INCLUDE_DIRS})

# 测试源文件
set(TEST_SOURCES
    test_softmax.cpp
)

# 创建测试可执行文件
add_executable(test_softmax ${TEST_SOURCES})

# 链接库
target_link_libraries(test_softmax
    gtest
    gtest_main
    pthread
    ${CMAKE_SOURCE_DIR}/build/lib/libsoftmax_host.a
)

# 包含目录
target_include_directories(test_softmax PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/op_host
    ${CMAKE_SOURCE_DIR}/op_api
)

# 将测试添加到 CTest
add_test(NAME SoftmaxUnitTest COMMAND test_softmax)

# 设置测试环境
set_tests_properties(SoftmaxUnitTest PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_SOURCE_DIR}/build/lib:$ENV{LD_LIBRARY_PATH}"
)
