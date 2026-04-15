cmake_minimum_required(VERSION 3.16)

message(STATUS "=== MaskedScatter tests CMakeLists ===")

# ============================================================================
# 测试编译选项
# ============================================================================
set(TEST_CXX_FLAGS
    "-O2"
    "-std=c++14"
    "-fPIC"
    "-Wall"
    "-D_GLIBCXX_USE_CXX11_ABI=0"
    "-DDEBUG"
)

set(TEST_INCLUDE_PATHS
    "${CANN_HOME}/aarch64-linux/include"
    "${CANN_HOME}/aarch64-linux/include/graph"
    "${CANN_HOME}/aarch64-linux/include/plugin"
    "${CANN_HOME}/aarch64-linux/include/aclnnop"
    "${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/kernel"
    "${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/inc"
    "${CANN_HOME}/opp/built-in/op_impl/ai_core/ge/inc"
    "${CANN_HOME}/opp/built-in/op_impl/ai_core/ge"
    "${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe"
)

set(TEST_LINK_DIRS
    "${CANN_HOME}/aarch64-linux/lib64"
)

set(TEST_LINK_LIBS
    acl
    ascendc
    graph
)

# ============================================================================
# 综合测试用例
# ============================================================================
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ut/test_masked_scatter_comprehensive.cpp")
    add_executable(test_masked_scatter_comprehensive
        ut/test_masked_scatter_comprehensive.cpp
    )
    target_include_directories(test_masked_scatter_comprehensive PRIVATE ${TEST_INCLUDE_PATHS})
    target_link_directories(test_masked_scatter_comprehensive PRIVATE ${TEST_LINK_DIRS})
    target_link_libraries(test_masked_scatter_comprehensive PRIVATE ${TEST_LINK_LIBS})
    target_compile_options(test_masked_scatter_comprehensive PRIVATE ${TEST_CXX_FLAGS})
    target_compile_definitions(test_masked_scatter_comprehensive PRIVATE ACL_ERROR_PHASE=2)
endif()

# ============================================================================
# 基础测试用例
# ============================================================================
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/masked_scatter_test.cpp")
    add_executable(test_masked_scatter_basic
        masked_scatter_test.cpp
    )
    target_include_directories(test_masked_scatter_basic PRIVATE ${TEST_INCLUDE_PATHS})
    target_link_directories(test_masked_scatter_basic PRIVATE ${TEST_LINK_DIRS})
    target_link_libraries(test_masked_scatter_basic PRIVATE ${TEST_LINK_LIBS})
    target_compile_options(test_masked_scatter_basic PRIVATE ${TEST_CXX_FLAGS})
endif()
