cmake_minimum_required(VERSION 3.16)
project(ReluGradV2 VERSION 1.0.0 LANGUAGES CXX)

# ==================== 1. 查找并设置 CANN 路径 ====================
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME}/latest)
    elseif(DEFINED ENV{ASCEND_CUSTOM_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_CUSTOM_PATH})
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

message(STATUS "Using CANN path: ${ASCEND_CANN_PACKAGE_PATH}")

set(ASCEND_INCLUDE_DIR  "${ASCEND_CANN_PACKAGE_PATH}/include")
set(ASCEND_LIB_DIR      "${ASCEND_CANN_PACKAGE_PATH}/lib64")

# ==================== 2. 全局编译选项 ====================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -fPIC -Wall")
# 如果需要在 NPU 上仿真调试，可添加 -D__DEBUG__
add_compile_definitions(ASCEND_CORE_DEVICE)

# ==================== 3. 头文件目录 ====================
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_INCLUDE_DIR}
    ${ASCEND_INCLUDE_DIR}/acl
    ${ASCEND_INCLUDE_DIR}/aclnn
)

# ==================== 4. 链接库目录 ====================
link_directories(${ASCEND_LIB_DIR})

# ==================== 5. 算子核函数编译（生成静态库或直接并入测试） ====================
set(OP_IMPL_SRC
    op_impl/relu_grad_v2.cpp
)

add_library(ReluGradV2_kernel STATIC ${OP_IMPL_SRC})
target_include_directories(ReluGradV2_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# 如果未来需要使用 Tilling 等特性，可以链接额外的库
target_link_libraries(ReluGradV2_kernel PRIVATE ascendcl acl_rt)

# ==================== 6. 编译测试可执行文件 ====================
set(TEST_SRC
    test/test_relu_grad_v2.cpp
)

add_executable(relu_grad_v2_test ${TEST_SRC})
target_link_libraries(relu_grad_v2_test PRIVATE
    ReluGradV2_kernel          # 链接算子核函数静态库
    ascendcl
    acl_rt
    nnopbase                   # 一些基础算子API库
    opapi_math                 # 可选，数学库扩展
)

# 将测试输出目录设置为 build/bin
set_target_properties(relu_grad_v2_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# ==================== 7. 可选：拷贝配置和原型文件到安装包 ====================
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/package")
endif()

install(FILES op_info_cfg/relu_grad_v2.json
        DESTINATION ${CMAKE_INSTALL_PREFIX}/op_info_cfg)
install(FILES op_proto/relu_grad_v2_proto.h
        DESTINATION ${CMAKE_INSTALL_PREFIX}/op_proto)

# ==================== 8. 打印配置总结 ====================
message(STATUS "Build configuration:")
message(STATUS "  CANN path: ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "  Install prefix: ${CMAKE_INSTALL_PREFIX}")