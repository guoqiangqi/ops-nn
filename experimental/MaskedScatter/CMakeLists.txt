# MaskedScatter 算子项目构建配置

cmake_minimum_required(VERSION 3.18)
project(MaskedScatterOp)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN SDK 路径配置
set(CANN_ROOT "/usr/local/Ascend/ascend-toolkit/latest")
set(ACC_PATH "${CANN_ROOT}/acc")

# 查找 CANN 库
find_path(ACL_INCLUDE_DIRS "acl/acl.h" PATHS ${CANN_ROOT})
find_library(ACL_LIB "acl" PATHS ${CANN_ROOT}/lib64)

# 包含目录
include_directories(${ACL_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 编译选项
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fPIC -O3 -march=armv8.2-a+fp16+dotprod")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -O3 -march=armv8.2-a+fp16+dotprod")

# ==================== 核函数编译 ====================
# 使用 CANN TBE 编译器

# 核函数源文件
set(KERNEL_SOURCES
    masked_scatter_kernel.cc
    masked_scatter_kernel_v2.cc
)

# Tiling 源文件
set(TILING_SOURCES
    masked_scatter_tiling.cpp
)

# 算子实现
set(OP_SOURCES
    masked_scatter_op_impl.cpp
)

# 测试源文件
set(TEST_SOURCES
    masked_scatter_test.cpp
)

# 创建算子库
add_library(MaskedScatterOp SHARED
    ${KERNEL_SOURCES}
    ${TILING_SOURCES}
    ${OP_SOURCES}
)

# 链接 CANN 库
target_link_libraries(MaskedScatterOp
    ${ACL_LIB}
    ascendop
    opapi
    ge_generator
)

# 设置输出目录
set_target_properties(MaskedScatterOp PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    PREFIX ""
)

# ==================== 测试程序 ====================
add_executable(masked_scatter_test_run
    masked_scatter_test.cpp
)

target_link_libraries(masked_scatter_test_run
    MaskedScatterOp
    gtest
    pthread
)

# ==================== Python API 绑定 ====================
# 使用 pybind11 构建 Python 接口

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

add_subdirectory(pybind11)

pybind11_add_module(masked_scatter_pybind masked_scatter_python.cpp)

target_link_libraries(masked_scatter_pybind PRIVATE MaskedScatterOp)

# ==================== 安装目标 ====================
install(TARGETS MaskedScatterOp
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES masked_scatter.json
    DESTINATION etc/opInfo
)

# ==================== 编译说明 ====================
# 
# 1. 整包编译（推荐）：
#    bash build.sh
#
# 2. 分步编译：
#    mkdir build && cd build
#    cmake ..
#    make -j$(nproc)
#
# 3. 注意事项：
#    - 确保 CANN 已正确安装
#    - 需要配置 ASCEND_TOOLKIT_HOME 环境变量
#    - TBE 编译需要 python3 和 numpy
#
