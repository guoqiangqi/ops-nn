cmake_minimum_required(VERSION 3.14)
# 设置工程名
project(ACLNN_EXAMPLE)

# 设置C++编译标准
add_compile_options(-std=c++11)

# 设置编译输出目录为当前目录下的bin文件夹
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")

# 设置调试和发布模式的编译选项
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

# 添加可执行文件，指定算子调用的*.cpp文件
add_executable(test_aclnn_softplus_v2
test_aclnn_softplus_v2.cpp)

# ASCEND_PATH（CANN软件包目录，请根据实际路径修改）
if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

# 查找自定义算子头文件（按头文件名精确匹配，避免多 vendor 目录误选）
find_path(CUSTOM_OP_INCLUDE_DIR
    NAMES aclnn_softplus_v2.h
    PATHS
        ${ASCEND_PATH}/opp/vendors/softplus_v2_custom/op_api/include
        /usr/local/Ascend/opp/vendors/softplus_v2_custom/op_api/include
        $ENV{HOME}/Ascend/opp/vendors/softplus_v2_custom/op_api/include
)

if(NOT CUSTOM_OP_INCLUDE_DIR)
    message(FATAL_ERROR "未找到自定义算子头文件 aclnn_softplus_v2.h，请先安装算子包")
endif()
message(STATUS "自定义算子头文件目录: ${CUSTOM_OP_INCLUDE_DIR}")

# 查找自定义算子库
find_library(CUSTOM_OP_LIBRARY cust_opapi
    PATHS
        ${ASCEND_PATH}/opp/vendors/softplus_v2_custom/op_api/lib
        /usr/local/Ascend/opp/vendors/softplus_v2_custom/op_api/lib
        $ENV{HOME}/Ascend/opp/vendors/softplus_v2_custom/op_api/lib
)

if(NOT CUSTOM_OP_LIBRARY)
    message(FATAL_ERROR "未找到自定义算子库 libcust_opapi.so，请先安装算子包")
endif()

# 设置头文件路径
include_directories(
    ${ASCEND_PATH}/include
    ${CUSTOM_OP_INCLUDE_DIR}
)

# 链接所需的动态库（libopapi 提供 l0op::ViewCopy/Contiguous 等符号）
target_link_libraries(test_aclnn_softplus_v2 PRIVATE
    ${ASCEND_PATH}/lib64/libascendcl.so
    ${ASCEND_PATH}/lib64/libnnopbase.so
    ${ASCEND_PATH}/lib64/libopapi.so
    ${CUSTOM_OP_LIBRARY}
)
get_filename_component(CUSTOM_OP_LIB_DIR ${CUSTOM_OP_LIBRARY} DIRECTORY)
target_link_options(test_aclnn_softplus_v2 PRIVATE
    "-Wl,-rpath,${CUSTOM_OP_LIB_DIR}"
)

# 安装目标文件到bin目录
install(TARGETS test_aclnn_softplus_v2 DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
