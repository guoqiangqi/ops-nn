cmake_minimum_required(VERSION 3.14)
# 设置工程名
project(ACLNN_SOFTSIGN_GRAD_EXAMPLE)

# 设置C++编译标准
add_compile_options(-std=c++11)

# 设置编译输出目录为当前目录下的bin文件夹
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "./bin")

# 设置调试和发布模式的编译选项
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

# 添加可执行文件
add_executable(test_aclnn_softsign_grad
    test_aclnn_softsign_grad.cpp)

# ASCEND_PATH（CANN软件包目录，请根据实际路径修改）
if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()
message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")

# 使用项目本地 op_api 目录下的头文件（提供 aclnnSoftsignBackward 接口声明）
# 注意：installed vendor package 中的 aclnn_softsign_grad.h 是由算子包编译工具自动生成的，
# 导出的符号是 aclnnSoftsignGrad（与 Op 名称一致），但实际 libcust_opapi.so 中
# 还包含我们自定义的 aclnnSoftsignBackward 符号（见 op_api/aclnn_softsign_grad.cpp）。
# 因此这里优先使用项目本地头文件，通过项目定义的接口名直接调用。
set(CUSTOM_OP_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../op_api")
if(NOT EXISTS "${CUSTOM_OP_INCLUDE_DIR}/aclnn_softsign_grad.h")
    message(FATAL_ERROR "未找到项目本地头文件 ${CUSTOM_OP_INCLUDE_DIR}/aclnn_softsign_grad.h")
endif()
message(STATUS "自定义算子头文件目录: ${CUSTOM_OP_INCLUDE_DIR}")

# 查找自定义算子库
find_library(CUSTOM_OP_LIBRARY cust_opapi
    PATHS
        ${ASCEND_PATH}/opp/vendors/softsign_grad_custom/op_api/lib
        /usr/local/Ascend/opp/vendors/softsign_grad_custom/op_api/lib
        $ENV{HOME}/Ascend/opp/vendors/softsign_grad_custom/op_api/lib
)

if(NOT CUSTOM_OP_LIBRARY)
    message(FATAL_ERROR "未找到自定义算子库 libcust_opapi.so，请先安装算子包")
endif()
message(STATUS "自定义算子库: ${CUSTOM_OP_LIBRARY}")

# 设置头文件路径
include_directories(
    ${ASCEND_PATH}/include
    ${CUSTOM_OP_INCLUDE_DIR}
)

# 链接所需的动态库
target_link_libraries(test_aclnn_softsign_grad PRIVATE
    ${ASCEND_PATH}/lib64/libascendcl.so
    ${ASCEND_PATH}/lib64/libnnopbase.so
    ${ASCEND_PATH}/lib64/libopapi.so
    ${CUSTOM_OP_LIBRARY}
)
get_filename_component(CUSTOM_OP_LIB_DIR ${CUSTOM_OP_LIBRARY} DIRECTORY)
target_link_options(test_aclnn_softsign_grad PRIVATE
    "-Wl,-rpath,${CUSTOM_OP_LIB_DIR}"
)

# 安装目标文件到bin目录
install(TARGETS test_aclnn_softsign_grad DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
