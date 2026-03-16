cmake_minimum_required(VERSION 3.14)
# 设置工程名
project(ACLNN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_EXAMPLE)

# 设置C++编译标准
add_compile_options(-std=c++11)

# 设置编译输出目录为当前目录下的bin文件夹
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")    

# 设置调试和发布模式的编译选项
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

# 获取LD_LIBRARY_PATH环境变量
if(NOT DEFINED ENV{LD_LIBRARY_PATH})
   message(FATAL_ERROR "LD_LIBRARY_PATH environment variable is not set")
endif()
set(LD_LIB_PATH "$ENV{LD_LIBRARY_PATH}")

# 分割路径列表并找到包含/vendors/的路径（仅自定义算子需要）  
string(REPLACE ":" ";" LD_LIB_LIST "${LD_LIB_PATH}")
set(TARGET_PATH "")
foreach(path ${LD_LIB_LIST})
   # 匹配包含/vendors/的路径（不区分位置）
   if(path MATCHES "/vendors/")
       set(TARGET_PATH "${path}")
       break()
   endif()
endforeach()
if(NOT TARGET_PATH)
   message(FATAL_ERROR "未在LD_LIBRARY_PATH中找到包含/vendors/的路径")
endif()

# ASCEND_PATH（CANN软件包目录，请根据实际路径修改）
if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")      
   set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
   set(ASCEND_PATH "/usr/local/Ascend/cann-8.5.0-beta.1")
endif()

# 设置自定义算子库路径
set(CUSTOM_OP_LIB_DIR "${ASCEND_PATH}/opp/vendors/sigmoid_cross_entropy_with_logits_nn/op_api/lib")

# 检查自定义算子库是否存在
if(NOT EXISTS "${CUSTOM_OP_LIB_DIR}/libcust_opapi.so")
    message(WARNING "libcust_opapi.so not found at ${CUSTOM_OP_LIB_DIR}")
    # 尝试查找其他可能的库名
    file(GLOB CUSTOM_OP_LIBS "${CUSTOM_OP_LIB_DIR}/*.so")
    if(CUSTOM_OP_LIBS)
        message(STATUS "Found custom op libs: ${CUSTOM_OP_LIBS}")
    endif()
endif()

# 添加可执行文件（请替换为实际算子可执行文件），指定算子调用的*.cpp文件
add_executable(test_aclnn_sigmoid_cross_entropy_with_logits              
test_aclnn_sigmoid_cross_entropy_with_logits.cpp)         

# 设置头文件路径
set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
   ${INCLUDE_BASE_DIR}
   ${ASCEND_PATH}/opp/vendors/sigmoid_cross_entropy_with_logits_nn/op_api/include        # 仅自定义算子需要
)

# 链接所需的动态库
target_link_libraries(test_aclnn_sigmoid_cross_entropy_with_logits PRIVATE
   ${ASCEND_PATH}/lib64/libascendcl.so
   ${ASCEND_PATH}/lib64/libnnopbase.so
   ${CUSTOM_OP_LIB_DIR}/libcust_opapi.so   # 仅自定义算子需要
)

# 设置运行时库路径（RPATH），这是关键！
set_target_properties(test_aclnn_sigmoid_cross_entropy_with_logits PROPERTIES
    INSTALL_RPATH "${CUSTOM_OP_LIB_DIR}:${ASCEND_PATH}/lib64"
    BUILD_WITH_INSTALL_RPATH TRUE
    SKIP_BUILD_RPATH FALSE
)

# 或者使用target_link_options添加rpath
target_link_options(test_aclnn_sigmoid_cross_entropy_with_logits PRIVATE
    "-Wl,-rpath,${CUSTOM_OP_LIB_DIR}"
    "-Wl,-rpath,${ASCEND_PATH}/lib64"
)

# 安装目标文件到bin目录  
install(TARGETS test_aclnn_sigmoid_cross_entropy_with_logits DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})