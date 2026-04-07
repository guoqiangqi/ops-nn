# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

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
set(CMAKE_CXX_STANDARD 17)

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
if(TARGET_PATH MATCHES "/vendors/([^/]+)")
   set(TARGET_SUBDIR "${CMAKE_MATCH_1}")
else()
   message(FATAL_ERROR "在路径${TARGET_PATH}中未找到/vendors/的直接子目录")
endif()

# 添加可执行文件（请替换为实际算子可执行文件），指定算子调用的*.cpp文件
add_executable(test_aclnn_spmv              
test_aclnn_spmv.cpp)         

# ASCEND_PATH（CANN软件包目录，请根据实际路径修改）
if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")      
   set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
   set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

# 设置头文件路径
set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
   ${INCLUDE_BASE_DIR}
   # ${ASCEND_PATH}/opp/vendors/${TARGET_SUBDIR}/op_api/include        # 仅自定义算子需要
   ${ASCEND_PATH}/opp/vendors/custom_nn/op_api/include
   # ${INCLUDE_BASE_DIR}/aclnn                                   # 仅内置算子需要
)
include_directories(
   ${INCLUDE_BASE_DIR}
)

# 链接所需的动态库
target_link_libraries(test_aclnn_spmv PRIVATE             # 替换实际算子可执行文件
   ${ASCEND_PATH}/lib64/libascendcl.so
   ${ASCEND_PATH}/lib64/libnnopbase.so
   # ${ASCEND_PATH}/opp/vendors/${TARGET_SUBDIR}/op_api/lib/libcust_opapi.so   # 仅自定义算子需要
   ${ASCEND_PATH}/opp/vendors/custom_nn/op_api/lib/libcust_opapi.so
   # ${ASCEND_PATH}/lib64/libopapi_nn.so    # 仅内置算子需要
)

# 安装目标文件到bin目录  
install(TARGETS test_aclnn_spmv DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})


# cmake_minimum_required(VERSION 3.14)
# # 设置工程名
# project(ACLNN_EXAMPLE)

# # 设置C++编译标准
# add_compile_options(-std=c++11)

# # 设置编译输出目录为当前目录下的bin文件夹
# set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")    

# # 设置调试和发布模式的编译选项
# set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
# set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

# # 添加可执行文件（请替换为实际算子可执行文件），指定算子调用的*.cpp文件
# add_executable(test_aclnn_spmv              
# test_aclnn_spmv.cpp)         

# # ASCEND_PATH（CANN软件包目录，请根据实际路径修改）
# if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")      
#     set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
# else()
#     set(ASCEND_PATH "/usr/local/Ascend/cann")
# endif()

# # 获取自定义算子包名称，存在多个自定义算子包时，只会使用其中一个
# set(VENDORS_DIR "${ASCEND_PATH}/opp/vendors")
# file(GLOB CUSTOM_DIRS "${VENDORS_DIR}/*")
# foreach(CUSTOM_DIR ${CUSTOM_DIRS})
#     if(IS_DIRECTORY ${CUSTOM_DIR})
#         set(TARGET_SUBDIR ${CUSTOM_DIR})
#     endif()
# endforeach()

# if(NOT DEFINED TARGET_SUBDIR)
#     message(FATAL_ERROR "在路径${ASCEND_PATH}中未找到自定义算子包") 
# endif()

# # 设置头文件路径
# set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
# include_directories(
#     ${INCLUDE_BASE_DIR}
#     ${TARGET_SUBDIR}/op_api/include    # 仅自定义算子需要
#     # ${INCLUDE_BASE_DIR}/aclnn                                   # 仅内置算子需要
# )
# include_directories(
#     ${INCLUDE_BASE_DIR}
# )

# # 链接所需的动态库
# target_link_libraries(test_aclnn_spmv PRIVATE             # 替换实际算子可执行文件
#     ${ASCEND_PATH}/lib64/libascendcl.so
#     ${ASCEND_PATH}/lib64/libnnopbase.so
#     ${TARGET_SUBDIR}/op_api/lib/libcust_opapi.so   # 仅自定义算子需要
#     # ${ASCEND_PATH}/lib64/libopapi_math.so    # 仅内置算子需要
# )
# target_link_options(test_aclnn_spmv PRIVATE
#     "-Wl,-rpath,${TARGET_SUBDIR}/op_api/lib" # 仅自定义算子需要
# )

# # 安装目标文件到bin目录  
# install(TARGETS test_aclnn_spmv DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})