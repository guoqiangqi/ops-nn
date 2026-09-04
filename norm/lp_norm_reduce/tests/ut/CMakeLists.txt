
# UT 构建入口（结构照抄家族先例 norm/lp_norm_update/tests/ut/CMakeLists.txt）：
# 递归收集带 CMakeLists.txt 的子目录。
#
# 上下文区分：OPHOST_NAME 仅在 ops-nn 构建上下文（build.sh，含 -u / benchmark 模式）
# 中由仓根 cmake/variables.cmake 定义；独立模式（本目录直接 cmake）下由本文件声明
# 顶层工程并开启 ctest，ops-nn 上下文则完全由仓根负责工程声明，此处仅做目录收集。
if(NOT DEFINED OPHOST_NAME)
    cmake_minimum_required(VERSION 3.16)
    project(lp_norm_reduce_ut LANGUAGES CXX)
    enable_testing()
endif()

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()
