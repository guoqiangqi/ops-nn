cmake_minimum_required(VERSION 3.14)
project(median_op)

file(GLOB SRC_FILES "*.cpp")
add_library(median STATIC ${SRC_FILES})

target_include_directories(median PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/common
)