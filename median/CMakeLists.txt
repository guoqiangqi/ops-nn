cmake_minimum_required(VERSION 3.14)
project(median)

add_library(median
    median_api.cpp
    median_host.cpp
    median_kernel.cpp
)

target_include_directories(median PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})