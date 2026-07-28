cmake_minimum_required(VERSION 3.16)

set(SOURCES
    test_sigmoid_custom.cpp
)

add_executable(test_sigmoid_custom ${SOURCES})
target_include_directories(test_sigmoid_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../..
)
target_link_libraries(test_sigmoid_custom PRIVATE
    ascendcl
    nn_opapi
    m
    dl
)
