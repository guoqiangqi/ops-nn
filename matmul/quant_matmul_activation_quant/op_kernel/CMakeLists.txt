cmake_minimum_required(VERSION 3.16)

set(OP_NAME qbmm_gelu_quant_fusion)

file(GLOB KERNEL_SRC
    "arch35/*.cpp"
    "arch35/*.h"
)

add_library(${OP_NAME}_kernel STATIC
    ${KERNEL_SRC}
)

target_include_directories(${OP_NAME}_kernel PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/arch35
    ${ASCENDC_API_INCLUDE_DIR}
)

target_compile_options(${OP_NAME}_kernel PRIVATE
    -std=c++17
    -fPIC
    -DNPU_ARCH=3510
)