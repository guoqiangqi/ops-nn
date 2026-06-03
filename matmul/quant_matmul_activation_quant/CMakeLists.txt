cmake_minimum_required(VERSION 3.16)
project(qbmm_gelu_quant_fusion)

add_subdirectory(op_kernel)
add_subdirectory(op_host)

install(DIRECTORY op_kernel/ DESTINATION ${CMAKE_INSTALL_PREFIX}/op_kernel)
install(DIRECTORY op_host/ DESTINATION ${CMAKE_INSTALL_PREFIX}/op_host)
install(DIRECTORY examples/ DESTINATION ${CMAKE_INSTALL_PREFIX}/examples)