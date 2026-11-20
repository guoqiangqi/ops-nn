cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(spike_gemm LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)
set(ASC_INC "$ENV{ASCEND_HOME_PATH}/x86_64-linux/asc/include")
set(HLAPI_INC "$ENV{ASCEND_HOME_PATH}/x86_64-linux/ascendc/include/highlevel_api")
add_executable(spike_gemm op_host/spike_gemm.asc)
target_include_directories(spike_gemm PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASC_INC}
    ${HLAPI_INC}
)
target_link_libraries(spike_gemm PRIVATE
    tiling_api register platform unified_dlog dl m graph_base ascendcl
)
target_compile_options(spike_gemm PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
