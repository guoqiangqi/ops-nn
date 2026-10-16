cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(kernel_samples LANGUAGES ASC CXX)

add_executable(sigmoid_test
    sigmoid_custom.asc
)
target_compile_options(sigmoid_test PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)
target_link_libraries(sigmoid_test m)