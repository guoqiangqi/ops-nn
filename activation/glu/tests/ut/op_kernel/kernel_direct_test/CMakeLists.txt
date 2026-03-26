cmake_minimum_required(VERSION 3.16)

# Find ASC compiler support
find_package(ASC REQUIRED)

project(glu_kernel_ut LANGUAGES ASC CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN environment
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ASCEND_HOME_PATH environment variable is not set")
endif()

set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
set(ASCEND_TOOLKIT_PATH ${ASCEND_PATH})

# Architecture configuration for Ascend910B (dav-2201)
set(SOC_VERSION "Ascend910B")
set(ARCH_PATTERN "arch32")

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_TOOLKIT_PATH}/include
    ${ASCEND_TOOLKIT_PATH}/include/aclnn
)

# Link directories
link_directories(
    ${ASCEND_TOOLKIT_PATH}/lib64
)

# Add executable
add_executable(glu_kernel_ut glu_kernel_ut.asc)

# Set NPU architecture for Ascend910B
target_compile_options(glu_kernel_ut PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)

# Link libraries
target_link_libraries(glu_kernel_ut
    ascendcl
)

# Set output directory
set_target_properties(glu_kernel_ut PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

message(STATUS "=== GLU Kernel UT Configuration ===")
message(STATUS "SOC Version: ${SOC_VERSION}")
message(STATUS "Architecture: ${ARCH_PATTERN}")
message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")
