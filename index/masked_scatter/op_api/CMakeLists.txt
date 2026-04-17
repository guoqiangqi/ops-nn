cmake_minimum_required(VERSION 3.16)
message(STATUS "=== MaskedScatter op_api CMakeLists ===")

# ============================================================================
# Compiler Flags
# ============================================================================
set(API_CXX_FLAGS
    -O3
    -std=c++14
    -fPIC
    -Wall
    -D_GLIBCXX_USE_CXX11_ABI=0
)

# ============================================================================
# Include Paths
# ============================================================================
set(API_INCLUDE_PATHS
    ${CMAKE_SOURCE_DIR}/op_host/include
    ${CANN_HOME}/aarch64-linux/include
    ${CANN_HOME}/aarch64-linux/include/acl
)

# ============================================================================
# ACL Library Paths
# ============================================================================
set(ACL_LIB_DIR "${CANN_HOME}/aarch64-linux/lib64")

# ============================================================================
# Source Files
# ============================================================================
set(API_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/aclnn_masked_scatter.cpp
)

# ============================================================================
# Build shared library (op_api)
# ============================================================================
add_library(masked_scatter_api SHARED ${API_SRCS})

target_include_directories(masked_scatter_api
    PRIVATE ${API_INCLUDE_PATHS}
)

target_compile_options(masked_scatter_api PRIVATE ${API_CXX_FLAGS})

# Link against op_host and CANN ACL
target_link_libraries(masked_scatter_api
    mask_scatter_host
)

# Link CANN ACL libraries (if available)
# Try multiple possible library names: libacl.so, libaclrt.so, libopapi.so
set(ACL_LIB_FOUND FALSE)
foreach(ACL_LIB_NAME acl aclrt opapi)
    if(EXISTS "${ACL_LIB_DIR}/lib${ACL_LIB_NAME}.so")
        target_link_directories(masked_scatter_api PRIVATE ${ACL_LIB_DIR})
        target_link_libraries(masked_scatter_api ${ACL_LIB_NAME})
        message(STATUS "  op_api: linked lib${ACL_LIB_NAME}.so from ${ACL_LIB_DIR}")
        set(ACL_LIB_FOUND TRUE)
        break()
    endif()
endforeach()
if(NOT ACL_LIB_FOUND)
    message(WARNING "  op_api: no ACL library found at ${ACL_LIB_DIR} (acl/aclrt/opapi)")
endif()

set_target_properties(masked_scatter_api PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME "masked_scatter_api"
    PREFIX "lib"
)

# ============================================================================
# Install
# ============================================================================
install(TARGETS masked_scatter_api
    LIBRARY DESTINATION lib/op_api
)

# Install public ACLNN headers
install(FILES
    ${CMAKE_SOURCE_DIR}/op_host/include/aclnnop/aclnn_masked_scatter.h
    DESTINATION include/aclnnop
)

message(STATUS "  op_api: ${API_SRCS}")
message(STATUS "  API_INCLUDE: ${API_INCLUDE_PATHS}")
