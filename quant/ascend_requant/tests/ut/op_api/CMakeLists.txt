# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# =============================================================================
# ascend_requant_package/tests/ut/op_api/CMakeLists.txt
# =============================================================================
#
# ROLE: CMake build configuration for the AscendRequant ACLNN integration test.
#   This test exercises the full ACLNN two-phase API path:
#   aclnnAscendRequantGetWorkspaceSize → aclnnAscendRequant on a real device.
#   It validates both scalar-scale and broadcast-vector-scale patterns.
#
#   The test links against:
#   - ascendcl: ACL runtime library for device management and memory transfer
#   - nnopbase: Neural network operator base library
#   - opapi: CANN operator API framework (aclnn common layer)
#   - cust_opapi: AscendRequant's own operator API library (from the vendor package)
#
# OPERATOR NAME VARIANTS:
#   PascalCase   : AscendRequant   — vendor package name (used in include/link paths)
#   snake_case   : ascend_requant  — project name, filename
#   UPPER_SNAKE  : ASCEND_REQUANT  — (not used directly)
#
# NAME REPLACEMENT RULES (to create FooBar test):
#   test_aclnn_ascend_requant → test_aclnn_foo_bar   (project name)
#   test_aclnn → test_aclnn                         (executable name, or rename)
#   AscendRequant → FooBar                           (in vendor paths)
#   ascend_requant → foo_bar                         (file references)
#   cust_opapi → keep (standard library name from CMakeLists.txt)
#
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(test_aclnn_ascend_requant VERSION 1.0.0 LANGUAGES CXX)

# Use C++17 as required by CANN headers and APIs
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN SDK 路径：-DCANN_HOME > $ASCEND_HOME_PATH > $ASCEND_TOOLKIT_HOME > 报错
if(NOT DEFINED CANN_HOME)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(CANN_HOME $ENV{ASCEND_HOME_PATH})
    elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(CANN_HOME $ENV{ASCEND_TOOLKIT_HOME})
    else()
        message(FATAL_ERROR
            "CANN_HOME not set. Pass -DCANN_HOME=<cann>, or source <CANN>/set_env.sh"
        )
    endif()
endif()

# Include directories:
#   x86_64-linux/include     — CANN architecture-specific headers (acl, aclnn)
#   x86_64-linux/include/aclnnop — ACLNN operator headers
#   include                  — CANN common headers
#   opp/vendors/AscendRequant/op_api/include — AscendRequant vendor operator API headers
#     This is where the installed vendor package puts its headers after build.sh runs.
#     To create FooBar: change AscendRequant → FooBar.
include_directories(
    ${CANN_HOME}/x86_64-linux/include
    ${CANN_HOME}/x86_64-linux/include/aclnnop
    ${CANN_HOME}/include
    ${CANN_HOME}/opp/vendors/AscendRequant/op_api/include
)

# Link directories:
#   lib64                              — CANN common libraries
#   opp/vendors/AscendRequant/op_api/lib — AscendRequant vendor operator libraries
#     This is where the installed vendor package puts its .so files after build.sh runs.
#     To create FooBar: change AscendRequant → FooBar.
link_directories(
    ${CANN_HOME}/lib64
    ${CANN_HOME}/opp/vendors/AscendRequant/op_api/lib
)

# Build the test executable from the test source file.
# Target renamed test_aclnn -> test_aclnn_ascend_requant to follow the
# ops-nn naming convention (test_aclnn_<op>).
add_executable(test_aclnn_ascend_requant test_aclnn_ascend_requant.cpp)

# Link libraries:
#   cust_opapi — Custom operator API library (AscendRequant's ACLNN implementation)
#               MUST be loaded FIRST (before opapi) so the custom ACLNN symbols
#               (aclnnAscendRequant / aclnnAscendRequantGetWorkspaceSize) are resolved
#               from this vendor package's libcust_opapi.so rather than any built-in.
#               -Wl,--no-as-needed forces a direct DT_NEEDED entry so ldd always
#               reports libcust_opapi.so pointing at the installed vendor lib dir.
#   ascendcl   — ACL (Ascend Computing Language) runtime library
#               Provides aclInit, aclrtMalloc, aclrtMemcpy, etc.
#   nnopbase   — Neural network operator base library
#               Provides base utilities used by ACLNN ops.
#   opapi      — Operator API framework library
#               Provides aclnnStatus, CommonOpExecutorRun, etc.
target_link_libraries(test_aclnn_ascend_requant
    -Wl,--no-as-needed
    cust_opapi
    -Wl,--as-needed
    ascendcl
    nnopbase
    opapi
)
