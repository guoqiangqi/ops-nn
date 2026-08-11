# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# =============================================================================
# ascend_requant/tests/CMakeLists.txt
# =============================================================================
#
# ROLE: Top-level tests/ project declaration. Follows the ops-nn convention
#   of organizing tests under ut/ (UT) + blackbox/ + whitebox/ + geir/.
#
#   This file does NOT add_subdirectory() into ut/op_api or ut/op_host:
#     * ut/op_api (ACLNN ST) requires the vendor package to be installed
#       first; it is built and run standalone via tests/ut/op_api/run.sh
#       (cmake + make in a local build/ dir, after build.sh installs the
#       vendor libs into $ASCEND_OPP_PATH/vendors/AscendRequant).
#     * ut/op_host (TilingUT) is built by the top-level CMakeLists.txt
#       STEP 7 (target ascend_requant_tiling_ut, tied to `binary`), so
#       `make binary package` already produces it. Adding it here would
#       duplicate the build path.
#
#   If a future vendor package supports in-tree UT builds, uncomment the
#   add_subdirectory() calls below.
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(ascend_requant_tests LANGUAGES CXX)

message(STATUS "tests/: UT/op_api and UT/op_host are built standalone (see run.sh in each).")

# add_subdirectory(ut/op_api)   # requires installed vendor package
# add_subdirectory(ut/op_host)  # built at top-level CMakeLists.txt STEP 7
