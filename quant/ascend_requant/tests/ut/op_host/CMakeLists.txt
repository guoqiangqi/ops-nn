# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# =============================================================================
# ascend_requant/tests/ut/op_host/CMakeLists.txt
# =============================================================================
#
# ROLE: Project declaration for the AscendRequant host-side tiling UT
#   directory. The actual unified tiling UT
#   (test_ascend_requant_tiling.cpp, target ascend_requant_tiling_ut) is built
#   by the top-level CMakeLists.txt STEP 7 via same-source compilation
#   (#include "ascend_requant_tiling_arch35.cpp" directly, with
#   -DASCEND_REQUANT_TILING_UT to exclude the CANN registry registration).
#   That single build path is tied to the `binary` target so `make binary
#   package` (invoked by build.sh) produces the UT binary at
#   ${CMAKE_BINARY_DIR}/ascend_requant_tiling_ut.
#
#   This file exists so the directory is recognizable as a CMake sub-project
#   and so the ops-nn `tests/ut/op_host/` layout convention is preserved.
#   It intentionally does NOT declare an additional executable target — that
#   would duplicate the top-level build path (forbidden by the
#   "single build path" constraint).
#
# To run the UT:
#   cd <package_root> && ./build.sh && ./build/ascend_requant_tiling_ut
#   or: cd tests/ut/op_host && bash run.sh
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(test_ascend_requant_tiling LANGUAGES CXX)

message(STATUS "tests/ut/op_host: tiling UT is built by the top-level CMakeLists.txt STEP 7")
message(STATUS "  binary: \${CMAKE_BINARY_DIR}/ascend_requant_tiling_ut")
message(STATUS "  source: tests/ut/op_host/test_ascend_requant_tiling.cpp")
