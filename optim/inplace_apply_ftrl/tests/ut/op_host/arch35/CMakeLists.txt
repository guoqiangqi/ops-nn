# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# Tiling UT (arch35): independent compilation, no CANN faker framework dependency
add_executable(test_inplace_apply_ftrl_tiling test_inplace_apply_ftrl_tiling.cpp)
target_compile_features(test_inplace_apply_ftrl_tiling PRIVATE cxx_std_17)
target_compile_options(test_inplace_apply_ftrl_tiling PRIVATE -Wall -Wextra)
add_test(NAME test_inplace_apply_ftrl_tiling COMMAND test_inplace_apply_ftrl_tiling)
