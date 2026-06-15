/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: ClampedSwigluGrad tiling is arch35-specific. The actual tiling test
 * is located at tests/ut/op_host/arch35/test_clamped_swiglu_grad_tiling.cpp
 * This file is a placeholder for the generic (non-arch35) tiling test path.
 */

#include <iostream>
#include <gtest/gtest.h>

class ClampedSwigluGradTilingPlaceholderTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(ClampedSwigluGradTilingPlaceholderTest, placeholder_no_generic_tiling)
{
    std::cout << "ClampedSwigluGrad has no generic (non-arch35) tiling path." << std::endl;
}