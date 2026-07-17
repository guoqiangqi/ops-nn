/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_soft_shrink_grad_tiling.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "soft_shrink_grad_tiling.h"
#include "../../../op_kernel/soft_shrink_grad_tiling_data.h"
#include "../../../op_kernel/soft_shrink_grad_tiling_key.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

class SoftShrinkGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "SoftShrinkGradTiling SetUp" << endl; }

    static void TearDownTestCase() { cout << "SoftShrinkGradTiling TearDown" << endl; }
};

TEST_F(SoftShrinkGradTiling, ascend910b_test_tiling_fp16)
{
    optiling::SoftshrinkGradCompileInfo compileInfo;
    gert::StorageShape gradShape = {{256}, {256}};
    gert::StorageShape xShape = {{256}, {256}};
    gert::StorageShape yShape = {{256}, {256}};
    std::vector<gert::TilingContextPara::TensorDescription> inputs({
        {gradShape, ge::DT_FLOAT16, ge::FORMAT_ND},
        {xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
    });
    std::vector<gert::TilingContextPara::TensorDescription> outputs({
        {yShape, ge::DT_FLOAT16, ge::FORMAT_ND},
    });
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.push_back(gert::TilingContextPara::OpAttr("lambd", Ops::NN::AnyValue::CreateFrom<float>(0.5f)));
    gert::TilingContextPara tilingContextPara("SoftShrinkGrad", inputs, outputs, attrs, &compileInfo);
    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(ret);
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<int64_t>(SOFTSHRINKGRAD_TPL_SCH_MODE_0));
}

TEST_F(SoftShrinkGradTiling, ascend910b_test_tiling_fp32)
{
    optiling::SoftshrinkGradCompileInfo compileInfo;
    gert::StorageShape gradShape = {{512}, {512}};
    gert::StorageShape xShape = {{512}, {512}};
    gert::StorageShape yShape = {{512}, {512}};
    std::vector<gert::TilingContextPara::TensorDescription> inputs({
        {gradShape, ge::DT_FLOAT, ge::FORMAT_ND},
        {xShape, ge::DT_FLOAT, ge::FORMAT_ND},
    });
    std::vector<gert::TilingContextPara::TensorDescription> outputs({
        {yShape, ge::DT_FLOAT, ge::FORMAT_ND},
    });
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.push_back(gert::TilingContextPara::OpAttr("lambd", Ops::NN::AnyValue::CreateFrom<float>(0.5f)));
    gert::TilingContextPara tilingContextPara("SoftShrinkGrad", inputs, outputs, attrs, &compileInfo);
    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(ret);
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<int64_t>(SOFTSHRINKGRAD_TPL_SCH_MODE_1));
}
