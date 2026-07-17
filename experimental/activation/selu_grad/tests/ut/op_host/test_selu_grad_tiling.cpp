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
 * \file test_selu_grad_tiling.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "selu_grad_tiling.h"
#include "../../../op_kernel/selu_grad_tiling_data.h"
#include "../../../op_kernel/selu_grad_tiling_key.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

class SeluGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "SeluGradTiling SetUp" << endl; }

    static void TearDownTestCase() { cout << "SeluGradTiling TearDown" << endl; }
};

TEST_F(SeluGradTiling, ascend910b_test_tiling_fp16)
{
    optiling::SeluGradCompileInfo compileInfo;
    gert::StorageShape gradShape = {{256}, {256}};
    gert::StorageShape outShape = {{256}, {256}};
    gert::StorageShape yShape = {{256}, {256}};
    std::vector<gert::TilingContextPara::TensorDescription> inputs({
        {gradShape, ge::DT_FLOAT16, ge::FORMAT_ND},
        {outShape, ge::DT_FLOAT16, ge::FORMAT_ND},
    });
    std::vector<gert::TilingContextPara::TensorDescription> outputs({
        {yShape, ge::DT_FLOAT16, ge::FORMAT_ND},
    });
    gert::TilingContextPara tilingContextPara("SeluGrad", inputs, outputs, &compileInfo);
    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(ret);
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<int64_t>(SELUGRAD_TPL_SCH_MODE_0));
}

TEST_F(SeluGradTiling, ascend910b_test_tiling_fp32)
{
    optiling::SeluGradCompileInfo compileInfo;
    gert::StorageShape gradShape = {{512}, {512}};
    gert::StorageShape outShape = {{512}, {512}};
    gert::StorageShape yShape = {{512}, {512}};
    std::vector<gert::TilingContextPara::TensorDescription> inputs({
        {gradShape, ge::DT_FLOAT, ge::FORMAT_ND},
        {outShape, ge::DT_FLOAT, ge::FORMAT_ND},
    });
    std::vector<gert::TilingContextPara::TensorDescription> outputs({
        {yShape, ge::DT_FLOAT, ge::FORMAT_ND},
    });
    gert::TilingContextPara tilingContextPara("SeluGrad", inputs, outputs, &compileInfo);
    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(ret);
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<int64_t>(SELUGRAD_TPL_SCH_MODE_1));
}
