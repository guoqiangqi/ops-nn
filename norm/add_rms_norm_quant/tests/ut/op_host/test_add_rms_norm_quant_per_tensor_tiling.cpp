/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <string>
#include <vector>
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "../../../op_host/add_rms_norm_quant_tiling.h"

struct PerTensorQuantShapeCase {
    bool v2;
    std::vector<int64_t> gamma, scale, zeroPoint;
    bool hasZeroPoint, secondScale, secondZeroPoint, div;
    bool valid, perTensor;
};

class AddRmsNormQuantPerTensorTiling : public testing::TestWithParam<PerTensorQuantShapeCase> {};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

TEST_P(AddRmsNormQuantPerTensorTiling, ValidatesScalarDomainAndSerializesMode)
{
    const auto c = GetParam();
    std::vector<int64_t> xShape{2};
    xShape.insert(xShape.end(), c.gamma.begin(), c.gamma.end());
    auto x = MakeStorageShape(xShape);
    auto gamma = MakeStorageShape(c.gamma);
    auto scale = MakeStorageShape(c.scale);
    auto zeroPoint = MakeStorageShape(c.zeroPoint);
    gert::StorageShape dummy({1}, {1});
    optiling::AddRmsNormQuantCompileInfo compileInfo{};
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    auto data = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    ASSERT_NE(data, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    gert::TilingContextFaker faker;
    faker.SetOpType(c.v2 ? "AddRmsNormQuantV2" : "AddRmsNormQuant")
        .NodeIoNum(8, c.v2 ? 4 : 3)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&x, &x, &gamma, &scale, c.secondScale ? &scale : nullptr, c.hasZeroPoint ? &zeroPoint : nullptr,
                      c.secondZeroPoint ? &zeroPoint : nullptr, nullptr})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compileInfo)
        .PlatformInfo(&platform)
        .TilingData(data.get())
        .Workspace(workspace);
    if (c.v2) {
        faker.OutputShapes({&x, &dummy, &x, &x})
            .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                        {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                        {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(c.div)},
                        {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                        {"output_res", Ops::NN::AnyValue::CreateFrom<bool>(false)}});
    } else {
        faker.OutputShapes({&x, &dummy, &x})
            .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                        {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                        {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(c.div)},
                        {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}});
    }
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    optiling::AddRmsNormQuantRegbaseTiling tiling(context);
    tiling.CheckOptionalInput();
    EXPECT_EQ(
        tiling.CheckQuantParamShapes(&gamma, &scale, c.secondScale ? &scale : nullptr,
                                     c.hasZeroPoint ? &zeroPoint : nullptr, c.secondZeroPoint ? &zeroPoint : nullptr),
        c.valid);
    EXPECT_EQ(tiling.tilingParams.perTensorQuant, c.perTensor);
    if (c.valid) {
        tiling.SetTilingData();
        EXPECT_EQ(tiling.tilingData.get_perTensorQuant(), c.perTensor ? 1U : 0U);
        EXPECT_EQ(tiling.GetTilingKey(), 1040U);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, AddRmsNormQuantPerTensorTiling,
    testing::Values(PerTensorQuantShapeCase{true, {64}, {1}, {1}, true, false, false, true, true, true},
                    PerTensorQuantShapeCase{true, {1, 64}, {1}, {1}, true, false, false, true, true, true},
                    PerTensorQuantShapeCase{true, {4, 128}, {1}, {1}, true, false, false, true, true, true},
                    PerTensorQuantShapeCase{true, {64}, {64}, {64}, true, false, false, true, true, false},
                    PerTensorQuantShapeCase{true, {64}, {1}, {64}, true, false, false, true, false, false},
                    PerTensorQuantShapeCase{true, {64}, {64}, {1}, true, false, false, true, false, false},
                    PerTensorQuantShapeCase{true, {64}, {1}, {1}, false, false, false, true, false, false},
                    PerTensorQuantShapeCase{true, {64}, {1}, {1}, true, true, false, true, false, false},
                    PerTensorQuantShapeCase{true, {64}, {1}, {1}, true, false, true, true, false, false},
                    PerTensorQuantShapeCase{true, {64}, {1}, {1}, true, false, false, false, false, false},
                    PerTensorQuantShapeCase{false, {64}, {1}, {1}, true, false, false, true, false, false},
                    PerTensorQuantShapeCase{false, {64}, {64}, {64}, true, false, false, true, true, false},
                    PerTensorQuantShapeCase{true, {1}, {1}, {1}, true, false, false, false, true, false},
                    PerTensorQuantShapeCase{
                        true, {4, 128}, {1, 128}, {1, 128}, true, false, false, true, false, false}));
