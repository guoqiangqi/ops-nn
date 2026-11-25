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
 * \file test_dynamic_gru_v2_hidden_v2_tiling.cpp
 * \brief DynamicGRUV2HiddenV2 tiling UT（TilingContextPara + ExecuteTestCase 框架）。
 *        覆盖：FP32 定长含/不含 bias 与 init_h、REDIRECTIONAL、变长（int32）、rzh 门序，
 *        以及 attr / shape 契约负例（BIDIRECTIONAL / cell_depth≠1 / weight 形状非法 / gate_order 非法）。
 *
 *        注意：可选输入缺省时，inputs 中不放置占位 TensorDescription，
 *        仅通过 inputInstanceNum 中对应槽位的 0 表达「未实例化」（与 ComputeNodeInfo 语义一致）。
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "op_host/dynamic_gru_v2_hidden_v2_tiling.h"

namespace {
// Ascend910_93（arch22）平台常量：AIC 24 / AIV 48 核，UB 192KB
constexpr uint64_t UT_CORE_NUM = 48;
constexpr uint64_t UT_UB_SIZE = 196608;
constexpr uint64_t UT_TILING_DATA_SIZE = 4096;
// 系统 workspace（GetLibApiWorkSpaceSize）预留 16MB
const std::vector<size_t> kWs = {16ULL * 1024 * 1024};

using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

std::vector<OpAttr> MakeAttrs(const std::string& direction = "UNIDIRECTIONAL", int64_t cellDepth = 1,
                              double keepProb = 1.0, double cellClip = -1.0, int64_t numProj = 0,
                              bool timeMajor = true, const std::string& activation = "tanh",
                              const std::string& gateOrder = "zrh", bool resetAfter = true, bool isTraining = true)
{
    return {
        {"direction", Ops::NN::AnyValue::CreateFrom<std::string>(direction)},
        {"cell_depth", Ops::NN::AnyValue::CreateFrom<int64_t>(cellDepth)},
        {"keep_prob", Ops::NN::AnyValue::CreateFrom<float>(static_cast<float>(keepProb))},
        {"cell_clip", Ops::NN::AnyValue::CreateFrom<float>(static_cast<float>(cellClip))},
        {"num_proj", Ops::NN::AnyValue::CreateFrom<int64_t>(numProj)},
        {"time_major", Ops::NN::AnyValue::CreateFrom<bool>(timeMajor)},
        {"activation", Ops::NN::AnyValue::CreateFrom<std::string>(activation)},
        {"gate_order", Ops::NN::AnyValue::CreateFrom<std::string>(gateOrder)},
        {"reset_after", Ops::NN::AnyValue::CreateFrom<bool>(resetAfter)},
        {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(isTraining)},
    };
}

std::vector<TensorDesc> MakeOutputs(int64_t T, int64_t B, int64_t H)
{
    std::vector<TensorDesc> outputs;
    for (int i = 0; i < 6; ++i) {
        outputs.push_back({{{T, B, H}, {T, B, H}}, ge::DT_FLOAT, ge::FORMAT_ND});
    }
    return outputs;
}

// 构造在位输入：xw(必选) / w(必选) / bias(可选) / seq(可选) / initH(可选)。
// 缺省的可选输入不放入 inputs，仅在其槽位置 0。
struct CaseInputs {
    std::vector<TensorDesc> descs;
    std::vector<uint32_t> instanceNum;
};

CaseInputs BuildInputs(int64_t T, int64_t B, int64_t H, bool hasBias, bool hasSeq, bool hasInit, int64_t weightN = -1)
{
    const int64_t n = weightN < 0 ? 3 * H : weightN;
    CaseInputs in;
    in.descs.push_back({{{T, B, 3 * H}, {T, B, 3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND});
    in.descs.push_back({{{H, n}, {H, n}}, ge::DT_FLOAT, ge::FORMAT_ND});
    in.instanceNum = {1, 1, 0, 0, 0};
    if (hasBias) {
        in.descs.push_back({{{3 * H}, {3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND});
        in.instanceNum[2] = 1;
    }
    if (hasSeq) {
        in.descs.push_back({{{B}, {B}}, ge::DT_INT32, ge::FORMAT_ND});
        in.instanceNum[3] = 1;
    }
    if (hasInit) {
        in.descs.push_back({{{1, B, H}, {1, B, H}}, ge::DT_FLOAT, ge::FORMAT_ND});
        in.instanceNum[4] = 1;
    }
    return in;
}

void RunTiling(const CaseInputs& in, const std::vector<TensorDesc>& outputs, const std::vector<OpAttr>& attrs,
               ge::graphStatus expect, uint64_t expectKey, bool checkWs)
{
    optiling::DynamicGruV2HiddenV2CompileInfo compileInfo;
    gert::TilingContextPara para("DynamicGruV2HiddenV2", in.descs, outputs, attrs, in.instanceNum,
                                 {1, 1, 1, 1, 1, 1}, &compileInfo, UT_CORE_NUM, UT_UB_SIZE, UT_TILING_DATA_SIZE);
    if (checkWs) {
        ExecuteTestCase(para, expect, expectKey, EMPTY_EXPECT_TILING_DATA, kWs);
    } else {
        ExecuteTestCase(para, expect, expectKey, EMPTY_EXPECT_TILING_DATA);
    }
}
} // namespace

class DynamicGruV2HiddenV2Tiling : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// 正例 1：FP32，含 bias + init_h
TEST_F(DynamicGruV2HiddenV2Tiling, fp32_bias_init_h)
{
    const int64_t T = 4, B = 2, H = 8;
    RunTiling(BuildInputs(T, B, H, true, false, true), MakeOutputs(T, B, H), MakeAttrs(), ge::GRAPH_SUCCESS, 0, true);
}

// 正例 2：FP32，不含任何可选输入
TEST_F(DynamicGruV2HiddenV2Tiling, fp32_no_optional)
{
    const int64_t T = 4, B = 2, H = 8;
    RunTiling(BuildInputs(T, B, H, false, false, false), MakeOutputs(T, B, H), MakeAttrs(), ge::GRAPH_SUCCESS, 0,
              true);
}

// 正例 3：REDIRECTIONAL 方向
TEST_F(DynamicGruV2HiddenV2Tiling, fp32_reversed)
{
    const int64_t T = 4, B = 2, H = 8;
    RunTiling(BuildInputs(T, B, H, true, false, true), MakeOutputs(T, B, H), MakeAttrs("REDIRECTIONAL"),
              ge::GRAPH_SUCCESS, 0, true);
}

// 正例 4：gate_order = rzh
TEST_F(DynamicGruV2HiddenV2Tiling, fp32_rzh_gate_order)
{
    const int64_t T = 4, B = 2, H = 8;
    RunTiling(BuildInputs(T, B, H, true, false, false), MakeOutputs(T, B, H),
              MakeAttrs("UNIDIRECTIONAL", 1, 1.0, -1.0, 0, true, "tanh", "rzh"), ge::GRAPH_SUCCESS, 0, true);
}

// 正例 5：变长（int32 长度表）
TEST_F(DynamicGruV2HiddenV2Tiling, fp32_variable_length)
{
    const int64_t T = 4, B = 2, H = 8;
    RunTiling(BuildInputs(T, B, H, true, true, false), MakeOutputs(T, B, H), MakeAttrs(), ge::GRAPH_SUCCESS, 0, true);
}

// 负例 1：direction = BIDIRECTIONAL（不支持，需拆分调用）
TEST_F(DynamicGruV2HiddenV2Tiling, negative_bidirectional)
{
    const int64_t T = 4, B = 2, H = 8;
    RunTiling(BuildInputs(T, B, H, false, false, false), MakeOutputs(T, B, H), MakeAttrs("BIDIRECTIONAL"),
              ge::GRAPH_FAILED, 0, false);
}

// 负例 2：cell_depth != 1
TEST_F(DynamicGruV2HiddenV2Tiling, negative_cell_depth)
{
    const int64_t T = 4, B = 2, H = 8;
    RunTiling(BuildInputs(T, B, H, false, false, false), MakeOutputs(T, B, H),
              MakeAttrs("UNIDIRECTIONAL", 2), ge::GRAPH_FAILED, 0, false);
}

// 负例 3：weight_hidden shape 非 [H, 3H]
TEST_F(DynamicGruV2HiddenV2Tiling, negative_weight_shape)
{
    const int64_t T = 4, B = 2, H = 8;
    RunTiling(BuildInputs(T, B, H, false, false, false, 2 * H), MakeOutputs(T, B, H), MakeAttrs(), ge::GRAPH_FAILED, 0,
              false);
}

// 负例 4：gate_order 非法取值
TEST_F(DynamicGruV2HiddenV2Tiling, negative_gate_order)
{
    const int64_t T = 4, B = 2, H = 8;
    RunTiling(BuildInputs(T, B, H, false, false, false), MakeOutputs(T, B, H),
              MakeAttrs("UNIDIRECTIONAL", 1, 1.0, -1.0, 0, true, "tanh", "rz"), ge::GRAPH_FAILED, 0, false);
}

// 正例 6：FLOAT16 逐元素掩码 seq_length（与计算 dtype 无关）
TEST_F(DynamicGruV2HiddenV2Tiling, fp32_with_fp16_mask)
{
    const int64_t T = 4, B = 2, H = 8;
    CaseInputs in;
    in.descs = {
        {{{T, B, 3 * H}, {T, B, 3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{H, 3 * H}, {H, 3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{3 * H}, {3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{T, B, H}, {T, B, H}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{1, B, H}, {1, B, H}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    in.instanceNum = {1, 1, 1, 1, 1};
    RunTiling(in, MakeOutputs(T, B, H), MakeAttrs(), ge::GRAPH_SUCCESS, 0, true);
}

// 负例 5：seq_length dtype 非法（INT64）
TEST_F(DynamicGruV2HiddenV2Tiling, negative_seq_dtype)
{
    const int64_t T = 4, B = 2, H = 8;
    CaseInputs in;
    in.descs = {
        {{{T, B, 3 * H}, {T, B, 3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{H, 3 * H}, {H, 3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{B}, {B}}, ge::DT_INT64, ge::FORMAT_ND},
    };
    in.instanceNum = {1, 1, 0, 1, 0};
    RunTiling(in, MakeOutputs(T, B, H), MakeAttrs(), ge::GRAPH_FAILED, 0, false);
}

// 负例 6：FLOAT16 掩码形状不是 (T, B, H)
TEST_F(DynamicGruV2HiddenV2Tiling, negative_mask_shape)
{
    const int64_t T = 4, B = 2, H = 8;
    CaseInputs in;
    in.descs = {
        {{{T, B, 3 * H}, {T, B, 3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{H, 3 * H}, {H, 3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{T, B, H + 1}, {T, B, H + 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    in.instanceNum = {1, 1, 0, 1, 0};
    RunTiling(in, MakeOutputs(T, B, H), MakeAttrs(), ge::GRAPH_FAILED, 0, false);
}

// 负例 7：bias_hidden 元素数不是 3H
TEST_F(DynamicGruV2HiddenV2Tiling, negative_bias_shape)
{
    const int64_t T = 4, B = 2, H = 8;
    CaseInputs in;
    in.descs = {
        {{{T, B, 3 * H}, {T, B, 3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{H, 3 * H}, {H, 3 * H}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{3 * H + 1}, {3 * H + 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    in.instanceNum = {1, 1, 1, 0, 0};
    RunTiling(in, MakeOutputs(T, B, H), MakeAttrs(), ge::GRAPH_FAILED, 0, false);
}
