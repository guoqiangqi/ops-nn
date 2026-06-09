/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file test_lamb_apply_weight_assign_tiling.cpp
 * \brief LambApplyWeightAssign Tiling UT 骨架（5-in / 1-out，arch35 / ascend950）
 *
 * 覆盖矩阵（基本 10 用例，与 dev-addenda §6 UT 验收清单对齐）：
 *   1.  BERT-large 典型 4D fp32（mapped 4）
 *   2.  BERT-large 典型 4D fp16（mapped 4）
 *   3.  RANK=2 → mapped 4（fp32）
 *   4.  RANK=5 → mapped 8（fp32）
 *   5.  RANK=8 → mapped 8（fp32）
 *   6.  全 1 轴 squeeze: (1,4,1,6) → effective (4,6) → mapped 4
 *   7.  3 路 scalar broadcast（wNorm/gNorm/inputLr=(1,)，update/inputParam=(4,5,6,7)）
 *   8.  小 shape 单核（fp32）
 *   9.  大 shape 多核 tail（fp32）
 *  10.  失败 — dtype 不支持（DT_BF16，Phase 1 §1.1.4 冻结禁用 bf16）
 *
 * 注：Workspace expected = 16MB（与 op_host/arch35/...cpp::kLambWaWorkspaceBytes 一致，trap-023）
 *
 * Input 顺序（与 OpDef / apt.cpp 一致；trap-019 Input(0)=wNorm）：
 *   wNorm / gNorm / inputLr (3 路 scalar)
 *   update / inputParam   (2 路 F 主张量)
 */

#include "../../../../op_host/arch35/lamb_apply_weight_assign_tiling_arch35.h"

#include <gtest/gtest.h>
#include <iostream>

#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

using namespace std;
using namespace ge;

namespace {

inline gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    return gert::StorageShape(dims, dims);
}

using TensorDesc = gert::TilingContextPara::TensorDescription;

constexpr int kInputNum  = 5;
constexpr int kOutputNum = 1;

// 16 MB workspace（trap-023 兜底，与 op_host/arch35/lamb_apply_weight_assign_tiling_arch35.cpp
// kLambWaWorkspaceBytes 一致）
constexpr size_t kExpectWorkspaceBytes = 16ULL * 1024 * 1024;

// 构造 5 路 input + 1 路 output 的 TilingContextPara（同 shape 同 dtype 简化版）
inline gert::TilingContextPara MakeUniformCase(
    const std::vector<int64_t>& dims,
    ge::DataType                dtype,
    optiling::LambApplyWeightAssignCompileInfo* compileInfo)
{
    std::vector<TensorDesc> ins;
    ins.reserve(kInputNum);
    for (int i = 0; i < kInputNum; ++i) {
        ins.emplace_back(MakeStorageShape(dims), dtype, ge::FORMAT_ND);
    }
    std::vector<TensorDesc> outs;
    outs.reserve(kOutputNum);
    for (int j = 0; j < kOutputNum; ++j) {
        outs.emplace_back(MakeStorageShape(dims), dtype, ge::FORMAT_ND);
    }
    return gert::TilingContextPara("LambApplyWeightAssign", ins, outs, compileInfo);
}

constexpr uint64_t TILING_KEY_RANK4 = 4ULL;  // GET_TPL_TILING_KEY(RANK=4)
constexpr uint64_t TILING_KEY_RANK8 = 8ULL;  // GET_TPL_TILING_KEY(RANK=8)

}  // namespace

class LambApplyWeightAssignTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "LambApplyWeightAssignTilingTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "LambApplyWeightAssignTilingTest TearDown" << std::endl;
    }
};

// ============================================================
// Case 1: BERT-large 典型 4D fp32（mapped 4）
// ============================================================
TEST_F(LambApplyWeightAssignTilingTest, test_bertlarge_4d_fp32)
{
    optiling::LambApplyWeightAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 3, 1024, 4096}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4,
                    std::vector<size_t>{kExpectWorkspaceBytes});
}

// ============================================================
// Case 2: BERT-large 典型 4D fp16（mapped 4）
// ============================================================
TEST_F(LambApplyWeightAssignTilingTest, test_bertlarge_4d_fp16)
{
    optiling::LambApplyWeightAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 3, 1024, 4096}, ge::DT_FLOAT16, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4,
                    std::vector<size_t>{kExpectWorkspaceBytes});
}

// ============================================================
// Case 3: RANK=2 → mapped 4（fp32）
// ============================================================
TEST_F(LambApplyWeightAssignTilingTest, test_rank2_mapped_to_4_fp32)
{
    optiling::LambApplyWeightAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({64, 1024}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4,
                    std::vector<size_t>{kExpectWorkspaceBytes});
}

// ============================================================
// Case 4: RANK=5 → mapped 8（fp32）
// ============================================================
TEST_F(LambApplyWeightAssignTilingTest, test_rank5_mapped_to_8_fp32)
{
    optiling::LambApplyWeightAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 3, 4, 5, 6}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK8,
                    std::vector<size_t>{kExpectWorkspaceBytes});
}

// ============================================================
// Case 5: RANK=8 高维全量（fp32）
// ============================================================
TEST_F(LambApplyWeightAssignTilingTest, test_rank8_full_fp32)
{
    optiling::LambApplyWeightAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 2, 2, 2, 2, 2, 2, 2}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK8,
                    std::vector<size_t>{kExpectWorkspaceBytes});
}

// ============================================================
// Case 6: 全 1 轴 squeeze: (1,4,1,6) → effective (4,6) → mapped 4
// ============================================================
TEST_F(LambApplyWeightAssignTilingTest, test_all_one_squeeze_fp32)
{
    optiling::LambApplyWeightAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({1, 4, 1, 6}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4,
                    std::vector<size_t>{kExpectWorkspaceBytes});
}

// ============================================================
// Case 7: 3 路 scalar broadcast（wNorm/gNorm/inputLr=(1,)，update/inputParam=(4,5,6,7)）
//   按 OpDef 顺序：wNorm, gNorm, inputLr, update, inputParam
// ============================================================
TEST_F(LambApplyWeightAssignTilingTest, test_scalar_broadcast_fp32)
{
    optiling::LambApplyWeightAssignCompileInfo compileInfo = {24, 262144};
    std::vector<TensorDesc> ins;
    // 3 路 scalar（wNorm/gNorm/inputLr）
    for (int i = 0; i < 3; ++i) {
        ins.emplace_back(MakeStorageShape({1}), ge::DT_FLOAT, ge::FORMAT_ND);
    }
    // 2 路 F 主张量（update/inputParam）
    for (int i = 0; i < 2; ++i) {
        ins.emplace_back(MakeStorageShape({4, 5, 6, 7}), ge::DT_FLOAT, ge::FORMAT_ND);
    }
    std::vector<TensorDesc> outs;
    outs.emplace_back(MakeStorageShape({4, 5, 6, 7}), ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara para("LambApplyWeightAssign", ins, outs, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4,
                    std::vector<size_t>{kExpectWorkspaceBytes});
}

// ============================================================
// Case 8: 小 shape 单核（fp32）
// ============================================================
TEST_F(LambApplyWeightAssignTilingTest, test_single_core_fp32)
{
    optiling::LambApplyWeightAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 3}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4,
                    std::vector<size_t>{kExpectWorkspaceBytes});
}

// ============================================================
// Case 9: 大 shape 多核 tail（fp32）
//   (97, 65536), inner=65536 > 31424（fp32 safe）→ 切 inner 轴
//   a_o = ceil(65536/31424) = 3, outer_prod=97, total_tiles=291
//   291 / 24 = 12 余 3 → cores_tail = 3
// ============================================================
TEST_F(LambApplyWeightAssignTilingTest, test_multicore_tail_fp32)
{
    optiling::LambApplyWeightAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({97, 65536}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4,
                    std::vector<size_t>{kExpectWorkspaceBytes});
}

// ============================================================
// Case 10: 失败 — dtype 不支持（DT_BF16，Phase 1 §1.1.4 冻结禁用 bf16）
//   失败路径下 workspace 不被设置，期望 empty workspace
// ============================================================
TEST_F(LambApplyWeightAssignTilingTest, test_fail_unsupported_dtype_bf16)
{
    optiling::LambApplyWeightAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 3}, ge::DT_BF16, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED, 0, std::vector<size_t>{0});
}
