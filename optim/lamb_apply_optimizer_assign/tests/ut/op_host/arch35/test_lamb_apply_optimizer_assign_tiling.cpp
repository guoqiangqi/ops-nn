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
 * \file test_lamb_apply_optimizer_assign_tiling.cpp
 * \brief LambApplyOptimizerAssign Tiling UT 骨架（12-in / 3-out，arch35 / ascend950）
 *
 * 覆盖矩阵（10 用例 ≥ 10 要求）：
 *   1.  BERT-large 典型 4D fp32（mapped 4）
 *   2.  BERT-large 典型 4D fp16（mapped 4）
 *   3.  RANK=2 → mapped 4（fp32）
 *   4.  RANK=5 → mapped 8（fp32）
 *   5.  RANK=8 → mapped 8（fp32）
 *   6.  全 1 轴 squeeze: (1,4,1,6) → effective (4,6) → mapped 4
 *   7.  8 路 scalar broadcast (主 4 路 (4,5,6,7) + scalar (1,))
 *   8.  小 shape 单核（fp32）
 *   9.  大 shape 多核 tail（fp32）
 *  10.  失败 — dtype 不支持（DT_BF16）
 */

#include "../../../../op_host/arch35/lamb_apply_optimizer_assign_tiling_arch35.h"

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

constexpr int kInputNum  = 12;
constexpr int kOutputNum = 3;

// 构造 12 路 input + 3 路 output 的 TilingContextPara（同 shape 同 dtype 简化版）
inline gert::TilingContextPara MakeUniformCase(
    const std::vector<int64_t>& dims,
    ge::DataType                dtype,
    optiling::LambApplyOptimizerAssignCompileInfo* compileInfo)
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
    return gert::TilingContextPara("LambApplyOptimizerAssign", ins, outs, compileInfo);
}

constexpr uint64_t TILING_KEY_RANK4 = 4ULL;  // GET_TPL_TILING_KEY(RANK=4)
constexpr uint64_t TILING_KEY_RANK8 = 8ULL;  // GET_TPL_TILING_KEY(RANK=8)

}  // namespace

class LambApplyOptimizerAssignTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "LambApplyOptimizerAssignTilingTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "LambApplyOptimizerAssignTilingTest TearDown" << std::endl;
    }
};

// ============================================================
// Case 1: BERT-large 典型 4D fp32（mapped 4）
//   bert-large hidden=1024, 典型权重 shape (1024, 4096)
// ============================================================
TEST_F(LambApplyOptimizerAssignTilingTest, test_bertlarge_4d_fp32)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 3, 1024, 4096}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4, std::vector<size_t>{0});
}

// ============================================================
// Case 2: BERT-large 典型 4D fp16（mapped 4）
// ============================================================
TEST_F(LambApplyOptimizerAssignTilingTest, test_bertlarge_4d_fp16)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 3, 1024, 4096}, ge::DT_FLOAT16, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4, std::vector<size_t>{0});
}

// ============================================================
// Case 3: RANK=2 → mapped 4（fp32）
// ============================================================
TEST_F(LambApplyOptimizerAssignTilingTest, test_rank2_mapped_to_4_fp32)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({64, 1024}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4, std::vector<size_t>{0});
}

// ============================================================
// Case 4: RANK=5 → mapped 8（fp32）
// ============================================================
TEST_F(LambApplyOptimizerAssignTilingTest, test_rank5_mapped_to_8_fp32)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 3, 4, 5, 6}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK8, std::vector<size_t>{0});
}

// ============================================================
// Case 5: RANK=8 高维全量（fp32）
// ============================================================
TEST_F(LambApplyOptimizerAssignTilingTest, test_rank8_full_fp32)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 2, 2, 2, 2, 2, 2, 2}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK8, std::vector<size_t>{0});
}

// ============================================================
// Case 6: 全 1 轴 squeeze: (1,4,1,6) → effective (4,6) → mapped 4
// ============================================================
TEST_F(LambApplyOptimizerAssignTilingTest, test_all_one_squeeze_fp32)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({1, 4, 1, 6}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4, std::vector<size_t>{0});
}

// ============================================================
// Case 7: 8 路 scalar broadcast
//   主 4 路 (grad, inputv, inputm, input_param) shape=(4,5,6,7)
//   后 8 路 (beta_1, one_minus_beta_1, beta_2, one_minus_beta_2,
//             epsilon, steps, do_use_weight, weight_decay_rate) shape=(1,)
//   3 路 output 与主张量同 shape (4,5,6,7)
// ============================================================
TEST_F(LambApplyOptimizerAssignTilingTest, test_scalar_broadcast_fp32)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo = {24, 262144};
    std::vector<TensorDesc> ins;
    for (int i = 0; i < 4; ++i) {  // 主张量 4 路
        ins.emplace_back(MakeStorageShape({4, 5, 6, 7}), ge::DT_FLOAT, ge::FORMAT_ND);
    }
    for (int i = 4; i < 12; ++i) {  // 8 路 scalar
        ins.emplace_back(MakeStorageShape({1}), ge::DT_FLOAT, ge::FORMAT_ND);
    }
    std::vector<TensorDesc> outs;
    for (int j = 0; j < kOutputNum; ++j) {
        outs.emplace_back(MakeStorageShape({4, 5, 6, 7}), ge::DT_FLOAT, ge::FORMAT_ND);
    }
    gert::TilingContextPara para("LambApplyOptimizerAssign", ins, outs, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4, std::vector<size_t>{0});
}

// ============================================================
// Case 8: 小 shape 单核（fp32）
// ============================================================
TEST_F(LambApplyOptimizerAssignTilingTest, test_single_core_fp32)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 3}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4, std::vector<size_t>{0});
}

// ============================================================
// Case 9: 大 shape 多核 tail（fp32）
//   (97, 16384), inner=16384 > 15680（fp32 safe）→ 切 inner 轴
//   a_o = ceil(16384 / 15680) = 2, outer_prod=97, total_tiles=194
//   194 / 24 = 8 余 2 → cores_tail = 2
// ============================================================
TEST_F(LambApplyOptimizerAssignTilingTest, test_multicore_tail_fp32)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({97, 16384}, ge::DT_FLOAT, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_RANK4, std::vector<size_t>{0});
}

// ============================================================
// Case 10: 失败 — dtype 不支持（DT_BF16，Phase 1 §1.1.4 冻结禁用 bf16）
// ============================================================
TEST_F(LambApplyOptimizerAssignTilingTest, test_fail_unsupported_dtype_bf16)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo = {24, 262144};
    auto para = MakeUniformCase({2, 3}, ge::DT_BF16, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED, 0, std::vector<size_t>{0});
}
