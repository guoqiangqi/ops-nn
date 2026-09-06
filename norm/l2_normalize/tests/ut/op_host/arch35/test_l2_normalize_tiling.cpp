/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <limits>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/l2_normalize_tiling.h"
#include "../../../../op_kernel/arch35/l2_normalize_tiling_data.h"
#include "../../../../op_kernel/arch35/l2_normalize_tiling_key.h"

using namespace std;
using namespace ge;

class L2NormalizeTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "L2NormalizeTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "L2NormalizeTiling TearDown" << std::endl; }
};

namespace {
constexpr const char* kOpType = "L2Normalize";

uint64_t ExpectedKey(uint64_t schMode) { return GET_TPL_TILING_KEY(schMode); }

// 由维度列表构造 StorageShape（origin 与 storage 一致）。
gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (auto d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

// 构造一次 tiling 调用；tilingKey / tilingData 仅在返回 GRAPH_SUCCESS 时有效。
ge::graphStatus RunTiling(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis, uint64_t& tilingKey,
                          L2NormalizeTilingData& out, ge::DataType xDt = ge::DT_FLOAT, ge::DataType yDt = ge::DT_FLOAT,
                          ge::Format fmt = ge::FORMAT_ND, const std::vector<int64_t>* yShapeOverride = nullptr)
{
    string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                              "Intrinsic_fix_pipe_l0c2out": false,
                              "Intrinsic_data_move_l12ub": true,
                              "Intrinsic_data_move_l0c2ub": true,
                              "Intrinsic_data_move_out2l1_nd2nz": false,
                              "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                              "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                              "CORE_NUM": 64}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::L2NormalizeCompileInfo compile_info;

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    if (op_impl == nullptr || op_impl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = op_impl->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    gert::StorageShape xShape = MakeShape(shape);
    gert::StorageShape yShape = MakeShape(yShapeOverride != nullptr ? *yShapeOverride : shape);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, xDt, fmt, fmt)
                      .NodeOutputTd(0, yDt, fmt, fmt)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(axis)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-4f)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context == nullptr || tiling_context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto ret = tiling_func(tiling_context);
    if (ret == ge::GRAPH_SUCCESS) {
        tilingKey = tiling_context->GetTilingKey();
        auto rawTilingData = tiling_context->GetRawTilingData();
        if (rawTilingData != nullptr && rawTilingData->GetDataSize() >= sizeof(L2NormalizeTilingData)) {
            out = *reinterpret_cast<const L2NormalizeTilingData*>(rawTilingData->GetData());
        }
    }
    return ret;
}

ge::graphStatus RunKey(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis, uint64_t& tilingKey,
                       ge::DataType dt = ge::DT_FLOAT)
{
    L2NormalizeTilingData td;
    return RunTiling(shape, axis, tilingKey, td, dt, dt);
}
} // namespace

TEST_F(L2NormalizeTiling, l2_normalize_tiling_registered)
{
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(op_impl, nullptr);
    ASSERT_NE(op_impl->tiling, nullptr);
    ASSERT_NE(op_impl->tiling_parse, nullptr);
}

// ---------------- 模板选择 ----------------

// 归约轴是最内层且 D<=6144 -> full load
TEST_F(L2NormalizeTiling, tilingkey_full_load)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({32, 512}, {1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_FULL_LOAD));
    EXPECT_EQ(td.outer, 32);
    EXPECT_EQ(td.dimLen, 512);
    EXPECT_EQ(td.inner, 1);
    EXPECT_EQ(td.runNum, 1);
}

// 归约轴是最内层但 D>6144 -> split D
TEST_F(L2NormalizeTiling, tilingkey_split_d)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({4, 8192}, {1}, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_SPLIT_D));
}

// 归约轴之后还有维度 -> strided
TEST_F(L2NormalizeTiling, tilingkey_strided)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({4, 64, 32}, {1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_EQ(td.outer, 4);
    EXPECT_EQ(td.dimLen, 64);
    EXPECT_EQ(td.inner, 32);
    EXPECT_EQ(td.runNum, 1);
    EXPECT_GE(td.colFactor, 1);
    EXPECT_GE(td.dFactor, 1);
}

// axis 为空 -> 不归约，逐元素
TEST_F(L2NormalizeTiling, tilingkey_elementwise)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({32, 512}, {}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_ELEMENTWISE));
    EXPECT_EQ(td.totalNum, 32 * 512);
}

TEST_F(L2NormalizeTiling, elementwise_tiny_tensor_avoids_excess_cores)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({64}, {}, key, td, ge::DT_FLOAT16, ge::DT_FLOAT16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_ELEMENTWISE));
    EXPECT_EQ(td.usedCoreNum, 1);
    EXPECT_EQ(td.blockFactor, 64);
    EXPECT_EQ(td.blockRemainder, 0);
}

TEST_F(L2NormalizeTiling, elementwise_dimension_larger_than_uint32_uses_int64)
{
    constexpr int64_t kLargeDim = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
    uint64_t key = 0;
    L2NormalizeTilingData td;
    ASSERT_EQ(RunTiling({kLargeDim}, {}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_ELEMENTWISE));
    EXPECT_EQ(td.totalNum, kLargeDim);
    EXPECT_EQ(td.usedCoreNum, 64);
    EXPECT_EQ(td.blockFactor, kLargeDim / td.usedCoreNum);
    EXPECT_EQ(td.blockRemainder, kLargeDim % td.usedCoreNum);
}

TEST_F(L2NormalizeTiling, reduced_dimension_at_int64_max_uses_strided_int64_tiling)
{
    constexpr int64_t kLargeDim = std::numeric_limits<int64_t>::max();
    uint64_t key = 0;
    L2NormalizeTilingData td;
    ASSERT_EQ(RunTiling({kLargeDim}, {0}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_EQ(td.totalNum, kLargeDim);
    EXPECT_EQ(td.dimLen, kLargeDim);
    EXPECT_EQ(td.inner, 1);
    EXPECT_GT(td.dFactor, 0);
}

// 元素总数为 0 -> empty
TEST_F(L2NormalizeTiling, tilingkey_empty)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({0, 512}, {1}, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_EMPTY));
}

TEST_F(L2NormalizeTiling, tilingkey_empty_trailing_axis)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({32, 0}, {1}, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_EMPTY));
}

// fp16 走同一套模板选择
TEST_F(L2NormalizeTiling, tilingkey_full_load_fp16)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({32, 512}, {1}, key, ge::DT_FLOAT16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_FULL_LOAD));
}

// ---------------- axis 规范化 ----------------

// 负轴换算为正轴：-1 等价于最后一维
TEST_F(L2NormalizeTiling, axis_negative_equals_positive)
{
    uint64_t keyNeg = 0;
    uint64_t keyPos = 0;
    EXPECT_EQ(RunKey({32, 512}, {-1}, keyNeg), ge::GRAPH_SUCCESS);
    EXPECT_EQ(RunKey({32, 512}, {1}, keyPos), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keyNeg, keyPos);
}

// 重复轴按集合去重，与单次给出等价
TEST_F(L2NormalizeTiling, axis_duplicated_is_deduplicated)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({32, 512}, {1, 1, -1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_FULL_LOAD));
    EXPECT_EQ(td.outer, 32);
    EXPECT_EQ(td.dimLen, 512);
}

// 首轴归约，其后还有维度 -> strided，outer 退化为 1
TEST_F(L2NormalizeTiling, axis_first_axis_is_strided)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({32, 512}, {0}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_EQ(td.outer, 1);
    EXPECT_EQ(td.dimLen, 32);
    EXPECT_EQ(td.inner, 512);
}

// 相邻多轴合并成一段连续归约
TEST_F(L2NormalizeTiling, axis_adjacent_multi_axis_merges)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({4, 8, 16}, {1, 2}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_FULL_LOAD));
    EXPECT_EQ(td.outer, 4);
    EXPECT_EQ(td.dimLen, 8 * 16);
    EXPECT_EQ(td.inner, 1);
    EXPECT_EQ(td.runNum, 1);
}

// 全轴归约 -> 单组，单核
TEST_F(L2NormalizeTiling, axis_all_axes_single_group)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({32, 64}, {0, 1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.outer, 1);
    EXPECT_EQ(td.dimLen, 32 * 64);
    EXPECT_EQ(td.inner, 1);
    EXPECT_EQ(td.usedCoreNum, 1);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_FULL_LOAD));
}

// 非连续多轴 -> strided，runNum > 1
TEST_F(L2NormalizeTiling, axis_non_adjacent_multi_axis)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({4, 8, 16}, {0, 2}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_EQ(td.outer, 8);   // 唯一的非归约轴
    EXPECT_EQ(td.dimLen, 16); // 最内层归约段
    EXPECT_EQ(td.inner, 1);   // 末段是归约段
    EXPECT_EQ(td.runNum, 4);  // 外层归约段
    EXPECT_EQ(td.runSegNum, 1);
    EXPECT_EQ(td.outerSegNum, 1);
}

// 长度 1 的维被丢弃后，本来不相邻的归约轴变连续 -> 回落快路径
TEST_F(L2NormalizeTiling, axis_length_one_dim_dropped_restores_contiguity)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({4, 1, 8}, {0, 2}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_FULL_LOAD));
    EXPECT_EQ(td.outer, 1);
    EXPECT_EQ(td.dimLen, 32);
    EXPECT_EQ(td.runNum, 1);
}

// 归约轴长度均为 1 -> 等价于不归约
TEST_F(L2NormalizeTiling, axis_only_length_one_axes_is_elementwise)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({4, 1, 8}, {1}, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_ELEMENTWISE));
}

// 1D 输入
TEST_F(L2NormalizeTiling, shape_1d_full_reduce)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({1024}, {0}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_FULL_LOAD));
    EXPECT_EQ(td.outer, 1);
    EXPECT_EQ(td.dimLen, 1024);
}

// 8D 输入（原型上限）
TEST_F(L2NormalizeTiling, shape_8d_accepted)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({2, 2, 2, 2, 2, 2, 2, 8}, {7}, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_FULL_LOAD));
}

// D 很大且 inner>1：dFactor 必须把归约维切开，不能越 UB
TEST_F(L2NormalizeTiling, strided_large_d_splits_d_factor)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({2, 65536, 16}, {1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_GE(td.dFactor, 1);
    EXPECT_LT(td.dFactor, td.dimLen);
    EXPECT_LE(td.dFactor, 4095);
}

TEST_F(L2NormalizeTiling, split_d_capacity_boundary_routes_safely)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({1, L2N_SPLIT_D_MAX_ELEMENTS}, {1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_SPLIT_D));

    EXPECT_EQ(RunTiling({1, L2N_SPLIT_D_MAX_ELEMENTS + 1}, {1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_EQ(td.colFactor, 1);
    EXPECT_EQ(td.colTileNum, 1);
}

TEST_F(L2NormalizeTiling, balanced_core_split_uses_all_available_cores)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({65, 8}, {1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.usedCoreNum, 64);
    EXPECT_EQ(td.blockFactor, 1);
    EXPECT_EQ(td.blockRemainder, 1);
}

TEST_F(L2NormalizeTiling, strided_column_tiles_are_parallel_work_items)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({1, 3, 200000}, {1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_GT(td.colTileNum, 1);
    EXPECT_GT(td.usedCoreNum, 1);
}

TEST_F(L2NormalizeTiling, strided_parallel_split_can_enable_fused_path)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({1, 256, 1120}, {1}, key, td, ge::DT_FLOAT16, ge::DT_FLOAT16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_LT(td.colFactor, td.inner);
    EXPECT_GT(td.usedCoreNum, 1);
    EXPECT_EQ(td.dFactor, td.dimLen);
}

TEST_F(L2NormalizeTiling, segment_array_tail_is_initialized)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({4, 8, 16}, {0, 2}, key, td), ge::GRAPH_SUCCESS);
    for (int64_t i = 1; i < L2N_MAX_SEG; i++) {
        EXPECT_EQ(td.outerLen[i], 0);
        EXPECT_EQ(td.outerStride[i], 0);
        EXPECT_EQ(td.runLen[i], 0);
        EXPECT_EQ(td.runStride[i], 0);
    }
}

// ---------------- 反向：非法输入必须被拦截 ----------------

TEST_F(L2NormalizeTiling, reject_invalid_dtype)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({32, 512}, {1}, key, ge::DT_INT32), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeTiling, reject_dtype_mismatch_on_output)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({32, 512}, {1}, key, td, ge::DT_FLOAT, ge::DT_FLOAT16), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeTiling, reject_output_shape_mismatch)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    std::vector<int64_t> yShape{32, 256};
    EXPECT_EQ(RunTiling({32, 512}, {1}, key, td, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_ND, &yShape), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeTiling, reject_output_rank_mismatch)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    std::vector<int64_t> yShape{32, 512, 1};
    EXPECT_EQ(RunTiling({32, 512}, {1}, key, td, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_ND, &yShape), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeTiling, reject_axis_out_of_range_positive)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({32, 512}, {2}, key), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeTiling, reject_axis_out_of_range_negative)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({32, 512}, {-3}, key), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeTiling, reject_rank_over_eight)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({2, 2, 2, 2, 2, 2, 2, 2, 2}, {8}, key), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeTiling, reject_scalar_rank_zero)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({}, {}, key), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeTiling, reject_negative_runtime_dimension)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({2, -1, 8}, {1}, key), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeTiling, reject_shape_product_overflow)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({std::numeric_limits<int64_t>::max(), 2}, {1}, key), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeTiling, trailing_zero_is_detected_before_product_overflow)
{
    uint64_t key = 0;
    EXPECT_EQ(RunKey({std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(), 0}, {1}, key),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_EMPTY));
}

TEST_F(L2NormalizeTiling, strided_gap_over_hardware_limit_falls_back_to_single_row_copy)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({2, 2, 1LL << 39}, {1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_EQ(td.inner, 1LL << 39);
    EXPECT_EQ(td.dFactor, 1);
}

TEST_F(L2NormalizeTiling, fp16_strided_gap_over_hardware_limit_falls_back_to_single_row_copy)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({2, 2, 1LL << 40}, {1}, key, td, ge::DT_FLOAT16, ge::DT_FLOAT16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_EQ(td.inner, 1LL << 40);
    EXPECT_EQ(td.dFactor, 1);
}

TEST_F(L2NormalizeTiling, allocatable_strided_shape_can_select_single_row_copy)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({64, 2, 10000}, {1}, key, td), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, ExpectedKey(L2N_MODE_STRIDED));
    EXPECT_EQ(td.dFactor, 1);
}

// ---------------- 公有格式仅 ND ----------------

TEST_F(L2NormalizeTiling, reject_nchw_public_format)
{
    uint64_t key = 0;
    L2NormalizeTilingData td;
    EXPECT_EQ(RunTiling({2, 16, 4, 4}, {1}, key, td, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_NCHW), ge::GRAPH_FAILED);
}
