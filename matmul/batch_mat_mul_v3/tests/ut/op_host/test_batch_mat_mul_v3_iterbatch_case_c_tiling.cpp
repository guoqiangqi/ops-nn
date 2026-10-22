/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <memory>
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "../../../op_host/op_tiling/arch35/batch_matmul_v3_iterbatch_case_c_plan.h"

using namespace optiling::batch_matmul_v3_advanced;
namespace {
constexpr IterBatchCaseCCapacity CAPS{524288, 65536, 65536, 262144, 32};
}

TEST(BatchMatMulV3IterBatchCaseCPlan, ResidentDirectionsAndUnevenBatches)
{
    for (uint32_t batch : {1U, 7U, 32U, 33U, 58U, 128U}) {
        for (bool ar : {false, true}) {
            IterBatchCaseCPlan t;
            const auto side = ar ? IterBatchCaseCResident::A : IterBatchCaseCResident::B;
            ASSERT_TRUE(SelectIterBatchCaseCPlan(batch, ar ? 128 : 512, 512, ar ? 512 : 128, CAPS, t, side));
            EXPECT_EQ(case_c_detail::IsAResident(t), ar);
            EXPECT_EQ(t.blocks, std::min(batch, 32U));
            EXPECT_EQ(t.residentPrefetch, batch > 32);
            EXPECT_EQ(t.aSlots, ar && batch <= 32 ? 1U : 2U);
            EXPECT_EQ(t.bSlots, !ar && batch <= 32 ? 1U : 2U);
            EXPECT_FALSE(t.hasTail);
            EXPECT_LE(2ULL * (uint64_t(t.aSlots) * t.aRows * t.aCols + uint64_t(t.bSlots) * t.bRows * t.bCols),
                      CAPS.l1Bytes);
        }
    }
}

TEST(BatchMatMulV3IterBatchCaseCPlan, NativeTailsKeepPhysicalLayout)
{
    IterBatchCaseCPlan aligned, tail;
    ASSERT_TRUE(SelectIterBatchCaseCPlan(58, 512, 512, 128, CAPS, aligned));
    ASSERT_TRUE(SelectIterBatchCaseCPlan(58, 511, 511, 127, CAPS, tail));
    EXPECT_TRUE(tail.hasTail);
    EXPECT_EQ(tail.m, 511U);
    EXPECT_EQ(tail.k, 511U);
    EXPECT_EQ(tail.n, 127U);
    EXPECT_EQ(tail.mode, aligned.mode);
    EXPECT_EQ(tail.baseM, aligned.baseM);
    EXPECT_EQ(tail.baseN, aligned.baseN);
    EXPECT_EQ(tail.baseK, aligned.baseK);
    EXPECT_EQ(tail.aRows, aligned.aRows);
    EXPECT_EQ(tail.aCols, aligned.aCols);
    EXPECT_EQ(tail.bRows, aligned.bRows);
    EXPECT_EQ(tail.bCols, aligned.bCols);
}

TEST(BatchMatMulV3IterBatchCaseCPlan, RejectsInvalidShapesAndInsufficientCapacity)
{
    IterBatchCaseCPlan t;
    ASSERT_TRUE(SelectIterBatchCaseCPlan(128, 512, 512, 128, CAPS, t));
    EXPECT_FALSE(SelectIterBatchCaseCPlan(128, (1ULL << 32) + 512, 512, 128, CAPS, t));
    EXPECT_EQ(t.baseK, 0U);
    EXPECT_FALSE(SelectIterBatchCaseCPlan(0, 512, 512, 128, CAPS, t));
    EXPECT_FALSE(SelectIterBatchCaseCPlan(128, 512, 65521, 128, CAPS, t));
    EXPECT_FALSE(SelectIterBatchCaseCPlan(128, 512, 512, 0, CAPS, t));
    EXPECT_FALSE(SelectIterBatchCaseCPlan(128, 16, 16, 16, CAPS, t));
    auto caps = CAPS;
    caps.aicNum = 0;
    EXPECT_FALSE(SelectIterBatchCaseCPlan(128, 512, 512, 128, caps, t));
    for (auto field : {&IterBatchCaseCCapacity::l1Bytes, &IterBatchCaseCCapacity::l0ABytes,
                       &IterBatchCaseCCapacity::l0BBytes, &IterBatchCaseCCapacity::l0CBytes}) {
        caps = CAPS;
        caps.*field = 1023;
        EXPECT_FALSE(SelectIterBatchCaseCPlan(128, 512, 512, 128, caps, t));
    }
}

// SDK integration: exercise the real Host class and serialized tiling contract.
#include "tiling_context_faker.h"
#include "../../../op_host/op_tiling/arch35/batch_matmul_v3_iterbatch_basicapi_tiling.h"
using namespace optiling;
using namespace optiling::matmul_v3_advanced;

namespace {
class CaseCHostForTest : public BatchMatMulV3IterBatchBasicApiTiling {
public:
    using BatchMatMulV3IterBatchBasicApiTiling::BatchMatMulV3IterBatchBasicApiTiling;
    using BatchMatMulV3IterBatchBasicApiTiling::DoOpTiling;
    using BatchMatMulV3IterBatchBasicApiTiling::GetNumBlocks;
    using BatchMatMulV3IterBatchBasicApiTiling::GetTilingData;
    using BatchMatMulV3IterBatchBasicApiTiling::GetTilingKey;
    using BatchMatMulV3IterBatchBasicApiTiling::IsCapable;
};
class BatchMatMulV3CaseCHostTest : public testing::Test {
protected:
    void SetUp() override
    {
        caps_.npuArch = NpuArch::DAV_3510;
        caps_.aicNum = 32;
        caps_.aivNum = 64;
        caps_.l1Size = 524288;
        caps_.l0ASize = caps_.l0BSize = 65536;
        caps_.l0CSize = 262144;
        args_.opName = "BatchMatMulV3";
        args_.aType = args_.bType = args_.cType = ge::DT_FLOAT16;
        args_.aFormat = args_.bFormat = args_.outFormat = ge::FORMAT_ND;
        args_.aDtypeSize = args_.bDtypeSize = 2;
        args_.batchInfo = &batch_;
        SetShape(128, 512, 512, 128);
    }
    void SetShape(uint64_t batch, uint64_t m, uint64_t k, uint64_t n)
    {
        args_.mValue = m;
        args_.kValue = k;
        args_.nValue = n;
        batch_.batchA = batch_.batchB = batch_.batchC = batch;
        batch_.batchA3 = batch_.batchB3 = batch_.batchC3 = batch;
        a_ = gert::StorageShape({int64_t(batch), int64_t(m), int64_t(k)}, {int64_t(batch), int64_t(m), int64_t(k)});
        b_ = gert::StorageShape({int64_t(batch), int64_t(k), int64_t(n)}, {int64_t(batch), int64_t(k), int64_t(n)});
        c_ = gert::StorageShape({int64_t(batch), int64_t(m), int64_t(n)}, {int64_t(batch), int64_t(m), int64_t(n)});
    }
    std::unique_ptr<CaseCHostForTest> Create(const char* node = "BatchMatMulV3")
    {
        holder_ = gert::TilingContextFaker()
                      .SetOpType(node)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 0}, {1})
                      .NodeInputTd(0, args_.aType, args_.aFormat, args_.aFormat)
                      .NodeInputTd(1, args_.bType, args_.bFormat, args_.bFormat)
                      .NodeOutputTd(0, args_.cType, args_.outFormat, args_.outFormat)
                      .InputShapes({&a_, &b_, nullptr})
                      .OutputShapes({&c_})
                      .Build();
        cfg_ = std::make_unique<MatMulTilingCfg>(false, &caps_, &args_, nullptr);
        return std::make_unique<CaseCHostForTest>(holder_.GetContext<gert::TilingContext>(), *cfg_);
    }
    MatmulV3CompileInfo caps_;
    MatMulV3Args args_;
    MatMulV3BatchInfo batch_;
    gert::StorageShape a_, b_, c_;
    gert::KernelRunContextHolder holder_;
    std::unique_ptr<MatMulTilingCfg> cfg_;
};
} // namespace

TEST_F(BatchMatMulV3CaseCHostTest, SerializesBothResidentDirectionsAndNativeTails)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        args_.aType = args_.bType = args_.cType = dtype;
        for (uint64_t batch : {7UL, 32UL, 33UL, 58UL, 128UL}) {
            for (bool transposeShape : {false, true}) {
                SetShape(batch, transposeShape ? 127 : 511, 511, transposeShape ? 511 : 127);
                auto host = Create();
                ASSERT_TRUE(host->IsCapable());
                ASSERT_EQ(host->DoOpTiling(), ge::GRAPH_SUCCESS);
                EXPECT_EQ(host->GetTilingKey(), 0x102UL);
                TilingResult result;
                ASSERT_EQ(host->GetTilingData(result), ge::GRAPH_SUCCESS);
                ASSERT_EQ(result.tilingDataSize, 72UL);
                auto t = std::static_pointer_cast<BatchMatMulV3IterBatchTilingData>(result.tilingData);
                EXPECT_EQ(t->basic.b, batch);
                EXPECT_EQ(t->basic.m, args_.mValue);
                EXPECT_EQ(t->basic.n, args_.nValue);
                EXPECT_GE(t->mode, 1U);
                EXPECT_LE(t->mode, 4U);
                EXPECT_EQ(t->residentPrefetch, batch > 32 ? 1U : 0U);
                EXPECT_EQ(host->GetNumBlocks(), std::min(batch, 32UL));
                EXPECT_EQ(t->basic.l2CacheDisable, L2CacheMode::L2_CACHE_DEFAULT);
            }
        }
    }
}

TEST_F(BatchMatMulV3CaseCHostTest, RejectsUnsupportedInputs)
{
    EXPECT_FALSE(Create("FusedMatMul")->IsCapable());
    for (auto flag : {&args_.isATrans, &args_.isBTrans, &args_.hasBias, &args_.isAvoidTensorApi}) {
        *flag = true;
        EXPECT_FALSE(Create()->IsCapable());
        *flag = false;
    }
    for (auto type : {&args_.aType, &args_.bType, &args_.cType}) {
        *type = ge::DT_FLOAT;
        EXPECT_FALSE(Create()->IsCapable());
        *type = ge::DT_FLOAT16;
        *type = ge::DT_BF16;
        EXPECT_FALSE(Create()->IsCapable());
        *type = ge::DT_FLOAT16;
    }
    for (auto format : {&args_.aFormat, &args_.bFormat, &args_.outFormat}) {
        *format = ge::FORMAT_FRACTAL_NZ;
        EXPECT_FALSE(Create()->IsCapable());
        *format = ge::FORMAT_ND;
    }
    batch_.batchA3 = 1;
    EXPECT_FALSE(Create()->IsCapable());
    batch_.batchA3 = 128;
    batch_.batchC = 1;
    EXPECT_FALSE(Create()->IsCapable());
    batch_.batchC = 128;
    caps_.npuArch = NpuArch::DAV_RESV;
    EXPECT_FALSE(Create()->IsCapable());
    caps_.npuArch = NpuArch::DAV_3510;
    caps_.l1Size = 524287;
    EXPECT_FALSE(Create()->IsCapable());
}

TEST_F(BatchMatMulV3CaseCHostTest, FullInputAndResidentShareKeyWithExplicitMode)
{
    for (uint64_t batch : {32UL, 128UL}) {
        SetShape(batch, 16, 128, 512);
        auto host = Create();
        ASSERT_TRUE(host->IsCapable());
        ASSERT_EQ(host->DoOpTiling(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(host->GetTilingKey(), 0x102UL);
        TilingResult result;
        ASSERT_EQ(host->GetTilingData(result), ge::GRAPH_SUCCESS);
        ASSERT_EQ(result.tilingDataSize, 72UL);
        auto t = std::static_pointer_cast<BatchMatMulV3IterBatchTilingData>(result.tilingData);
        EXPECT_EQ(t->mode, 0U);
        EXPECT_EQ(t->kL1, 0U);
        EXPECT_EQ(t->streamPanel, 0U);
        EXPECT_EQ(t->residentPrefetch, 0U);
        EXPECT_EQ(t->basic.b, batch);
    }
    SetShape(128, 512, 512, 128);
    auto host = Create();
    ASSERT_TRUE(host->IsCapable());
    ASSERT_EQ(host->DoOpTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(host->GetTilingKey(), 0x102UL);
    TilingResult result;
    ASSERT_EQ(host->GetTilingData(result), ge::GRAPH_SUCCESS);
    EXPECT_NE(std::static_pointer_cast<BatchMatMulV3IterBatchTilingData>(result.tilingData)->mode, 0U);
}
