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
#include <vector>
#include <memory>
#include <set>
#include <gtest/gtest.h>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_data.h"
#include "exe_graph/runtime/tiling_context.h"
#include "../../../op_kernel/log_softmax_grad_tiling_data.h"
#include "../op_kernel/log_softmax_grad_tiling.h"

// Compatible with the generic compile info layout consumed by the tiling builder.
struct LogSoftmaxGradCompileInfo {
    int32_t totalCoreNum = 24;
    uint64_t ubSizePlatForm = 196608;
    uint32_t curSocVersion = 2201;
    bool isRegbase = false;
};

class LogSoftmaxGradTilingTest : public testing::Test {
protected:
    static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& v)
    {
        gert::StorageShape ss;
        gert::Shape s;
        for (int64_t d : v) {
            s.AppendDim(d);
        }
        ss.MutableOriginShape() = s;
        ss.MutableStorageShape() = s;
        return ss;
    }

    // Original (pre-swap) merged dims from shape+axis, matching op_host/log_softmax_grad_tiling.cpp.
    static void OriginalMerged(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis, uint64_t& m0,
                               uint64_t& m1, uint64_t& m2)
    {
        int64_t dimNum = static_cast<int64_t>(shape.size());
        std::set<int64_t> reduceAxes;
        for (int64_t a : axis) {
            int64_t v = a >= 0 ? a : dimNum + a;
            reduceAxes.insert(v);
        }
        int64_t start = *reduceAxes.begin();
        int64_t end = *reduceAxes.rbegin() + 1;
        m0 = 1;
        m1 = 1;
        m2 = 1;
        for (int64_t i = 0; i < start; i++) {
            m0 *= static_cast<uint64_t>(shape[i]);
        }
        for (int64_t i = start; i < end; i++) {
            m1 *= static_cast<uint64_t>(shape[i]);
        }
        for (int64_t i = end; i < dimNum; i++) {
            m2 *= static_cast<uint64_t>(shape[i]);
        }
    }

    // The real tiling stores the merged dims as follows (see op_host/log_softmax_grad_tiling.cpp):
    //   NO_NEED_REDUCE / REDUCE_MID: (m0, m1, m2)
    //   REDUCE_TAIL:                (1, m0, m1)   // swapped inside ProcReduceTail
    // Returns the expected schMode and the stored merged dim triple.
    static int ExpectedSchModeAndMerged(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis,
                                        uint64_t& e0, uint64_t& e1, uint64_t& e2)
    {
        uint64_t m0 = 0, m1 = 0, m2 = 0;
        OriginalMerged(shape, axis, m0, m1, m2);
        if (m1 == 1) {
            e0 = m0;
            e1 = m1;
            e2 = m2;
            return optiling::LSG_NO_NEED_REDUCE;
        } else if (m2 == 1) {
            e0 = 1;
            e1 = m0;
            e2 = m1;
            return optiling::LSG_REDUCE_TAIL;
        } else {
            e0 = m0;
            e1 = m1;
            e2 = m2;
            return optiling::LSG_REDUCE_MID;
        }
    }

    static void SetUpTestSuite()
    {
        cout << "LogSoftmaxGradTilingTest SetUpTestSuite" << endl;
        compileInfoStr = R"({"hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 24,
                                            "socVersion": "Ascend910B"}
                                        })";

        GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
        platformInfo.Init();

        string opType("LogSoftmaxGrad");
        ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
        tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
        tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    }

    static void TearDownTestSuite() { cout << "LogSoftmaxGradTilingTest TearDownTestSuite" << endl; }

    static ge::graphStatus RunTiling(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis,
                                     ge::DataType dtype, LogSoftmaxGradTilingData& outData, uint32_t& outBlockDim)
    {
        gert::StorageShape dyShape = MakeStorageShape(shape);
        gert::StorageShape xShape = MakeStorageShape(shape);
        gert::StorageShape zShape = MakeStorageShape(shape);

        auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
        auto param = gert::TilingData::CreateCap(4096);
        if (param == nullptr) {
            return ge::GRAPH_FAILED;
        }
        auto workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());

        // tilingParseFunc simulate (sets up the platform info shared with the tiling context).
        auto parseHolder = gert::KernelRunContextFaker()
                               .KernelIONum(2, 1)
                               .Inputs({const_cast<char*>(compileInfoStr.c_str()),
                                        reinterpret_cast<void*>(&platformInfo)})
                               .Outputs({&compileInfo})
                               .Build();
        auto parseCtx = parseHolder.GetContext<gert::TilingParseContext>();
        parseCtx->GetPlatformInfo()->Init();
        parseCtx->GetPlatformInfo()->SetPlatformRes("version", socVersion);
        parseCtx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        parseCtx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        parseCtx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        parseCtx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        tilingParseFunc(parseHolder.GetContext<gert::KernelContext>());

        auto tilingHolder = gert::TilingContextFaker()
                                .NodeIoNum(2, 1)
                                .IrInstanceNum({1, 1})
                                .InputShapes({&dyShape, &xShape})
                                .OutputShapes({&zShape})
                                .CompileInfo(&compileInfo)
                                .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                                .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(axis)}})
                                .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                .TilingData(param.get())
                                .Workspace(workspaceSize)
                                .Build();

        gert::TilingContext* tilingContext = tilingHolder.GetContext<gert::TilingContext>();
        fe::PlatFormInfos* platformRes = tilingContext->GetPlatformInfo();
        if (platformRes == nullptr) {
            return ge::GRAPH_FAILED;
        }
        platformRes->SetPlatformRes("version", socVersion);
        platformRes->SetPlatformRes("SoCInfo", socInfos);
        platformRes->SetPlatformRes("AICoreSpec", aicoreSpec);
        platformRes->SetCoreNumByCoreType("AICore");
        platformRes->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

        ge::graphStatus ret = tilingFunc(tilingContext);
        if (ret == ge::GRAPH_SUCCESS) {
            outData = *tilingContext->GetTilingData<LogSoftmaxGradTilingData>();
            outBlockDim = tilingContext->GetBlockDim();
        }
        return ret;
    }

protected:
    static LogSoftmaxGradCompileInfo compileInfo;
    static map<string, string> socInfos;
    static map<string, string> aicoreSpec;
    static map<string, string> intrinsics;
    static map<string, string> socVersion;
    static string compileInfoStr;

    static fe::PlatFormInfos platformInfo;
    static gert::OpImplKernelRegistry::KernelFunc tilingParseFunc;
    static gert::OpImplKernelRegistry::TilingKernelFunc tilingFunc;
};

map<string, string> LogSoftmaxGradTilingTest::socInfos;
map<string, string> LogSoftmaxGradTilingTest::aicoreSpec;
map<string, string> LogSoftmaxGradTilingTest::intrinsics;
LogSoftmaxGradCompileInfo LogSoftmaxGradTilingTest::compileInfo;
map<string, string> LogSoftmaxGradTilingTest::socVersion = {{"Short_SoC_version", "Ascend910B"},
                                                            {"NpuArch", "2201"}};
string LogSoftmaxGradTilingTest::compileInfoStr;
fe::PlatFormInfos LogSoftmaxGradTilingTest::platformInfo;
gert::OpImplKernelRegistry::KernelFunc LogSoftmaxGradTilingTest::tilingParseFunc = nullptr;
gert::OpImplKernelRegistry::TilingKernelFunc LogSoftmaxGradTilingTest::tilingFunc = nullptr;

// Shared assertion body for all tiling cases.
void CheckTilingCase(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis, ge::DataType dtype)
{
    LogSoftmaxGradTilingData data;
    uint32_t blockDim = 0;
    EXPECT_EQ(LogSoftmaxGradTilingTest::RunTiling(shape, axis, dtype, data, blockDim), ge::GRAPH_SUCCESS);

    uint64_t e0 = 0, e1 = 0, e2 = 0;
    int expMode = LogSoftmaxGradTilingTest::ExpectedSchModeAndMerged(shape, axis, e0, e1, e2);
    EXPECT_EQ(data.mergedDim0, e0);
    EXPECT_EQ(data.mergedDim1, e1);
    EXPECT_EQ(data.mergedDim2, e2);
    EXPECT_GE(blockDim, 1u);
    EXPECT_GT(data.singleBufElems, 0u);

    auto res = optiling::LogSoftmaxGradTilingReplica(shape, axis).RunTilingReplica();
    // Replica must agree with the real tiling on the merged dims (independent of coreNum).
    EXPECT_EQ(res.data.mergedDim0, data.mergedDim0);
    EXPECT_EQ(res.data.mergedDim1, data.mergedDim1);
    EXPECT_EQ(res.data.mergedDim2, data.mergedDim2);
    EXPECT_EQ(res.schMode, expMode);
    EXPECT_GE(res.usedCoreNum, 1u);
}

TEST_F(LogSoftmaxGradTilingTest, tiling_case_no_need_reduce)
{
    CheckTilingCase({3, 1, 7}, {-2}, ge::DT_FLOAT);
}

TEST_F(LogSoftmaxGradTilingTest, tiling_case_reduce_tail_small)
{
    CheckTilingCase({2, 16}, {-1}, ge::DT_FLOAT);
}

TEST_F(LogSoftmaxGradTilingTest, tiling_case_reduce_mid)
{
    CheckTilingCase({2, 16, 8}, {-2}, ge::DT_FLOAT);
}

TEST_F(LogSoftmaxGradTilingTest, tiling_case_reduce_mid_small)
{
    CheckTilingCase({3, 4, 4}, {1}, ge::DT_FLOAT);
}

TEST_F(LogSoftmaxGradTilingTest, tiling_case_reduce_tail_large)
{
    CheckTilingCase({3, 1000}, {-1}, ge::DT_FLOAT);
}
