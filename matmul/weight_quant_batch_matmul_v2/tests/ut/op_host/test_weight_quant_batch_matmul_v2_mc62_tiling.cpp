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
 * \file test_weight_quant_batch_matmul_v2_mc62_tiling.cpp
 * \brief WeightQuantBatchMatmulV2 mc62(1952, NpuArch::DAV_RESV) A16W4 pergroup NZ tiling 模板 UT
 *
 * 说明：mc62（1952）平台即 supportMmadS8S4 平台，stub 中 Intrinsic_mmad=true 使路由进入 s8s4 分支；
 * 该分支的合并候选列表 {MC62, ITERBATCH, ASW} 按优先级尝试，MC62 模板命中本 UT 的
 * A16W4 pergroup NZ 输入。UT 另通过 platform res "version"->"NpuArch" 字符串 "65535"(0xFFFF)
 * fake DAV_RESV，供模板内部及平台资源读取使用。
 * 平台资源按 1952 stub：aicNum=8, aivNum=8, L1=1MB, UB=256KB, L0A/L0B=64KB, L0C=256KB。
 * 注意：expectSuccess=false 的用例仅保证 MC62 模板拒绝（IsCapable 返回 false）；路由候选列表中
 * ITERBATCH/ASW 等模板可能兜底成功，因此 reject 用例断言「若整体 tiling 成功，tilingKey 不得命中
 * MC62 的 key（SUB_ALGORITHM=MC62_A16W4_NZ）」。
 */

#include <gtest/gtest.h>
#include <stdlib.h>
#include <iostream>
#include <vector>
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "../../../op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_mc62_tiling.h"
#include "../../../op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h"
#include "test_cube_util.h"
#include "../../../../mat_mul_v3/op_host/op_tiling/matmul_v3_compile_info.h"

using namespace std;
using namespace ge;
using namespace optiling;
using optiling::weight_quant_batch_matmul_v2::WeightQuantBatchMatmulV2TilingMc62;

namespace {
struct Mc62TilingTestParam {
    string caseName;
    int64_t m;
    int64_t k;
    int64_t n;
    int64_t groupSize;
    bool transB = false;
    bool hasAntiQuantOffset = false;
    bool hasBias = false;
    bool expectSuccess = true;
    // 以下仅在 expectSuccess 时校验
    int32_t expectBaseM = 0;
    int32_t expectBaseN = 0;
    int32_t expectBaseK = 0;
    int32_t expectStepK = 0;
    uint32_t expectBlocksM = 0;
    uint32_t expectBlocksN = 0;
    uint32_t expectBlockDim = 0;
    uint32_t expectMTailCnt = 1;
    uint32_t expectNTailCnt = 1;
};

// 1952 芯片平台资源 stub：8 aic / 8 aiv，L1 1MB，UB 256KB，L0A/L0B 64KB，L0C 256KB
const char* MC62_COMPILE_INFO_STR = R"({
     "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                       "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                       "Intrinsic_data_move_l12bt": true, "Intrinsic_mmad": true,
                       "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                       "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 1048576,
                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 8,
                       "cube_core_cnt": 8, "vector_core_cnt": 8, "core_type_list": "CubeCore,VectorCore"}
                        })";

ge::graphStatus RunMc62Tiling(const Mc62TilingTestParam& param, gert::TilingContext*& tilingContextOut,
                              std::unique_ptr<uint8_t[]>& tilingDataHolder,
                              std::unique_ptr<uint8_t[]>& workspaceHolder,
                              std::unique_ptr<gert::KernelRunContextHolder>& kernelHoldOut,
                              std::unique_ptr<gert::KernelRunContextHolder>& contextHoldOut,
                              fe::PlatFormInfos& platformInfo, MatmulV3CompileInfo& compileInfo)
{
    int64_t m = param.m;
    int64_t k = param.k;
    int64_t n = param.n;
    int64_t group = param.groupSize;
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType weightDtype = ge::DT_INT4;

    gert::StorageShape xShape({m, k}, {m, k});
    gert::StorageShape weightShape;
    gert::StorageShape antiQuantScaleShape;
    gert::StorageShape antiQuantOffsetShape;
    gert::StorageShape biasShape;
    gert::StorageShape outputShape({m, n}, {m, n});
    if (param.transB) {
        // transB 场景 origin 为 (n, k)，NZ storage 为 (k1, n1, 16, 16)
        weightShape.MutableOriginShape() = gert::Shape({n, k});
        weightShape.MutableStorageShape() = gert::Shape({(k + 15) / 16, (n + 15) / 16, 16, 16});
        antiQuantScaleShape.MutableStorageShape() = gert::Shape({n, (k + group - 1) / group});
        antiQuantOffsetShape.MutableStorageShape() = gert::Shape({n, (k + group - 1) / group});
    } else {
        // 非转置场景 origin 为 (k, n)，NZ storage 为 (n1, k1, 16, 16)
        weightShape.MutableOriginShape() = gert::Shape({k, n});
        weightShape.MutableStorageShape() = gert::Shape({(n + 15) / 16, (k + 15) / 16, 16, 16});
        antiQuantScaleShape.MutableStorageShape() = gert::Shape({(k + group - 1) / group, n});
        antiQuantOffsetShape.MutableStorageShape() = gert::Shape({(k + group - 1) / group, n});
    }
    biasShape.MutableStorageShape() = gert::Shape({n});

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(MC62_COMPILE_INFO_STR, socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1600";

    platformInfo.Init();

    kernelHoldOut = std::make_unique<gert::KernelRunContextHolder>(
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(MC62_COMPILE_INFO_STR), reinterpret_cast<void*>(&platformInfo)})
            .Outputs({&compileInfo})
            .Build());

    std::string opType("WeightQuantBatchMatmulV2");
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingDataHolder = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(4096);
    workspaceHolder = std::move(workspace);

    contextHoldOut = std::make_unique<gert::KernelRunContextHolder>(
        gert::TilingContextFaker()
            .NodeIoNum(7, 1)
            .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
            .InputShapes({&xShape, &weightShape, &antiQuantScaleShape,
                          param.hasAntiQuantOffset ? &antiQuantOffsetShape : nullptr, nullptr, nullptr,
                          param.hasBias ? &biasShape : nullptr})
            .OutputShapes({&outputShape})
            .CompileInfo(&compileInfo)
            .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
            .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(1, weightDtype, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
            .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(3, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(4, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(5, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(6, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeAttrs({{"transpose_x", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                        {"transpose_weight", Ops::NN::AnyValue::CreateFrom<bool>(param.transB)},
                        {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(group)}})
            .TilingData(tilingDataHolder.get())
            .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
            .SetOpType(opType)
            .Build());

    // fake 1952/mc62：NpuArch "65535"(0xFFFF) 即 DAV_RESV，Short_SoC_version 使用未知名称映射到 RESERVED
    map<string, string> socVersionInfos;
    socVersionInfos.insert(make_pair("Short_SoC_version", "Mc62"));
    socVersionInfos.insert(make_pair("NpuArch", "65535"));
    tilingContextOut = contextHoldOut->GetContext<gert::TilingContext>();
    if (tilingContextOut->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingContextOut->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContextOut->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContextOut->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContextOut->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContextOut->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    if (tilingParseFunc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (tilingParseFunc(kernelHoldOut->GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    if (tilingFunc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return tilingFunc(tilingContextOut);
}

void RunOneCase(const Mc62TilingTestParam& param)
{
    std::cout << "run case " << param.caseName << std::endl;
    gert::TilingContext* tilingContext = nullptr;
    std::unique_ptr<uint8_t[]> tilingDataHolder;
    std::unique_ptr<uint8_t[]> workspaceHolder;
    std::unique_ptr<gert::KernelRunContextHolder> kernelHold;
    std::unique_ptr<gert::KernelRunContextHolder> contextHold;
    fe::PlatFormInfos platformInfo;
    MatmulV3CompileInfo compileInfo;

    ge::graphStatus status = RunMc62Tiling(param, tilingContext, tilingDataHolder, workspaceHolder, kernelHold,
                                           contextHold, platformInfo, compileInfo);
    if (!param.expectSuccess) {
        if (status != ge::GRAPH_SUCCESS) {
            return; // 所有模板均拒绝，符合预期
        }
        // MC62 拒绝后由其它模板兜底成功时，tilingKey 不得命中 MC62 模板（与 mc62_tiling.cpp GetTilingKey 同参数）
        uint64_t mc62Key = GET_TPL_TILING_KEY(
            WQBMMV2_SOC_SUPPORT_MMAD_S8S4, WQBMMV2_DEFAULT, WQBMMV2_DEFAULT, 0UL, WQBMMV2_SUB_ALGO_MC62_A16W4_NZ,
            WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_4, WQBMMV2_DEFAULT, false, param.transB,
            WQBMMV2_ANTIQUANT_TYPE_PER_GROUP, WQBMMV2_QUANT_TYPE_PER_TENSOR, param.hasAntiQuantOffset, param.hasBias,
            false, true);
        ASSERT_NE(tilingContext->GetTilingKey(), mc62Key);
        return;
    }
    ASSERT_EQ(status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(tilingContext->GetBlockDim(), param.expectBlockDim);

    auto tilingData = reinterpret_cast<wqbmmv2_tiling::WeightQuantBatchMatmulV2Mc62TilingDataParams*>(
        tilingContext->GetRawTilingData()->GetData());
    ASSERT_EQ(tilingData->groupSize, static_cast<uint64_t>(param.groupSize));

    const auto& asw = tilingData->aswBlockParams;
    ASSERT_EQ(asw.m, static_cast<uint32_t>(param.m));
    ASSERT_EQ(asw.k, static_cast<uint32_t>(param.k));
    ASSERT_EQ(asw.n, static_cast<uint32_t>(param.n));
    ASSERT_EQ(asw.baseM, static_cast<uint32_t>(param.expectBaseM));
    ASSERT_EQ(asw.baseN, static_cast<uint32_t>(param.expectBaseN));
    ASSERT_EQ(asw.baseK, static_cast<uint32_t>(param.expectBaseK));
    ASSERT_EQ(asw.stepKa, static_cast<uint32_t>(param.expectStepK));
    ASSERT_EQ(asw.stepKb, static_cast<uint32_t>(param.expectStepK));
    ASSERT_EQ(asw.mTailCnt, param.expectMTailCnt);
    ASSERT_EQ(asw.nTailCnt, param.expectNTailCnt);
    ASSERT_EQ(asw.usedCoreNum, param.expectBlockDim);
    ASSERT_EQ(asw.batchDimAll, 1U);
    ASSERT_EQ(asw.isBias, param.hasBias ? 1U : 0U);

    const auto& mm = tilingData->matmulTiling;
    ASSERT_EQ(mm.baseM, param.expectBaseM);
    ASSERT_EQ(mm.baseN, param.expectBaseN);
    ASSERT_EQ(mm.baseK, param.expectBaseK);
    ASSERT_EQ(mm.stepKa, param.expectStepK);
    ASSERT_EQ(mm.stepKb, param.expectStepK);
    ASSERT_EQ(mm.depthA1, 2);
    ASSERT_EQ(mm.depthB1, 2);
    ASSERT_EQ(mm.M, param.m);
    ASSERT_EQ(mm.N, param.n);
    ASSERT_EQ(mm.Ka, param.k);
    ASSERT_EQ(mm.usedCoreNum, static_cast<int32_t>(param.expectBlockDim));
    ASSERT_EQ(mm.isBias, param.hasBias ? 1 : 0);
}
} // namespace

class TestWeightQuantBatchMatmulV2Mc62Tiling : public testing::TestWithParam<Mc62TilingTestParam> {};

TEST_P(TestWeightQuantBatchMatmulV2Mc62Tiling, generalTest)
{
    RunOneCase(GetParam());
}

static Mc62TilingTestParam mc62CasesParams[] = {
    // 合法 pergroup NZ：groupSize = 128 / 512 / 192 三档
    // m=256,k=1024,n=512,g=128: 最优 (128,64,512)，2*8=16 任务，16%8==0 无尾块重切分，blockDim=min(16,8)=8
    {"mc62_g128_256_1024_512", 256, 1024, 512, 128, false, false, false, true, 128, 64, 512, 128, 2, 8, 8, 1, 1},
    // m=128,k=1024,n=512,g=512: 最优 (128,64,512)，1*8=8 任务，1 波次用满 8 核
    {"mc62_g512_128_1024_512", 128, 1024, 512, 512, false, false, false, true, 128, 64, 512, 128, 1, 8, 8, 1, 1},
    // m=128,k=768,n=512,g=192: 同上，768%192==0
    {"mc62_g192_128_768_512", 128, 768, 512, 192, false, false, false, true, 128, 64, 512, 128, 1, 8, 8, 1, 1},
    // M/N 尾块 shape：m=100,n=272 非 base 整数倍，最优 (64,64,512)，stepK=256，2*5=10 任务，
    // 10%8=2 个尾块各按 m 方向 4 切分（mTailCnt=4），blockDim=8
    {"mc62_tail_100_768_272", 100, 768, 272, 192, false, false, false, true, 64, 64, 512, 256, 2, 5, 8, 4, 1},
    // 小 shape 用不满核：m=16,n=64 只有 1 个任务，blockDim=1
    {"mc62_small_16_1024_64", 16, 1024, 64, 128, false, false, false, true, 16, 64, 512, 256, 1, 1, 1, 1, 1},
    // 带 antiquant_offset 与 bias
    {"mc62_offset_bias_256_1024_512", 256, 1024, 512, 128, false, true, true, true, 128, 64, 512, 128, 2, 8, 8, 1, 1},
    // 非法 groupSize=96 拒绝
    {"mc62_reject_g96", 128, 768, 512, 96, false, false, false, false},
    // K 不能整除 groupSize 拒绝
    {"mc62_reject_k_mod_g", 128, 1000, 512, 128, false, false, false, false},
    // transB=true 拒绝
    {"mc62_reject_transb", 128, 1024, 512, 128, true, false, false, false},
};

INSTANTIATE_TEST_CASE_P(Mc62, TestWeightQuantBatchMatmulV2Mc62Tiling, testing::ValuesIn(mc62CasesParams));
