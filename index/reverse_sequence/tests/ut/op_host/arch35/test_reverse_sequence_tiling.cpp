/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_elements_v2_tiling.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "graph/graph.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../../../../op_host/arch35/reverse_sequence_tiling.h"
#include "../../../../op_host/arch35/reverse_sequence_simt_tiling.h"
#include "../../../../op_host/arch35/reverse_sequence_bs_tiling.h"

using namespace std;
using namespace ge;

class ReverseSequenceTiling : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

template <typename T>
static string to_string(void* buf, size_t size)
{
    std::string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

static void ExecuteTestCase(ge::DataType data_dtype, ge::DataType seq_dtype, gert::StorageShape data_shape,
                            gert::StorageShape seq_shape, int64_t batchDim, int64_t seqDim, uint64_t tilingKeyValue,
                            string expectTilingData, ge::graphStatus status = ge::GRAPH_SUCCESS,
                            bool isArch92 = false, std::vector<ErrorManager::ErrorItem>* errors = nullptr)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    // arch92(960) 用例仅注入 NpuArch, 不用 soc 名区分; 非 960 沿用 950 soc 注入
    std::map<std::string, std::string> soc_version_infos = isArch92 ?
        std::map<std::string, std::string>{{"NpuArch", "9201"}} :
        std::map<std::string, std::string>{{"Short_SoC_version", "Ascend950"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::ReverseSequenceCompileInfo compile_info;

    std::string op_type("ReverseSequence");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&data_shape, &seq_shape})
                      .OutputShapes({&data_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, data_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, seq_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, data_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"seq_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(seqDim)},
                                  {"batch_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(batchDim)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    if (errors != nullptr) {
        auto& manager = ErrorManager::GetInstance();
        ASSERT_EQ(manager.Init(), 0);
        manager.GetRawErrorMessages();
    }
    EXPECT_EQ(tiling_func(tiling_context), status);
    if (errors != nullptr) {
        *errors = ErrorManager::GetInstance().GetRawErrorMessages();
    }
    if (status == ge::GRAPH_FAILED) {
        return;
    }
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    auto block_dim = tiling_context->GetBlockDim();
    auto raw_tiling_data = tiling_context->GetRawTilingData();
    auto tiling_data_result = to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize());
    ASSERT_EQ(tiling_key, tilingKeyValue);
    EXPECT_EQ(tiling_data_result, expectTilingData);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_bfloat16) // ASB
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "2 3 2 4 24 28608 1 1 24 1 24 64 1 ";
    uint64_t tilingKeyValue = 16;
    int64_t batchDim = 2;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_float16) // BS
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{3}, {3}};
    string expectTilingData = "3 5 5 1 15 28608 1 1 15 1 15 64 1 ";
    uint64_t tilingKeyValue = 16;
    int64_t batchDim = 0;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData,
                    0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_int16) // SB
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{5}, {5}};
    string expectTilingData = "5 3 1 5 15 28608 1 1 15 1 15 64 1 ";
    uint64_t tilingKeyValue = 16;
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_INT16, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_float32) // A0SA1B -> ASB
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "2 3 1 4 24 14304 1 1 24 1 24 64 1 ";
    uint64_t tilingKeyValue = 32;
    int64_t batchDim = 3;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_int32) // ABS
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{3}, {3}};
    string expectTilingData = "3 2 4 1 24 14304 1 1 24 1 24 64 1 ";
    uint64_t tilingKeyValue = 32;
    int64_t batchDim = 1;
    int64_t seqDim = 3;

    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_uint16) // SBA
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{3}, {3}};
    string expectTilingData = "3 2 4 12 24 28608 1 1 24 1 24 64 1 ";
    uint64_t tilingKeyValue = 16;
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_UINT16, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_uint8) // BAS
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "2 6 2 0 1 2 6 2 1 1 1 32 32 12 1 3 1 ";
    uint64_t tilingKeyValue = 66;
    int64_t batchDim = 0;
    int64_t seqDim = 3;

    ExecuteTestCase(ge::DT_UINT8, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_int8) // SAB
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "2 2 2 12 24 57216 1 1 24 1 24 64 1 ";
    uint64_t tilingKeyValue = 0;
    int64_t batchDim = 2;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_INT8, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

// 960(arch92): BSA 形态走 Scatter DMA 模板, aDim*dtypeSize=1024B 为 1KB 倍数触发 bank 消减(+256B)
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_bsa_dma_bank_conflict)
{
    gert::StorageShape shape1 = {{3, 100, 512}, {3, 100, 512}};
    gert::StorageShape shape2 = {{3}, {3}};
    // bDim sDim aDim blockFactor blockTail bLoop sLoop ubFactorS dataUbBytes offsetUbBytes aLenBytes
    // srcStrideBytes dtypeSize; ubPerBuf=122624, rows=122624/1288=95, srcStride=1024+256=1280
    string expectTilingData = "3 100 512 0 6 6 3 2 95 121600 760 1024 1280 2 ";
    uint64_t tilingKeyValue = 85; // BSA_DMA(5) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 0;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData,
                    0, true);
}

// 960(arch92): BSA 形态走 Scatter DMA 模板, 行距 512B 非 1KB 倍数不触发 bank 消减
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_bsa_dma_no_bank_conflict)
{
    gert::StorageShape shape1 = {{4, 200, 128}, {4, 200, 128}};
    gert::StorageShape shape2 = {{4}, {4}};
    string expectTilingData = "4 200 128 0 4 4 4 1 200 102400 1600 512 512 4 ";
    uint64_t tilingKeyValue = 101; // BSA_DMA(5) | fp32(2<<4) | INT64(1<<6)
    int64_t batchDim = 0;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 960(arch92): SBA 形态走 Scatter DMA 模板
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma)
{
    gert::StorageShape shape1 = {{100, 20, 64}, {100, 20, 64}};
    gert::StorageShape shape2 = {{20}, {20}};
    // a1Dim sDim bDim aDim blockFactor blockTail a1Loop sLoop ubFactorS dataUbBytes offsetUbBytes seqUbBytes
    // aLenBytes srcStrideBytes dtypeSize; seqBytes=96, rows=245152/5440=45, blocks=45*20=900
    string expectTilingData = "1 100 20 64 0 3 3 1 3 45 115200 360 128 128 2 ";
    uint64_t tilingKeyValue = 86; // SBA_DMA(6) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData,
                    0, true);
}

// 960(arch92): A1SBA 形态走 Scatter DMA 模板(复用 SBA DMA kernel, a1 作为外层循环)
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_a1sba_dma)
{
    gert::StorageShape shape1 = {{2, 100, 20, 64}, {2, 100, 20, 64}};
    gert::StorageShape shape2 = {{20}, {20}};
    string expectTilingData = "2 100 20 64 0 6 6 2 3 45 115200 360 128 128 2 ";
    uint64_t tilingKeyValue = 86; // SBA_DMA(6) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 2;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData,
                    0, true);
}

// 960(arch92): SBA 形态 aLenBytes=1024 为 1KB 倍数触发 bank 消减(+256B), rows 按 padded stride 重算
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma_bank_conflict)
{
    gert::StorageShape shape1 = {{100, 4, 512}, {100, 4, 512}};
    gert::StorageShape shape2 = {{4}, {4}};
    // srcStride=1280, rows=245248/(2*4*1288)=23, sLoop=5, dataUb=23*4*1280=117760, offsetUb=184
    string expectTilingData = "1 100 4 512 0 5 5 1 5 23 117760 184 1024 1280 2 ";
    uint64_t tilingKeyValue = 86; // SBA_DMA(6) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData,
                    0, true);
}

// 960(arch92): SBA 形态 seqLengths 为 int64, 重构后标量读取模板化支持, 仍走 DMA(不再回退)
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma_int64_seq)
{
    gert::StorageShape shape1 = {{100, 20, 64}, {100, 20, 64}};
    gert::StorageShape shape2 = {{20}, {20}};
    // 与 int32 seq 用例同 shape: seq dtype 不进 tilingData, 期望序列一致
    string expectTilingData = "1 100 20 64 0 3 3 1 3 45 115200 360 128 128 2 ";
    uint64_t tilingKeyValue = 86; // SBA_DMA(6) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData,
                    0, true);
}

// 960(arch92): BSA 形态行字节不足 32B(8*2=16B), DMA 回退旧 BSA 模板
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_bsa_dma_fallback)
{
    gert::StorageShape shape1 = {{10, 32, 8}, {10, 32, 8}};
    gert::StorageShape shape2 = {{10}, {10}};
    // DoUBTiling 迭代缩减 availableUb 换 loop 数: ubFactorB 收缩至 7(bLoop=2), inUbSize=7*256=1792
    string expectTilingData = "10 32 8 0 2 7 32 8 2 1 1 1792 2 1 0 3 256 2 ";
    uint64_t tilingKeyValue = 81; // BSA(1) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 0;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 形态分发修复断言: A1SBA 形态被 A1SBATiling 守卫拒绝后必须回退 SIMT,
// 不得被 SBATiling 以左移错乱维度接手(修复前实测 key=70/118, tiling data 维度错乱)
// 官方包 acpw_000019: aLenBytes=24*1=24 < UB_BLOCK_BYTES(32), 第一道守卫即拒绝
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma_reject_small_alen)
{
    gert::StorageShape shape1 = {{25, 25, 8, 34, 24}, {25, 25, 8, 34, 24}};
    gert::StorageShape shape2 = {{34}, {34}};
    string expectTilingData = "34 8 24 816 63750 57216 64 2 6534 2 6534 512 2 ";
    uint64_t tilingKeyValue = 0; // SIMT(idx0) | B8(0) | INT32(0), 修复后 A1SBA 不再被 SBATiling 错接

    ExecuteTestCase(ge::DT_UINT8, ge::DT_INT64, shape1, shape2, 3, 2, tilingKeyValue, expectTilingData, 0, true);
}

// 官方包 acpw_000158: rowsByUb=budget/(2*9*(97856+8))=0, 不足 MIN_ROWS_DMA 拒绝
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma_reject_rows_zero)
{
    gert::StorageShape shape1 = {{6, 16, 5, 9, 12232}, {6, 16, 5, 9, 12232}};
    gert::StorageShape shape2 = {{9}, {9}};
    string expectTilingData = "9 5 12232 110088 825660 7152 64 116 3180 116 3180 512 2 ";
    uint64_t tilingKeyValue = 48; // SIMT(idx0) | B64(3<<4) | INT32(0)

    ExecuteTestCase(ge::DT_COMPLEX64, ge::DT_INT64, shape1, shape2, 3, 2, tilingKeyValue, expectTilingData, 0, true);
}

// 官方包 acpw_000157: rowsByUb=1 < MIN_ROWS_DMA(12) 拒绝, 修复前后均回退
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma_reject_min_rows)
{
    gert::StorageShape shape1 = {{56, 5, 5, 261, 62}, {56, 5, 5, 261, 62}};
    gert::StorageShape shape2 = {{261}, {261}};
    string expectTilingData = "261 5 62 16182 353982 7152 64 50 3534 50 3486 512 2 ";
    uint64_t tilingKeyValue = 48; // SIMT(idx0) | B64(3<<4) | INT32(0)

    ExecuteTestCase(ge::DT_COMPLEX64, ge::DT_INT64, shape1, shape2, 3, 2, tilingKeyValue, expectTilingData, 0, true);
// 负例：seq_lengths dtype 非法（仅支持 INT32/INT64），内层正式码首报后外层包装仅日志
TEST_F(ReverseSequenceTiling, test_tiling_ascendc_invalid_seq_dtype)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{3}, {3}};

    std::vector<ErrorManager::ErrorItem> errors;
    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT, shape1, shape2, 0, 1, 0, "", ge::GRAPH_FAILED, false, &errors);

    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0020");
    auto param = errors[0].args_map.find("param_name");
    ASSERT_NE(param, errors[0].args_map.end());
    EXPECT_EQ(param->second, "seq_lengths");
    auto opName = errors[0].args_map.find("op_name");
    ASSERT_NE(opName, errors[0].args_map.end());
    EXPECT_FALSE(opName->second.empty());
    auto incorrectDtype = errors[0].args_map.find("incorrect_dtype");
    ASSERT_NE(incorrectDtype, errors[0].args_map.end());
    EXPECT_NE(incorrectDtype->second.find("FLOAT"), std::string::npos);
    auto reason = errors[0].args_map.find("reason");
    ASSERT_NE(reason, errors[0].args_map.end());
    EXPECT_NE(reason->second.find("seq_lengths"), std::string::npos);
}
