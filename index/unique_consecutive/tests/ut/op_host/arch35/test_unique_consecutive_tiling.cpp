/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "base/dlog_pub.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_host/op_tiling/unique_consecutive_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class UniqueConsecutiveTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "UniqueConsecutiveTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "UniqueConsecutiveTiling TearDown" << std::endl; }
};

TEST_F(UniqueConsecutiveTiling, unique_consecutive_testcase_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{1280}, {1280}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("UniqueConsecutive");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct UniqueConsecutiveCompileInfo {
        int32_t aivCoreNum_ = 0;
        int32_t sysWorkspaceSize_ = 0;
        int64_t ubSize_ = 0;
        int32_t vecRegSize_ = 0;
        int32_t blockSize_ = 0;
    };
    UniqueConsecutiveCompileInfo compile_info;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->gen_simplifiedkey;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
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

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&input_shape, &input_shape, &input_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"return_idx", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1000)},
                                  {"out_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 21);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 3);
    // dlog_setlevel((0, 3, 0));
}

TEST_F(UniqueConsecutiveTiling, unique_consecutive_testcase_002)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{1280}, {1280}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("UniqueConsecutive");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct UniqueConsecutiveCompileInfo {
        int32_t aivCoreNum_ = 0;
        int32_t sysWorkspaceSize_ = 0;
        int64_t ubSize_ = 0;
        int32_t vecRegSize_ = 0;
        int32_t blockSize_ = 0;
    };
    UniqueConsecutiveCompileInfo compile_info;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->gen_simplifiedkey;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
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

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&input_shape, &input_shape, &input_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"return_idx", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1000)},
                                  {"out_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 20);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 3);
    // dlog_setlevel((0, 3, 0));
}

TEST_F(UniqueConsecutiveTiling, unique_consecutive_testcase_003)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{10}, {10}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("UniqueConsecutive");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct UniqueConsecutiveCompileInfo {
        int32_t aivCoreNum_ = 0;
        int32_t sysWorkspaceSize_ = 0;
        int64_t ubSize_ = 0;
        int32_t vecRegSize_ = 0;
        int32_t blockSize_ = 0;
    };
    UniqueConsecutiveCompileInfo compile_info;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->gen_simplifiedkey;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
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

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&input_shape, &input_shape, &input_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"return_idx", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1000)},
                                  {"out_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(9)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 11);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 1);
    // dlog_setlevel((0, 3, 0));
}

// iter2 A2: TilingKey branch full coverage. Field layout of UniqueConsecutiveTilingData (all int64_t, see
// unique_consecutive_tiling_arch35.h BEGIN_TILING_DATA_DEF):
// f[0]=totalSize f[1]=useCoreNums f[2]=tileLengthPerCore f[3]=tileLengthTailCore f[4]=adjUbTileLength
// f[5]=valueQueueSize f[6]=countQueueSize f[7]=idxQueueSize f[8]=collectingCntBufSize f[9]=offsetCntBufSize
// f[10]=prevIdxBufSize f[11]=shapeBufSize
// UT platform (compile_info_string): UB_SIZE=245760, CORE_NUM=64, blockSize=32 (GetUbBlockSize), BF16 x.
// int32 count (out_idx=3): byteSize=12, tileLength=(245760-1280)/12=20373, adjUbTileLength=20368,
// valueQueueSize=40736, countQueueSize=idxQueueSize=81472, collectingCnt/offsetCnt=512, prevIdx=32, shapeBuf=224.
TEST_F(UniqueConsecutiveTiling, unique_consecutive_testcase_004)
{
    // TilingKey 10: single core (totalSize <= 1024/dtypeSize) + return_counts=false
    gert::StorageShape input_shape = {{100}, {100}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("UniqueConsecutive");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct UniqueConsecutiveCompileInfo {
        int32_t aivCoreNum_ = 0;
        int32_t sysWorkspaceSize_ = 0;
        int64_t ubSize_ = 0;
        int32_t vecRegSize_ = 0;
        int32_t blockSize_ = 0;
    };
    UniqueConsecutiveCompileInfo compile_info;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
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

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&input_shape, &input_shape, &input_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"return_idx", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1000)},
                                  {"out_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 10);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 1);

    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    EXPECT_EQ(raw_tiling_data->GetDataSize(), static_cast<size_t>(12 * sizeof(int64_t)));
    const int64_t* f = reinterpret_cast<const int64_t*>(raw_tiling_data->GetData());
    EXPECT_EQ(f[0], 100);   // totalSize
    EXPECT_EQ(f[1], 1);     // useCoreNums (single core)
    EXPECT_EQ(f[2], 512);   // tileLengthPerCore == maxSingleCoreElements = 1024/2
    EXPECT_EQ(f[3], 100);   // tileLengthTailCore == totalSize
    EXPECT_EQ(f[4], 20368); // adjUbTileLength (int32 count UB layout)
    EXPECT_EQ(f[5], 40736); // valueQueueSize
    EXPECT_EQ(f[6], 81472); // countQueueSize
    EXPECT_EQ(f[7], 81472); // idxQueueSize
    EXPECT_EQ(f[8], 512);   // collectingCntBufSize = 64 cores * 8B
    EXPECT_EQ(f[9], 512);   // offsetCntBufSize
    EXPECT_EQ(f[10], 32);   // prevIdxBufSize = blockSize
    EXPECT_EQ(f[11], 224);  // shapeBufSize = CeilAlign(27*8, 32), >= 216B for 27-slot shape_out writeback
}

// iter2 A2: TilingKey 666 empty-kernel branch, totalSize == 0. Host tiling derives from shape only, no real
// tensor allocation. Kernel side (unique_consecutive_apt.cpp TILING_KEY_IS(666)) only runs CopyOutEmptyShape
// (27-slot all-zero-dim shape_out writeback) and consumes no other tiling fields.
TEST_F(UniqueConsecutiveTiling, unique_consecutive_testcase_005)
{
    gert::StorageShape input_shape = {{0}, {0}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("UniqueConsecutive");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct UniqueConsecutiveCompileInfo {
        int32_t aivCoreNum_ = 0;
        int32_t sysWorkspaceSize_ = 0;
        int64_t ubSize_ = 0;
        int32_t vecRegSize_ = 0;
        int32_t blockSize_ = 0;
    };
    UniqueConsecutiveCompileInfo compile_info;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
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

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&input_shape, &input_shape, &input_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"return_idx", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1000)},
                                  {"out_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 666);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 1);

    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    const int64_t* f = reinterpret_cast<const int64_t*>(raw_tiling_data->GetData());
    EXPECT_EQ(f[0], 0); // totalSize == 0 triggers empty-kernel key 666 regardless of return_counts
    EXPECT_EQ(f[1], 0); // useCoreNums stays 0 (CeilDiv(0, 512)); blockDim is normalized to 1
}

// iter2 A2: isInt64_ boundary pair, lower side. totalSize == INT32_MAX (2147483647) does NOT exceed int32
// range, isInt64_ = false, multi-core + return_counts -> TilingKey 21 (int32 count path, no B64 degrade).
TEST_F(UniqueConsecutiveTiling, unique_consecutive_testcase_006)
{
    gert::StorageShape input_shape = {{2147483647}, {2147483647}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("UniqueConsecutive");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct UniqueConsecutiveCompileInfo {
        int32_t aivCoreNum_ = 0;
        int32_t sysWorkspaceSize_ = 0;
        int64_t ubSize_ = 0;
        int32_t vecRegSize_ = 0;
        int32_t blockSize_ = 0;
    };
    UniqueConsecutiveCompileInfo compile_info;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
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

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&input_shape, &input_shape, &input_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"return_idx", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1000)},
                                  {"out_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 21);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 64);

    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    const int64_t* f = reinterpret_cast<const int64_t*>(raw_tiling_data->GetData());
    EXPECT_EQ(f[0], 2147483647); // totalSize == INT32_MAX, isInt64_ boundary lower side
    EXPECT_EQ(f[1], 64);         // useCoreNums saturated to aivCoreNum
    EXPECT_EQ(f[2], 33554432);   // tileLengthPerCore = CeilDiv(2147483647, 64)
    EXPECT_EQ(f[3], 33554431);   // tileLengthTailCore = 2147483647 - 63 * 33554432
    EXPECT_GT(f[4], 0);          // adjUbTileLength still int32-count UB layout
}

// iter2 A2: TilingKey 22 upper side of the isInt64_ boundary pair. totalSize == 2147483648 (> INT32_MAX) sets
// isInt64_ = true, multi-core + return_counts -> TilingKey 22, which dispatches the int64-count B64
// even-merge specialization on kernel side (unique_consecutive_apt.cpp TILING_KEY_IS(22): MultiCore kernel,
// COUNT_OUT=true, ISINT64=true). Host UT only derives tiling from shape, no real tensor allocation.
TEST_F(UniqueConsecutiveTiling, unique_consecutive_testcase_007)
{
    gert::StorageShape input_shape = {{2147483648}, {2147483648}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("UniqueConsecutive");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct UniqueConsecutiveCompileInfo {
        int32_t aivCoreNum_ = 0;
        int32_t sysWorkspaceSize_ = 0;
        int64_t ubSize_ = 0;
        int32_t vecRegSize_ = 0;
        int32_t blockSize_ = 0;
    };
    UniqueConsecutiveCompileInfo compile_info;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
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

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&input_shape, &input_shape, &input_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"return_idx", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1000)},
                                  {"out_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(9)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 22);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 64);

    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    const int64_t* f = reinterpret_cast<const int64_t*>(raw_tiling_data->GetData());
    EXPECT_EQ(f[0], 2147483648); // totalSize > INT32_MAX, isInt64_ = true -> key 22 (B64 specialization)
    EXPECT_EQ(f[1], 64);         // useCoreNums saturated to aivCoreNum
    EXPECT_EQ(f[2], 33554432);   // tileLengthPerCore = CeilDiv(2147483648, 64)
    EXPECT_EQ(f[3], 33554432);   // tileLengthTailCore (exact division)
    EXPECT_EQ(f[4], 12224);      // adjUbTileLength (int64 count UB layout: byteSize=20)
    EXPECT_EQ(f[5], 24448);      // valueQueueSize
    EXPECT_EQ(f[6], 97792);      // countQueueSize
    EXPECT_EQ(f[7], 97792);      // idxQueueSize
    // long-tile layout: per-core tile exceeds one UB tile (ubTileLength = adjUbTileLength - 1), so kernel-side
    // ubLoops = CEIL_DIV(coreTileLength, ubTileLength) - 1 > 0 (multi-tile iterate + tail-tile head-pad path)
    EXPECT_GT(f[2], f[4] - 1);
}

// iter2 A2 handover item 1: "short tile multi-core head pad" tiling-layer equivalent assertion. Host UT cannot
// run the kernel; the equivalent host-side condition of kernel head-pad ownership
// (unique_consecutive_multi_core_kernel.h: isHeadTile = (coreIdx_ == 0 && ubLoops == 0), where
// ubLoops = CEIL_DIV(coreTileLength, ubTileLength) - 1 and ubTileLength = adjUbTileLength - 1) is that every
// core's tile length <= adjUbTileLength - 1, i.e. each core has a single (first) tile, so the first core's
// only tile owns the head pad SetValue(0, x[0]).
// Handover item 2 (shape_out per-slot writeback buffer): shapeBufSize covers SHAPE_LEN(27) * sizeof(uint64_t)
// = 216B, the kernel-side prerequisite for the final core's 27-slot shape_out per-slot writeback.
TEST_F(UniqueConsecutiveTiling, unique_consecutive_testcase_008)
{
    gert::StorageShape input_shape = {{1025}, {1025}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("UniqueConsecutive");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct UniqueConsecutiveCompileInfo {
        int32_t aivCoreNum_ = 0;
        int32_t sysWorkspaceSize_ = 0;
        int64_t ubSize_ = 0;
        int32_t vecRegSize_ = 0;
        int32_t blockSize_ = 0;
    };
    UniqueConsecutiveCompileInfo compile_info;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("UniqueConsecutive")->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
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

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&input_shape, &input_shape, &input_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"return_idx", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1000)},
                                  {"out_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 21);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 3);

    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    const int64_t* f = reinterpret_cast<const int64_t*>(raw_tiling_data->GetData());
    EXPECT_EQ(f[0], 1025); // totalSize
    EXPECT_EQ(f[1], 3);    // useCoreNums = CeilDiv(1025, 512), multi-core
    EXPECT_EQ(f[2], 512);  // tileLengthPerCore
    EXPECT_EQ(f[3], 1);    // tileLengthTailCore = 1025 - 2*512, final core owns a 1-element tile
    // short-tile head-pad equivalent condition: every core's tile (512/512/1) <= ubTileLength(=f[4]-1),
    // so kernel-side ubLoops == 0 on all cores and the first core's single tile owns the head pad x[0]
    EXPECT_GE(f[4] - 1, f[2]);
    EXPECT_GE(f[4] - 1, f[3]);
    EXPECT_EQ(f[4], 20368); // adjUbTileLength (int32 count UB layout)
    // shape_out per-slot writeback buffer: shapeBufSize (bytes) covers 27 uint64 slots (3 outputs x (dim num
    // + 8 axis info)), prerequisite of final-core per-slot shape_out writeback incl. dim0=K slots 1/10/19
    EXPECT_EQ(f[11], 224);
    EXPECT_GE(f[11], static_cast<int64_t>(27 * sizeof(int64_t)));
}
