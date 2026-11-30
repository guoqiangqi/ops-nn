/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * SparseApplyRMSProp Tiling 错误码负向用例:
 * 通过真实注册 tiling 回调触发参数错误, 断言 ErrorManager 唯一首错、精确正式码与字段。
 * 整改对应: op_host/arch35/sparse_apply_rms_prop_tiling.cpp 泛化 OP_LOGE ->
 * EZ0009/EZ0015 正式语义宏(负维/溢出), 外层包装改 OP_LOGE_WITHOUT_REPORT 透传。
 */

#include <gtest/gtest.h>

#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "base/err_mgr.h"
#include "../../../../op_kernel/arch35/sparse_apply_rms_prop_tiling_data.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class TestSparseApplyRMSPropErrorCodeTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TestSparseApplyRMSPropErrorCodeTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "TestSparseApplyRMSPropErrorCodeTiling TearDown" << std::endl; }
};

static void InitPlatForm(fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                         map<string, string>& socVersion)
{
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    GetPlatFormInfos(compile_info_string.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    platFormInfo.Init();
}

struct SparseApplyRMSPropUtCompileInfo {};

struct ErrorCodeTilingArgs {
    std::initializer_list<int64_t> varShape;
    std::initializer_list<int64_t> gradShape;
    std::initializer_list<int64_t> indicesShape;
    ge::DataType tensorDtype;
    ge::DataType indicesDtype;
    ge::Format inputFormat;
};

static ge::graphStatus RunSparseApplyRMSPropTiling(const ErrorCodeTilingArgs& args)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    std::string opType("SparseApplyRMSProp");
    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    if (tiling_func == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    std::initializer_list<int64_t> scalarShape = {1};
    gert::StorageShape varStorage = {args.varShape, args.varShape};
    gert::StorageShape msStorage = {args.varShape, args.varShape};
    gert::StorageShape momStorage = {args.varShape, args.varShape};
    gert::StorageShape lrStorage = {scalarShape, scalarShape};
    gert::StorageShape rhoStorage = {scalarShape, scalarShape};
    gert::StorageShape momentumStorage = {scalarShape, scalarShape};
    gert::StorageShape epsilonStorage = {scalarShape, scalarShape};
    gert::StorageShape gradStorage = {args.gradShape, args.gradShape};
    gert::StorageShape indicesStorage = {args.indicesShape, args.indicesShape};

    SparseApplyRMSPropUtCompileInfo compileInfo;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(9, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&varStorage, &msStorage, &momStorage, &lrStorage, &rhoStorage, &momentumStorage,
                                    &epsilonStorage, &gradStorage, &indicesStorage})
                      .OutputShapes({&varStorage, &msStorage, &momStorage})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, args.tensorDtype, args.inputFormat, args.inputFormat)  // var
                      .NodeInputTd(1, args.tensorDtype, args.inputFormat, args.inputFormat)  // ms
                      .NodeInputTd(2, args.tensorDtype, args.inputFormat, args.inputFormat)  // mom
                      .NodeInputTd(3, args.tensorDtype, args.inputFormat, args.inputFormat)  // lr
                      .NodeInputTd(4, args.tensorDtype, args.inputFormat, args.inputFormat)  // rho
                      .NodeInputTd(5, args.tensorDtype, args.inputFormat, args.inputFormat)  // momentum
                      .NodeInputTd(6, args.tensorDtype, args.inputFormat, args.inputFormat)  // epsilon
                      .NodeInputTd(7, args.tensorDtype, args.inputFormat, args.inputFormat)  // grad
                      .NodeInputTd(8, args.indicesDtype, args.inputFormat, args.inputFormat) // indices
                      .NodeOutputTd(0, args.tensorDtype, args.inputFormat, args.inputFormat) // var
                      .NodeOutputTd(1, args.tensorDtype, args.inputFormat, args.inputFormat) // ms
                      .NodeOutputTd(2, args.tensorDtype, args.inputFormat, args.inputFormat) // mom
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    return tiling_func(tiling_context);
}

static void ResetErrMgr()
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    auto context = error_message::GetErrMgrContext();
    context.work_stream_id = 1U;
    error_message::SetErrMgrContext(context);
    (void)error_message::GetErrMgrRawErrorMessages();
}

static std::string ArgValue(const error_message::ErrMsgRawItem* item, const std::string& key)
{
    for (size_t i = 0; i < item->args_key.size() && i < item->args_value.size(); ++i) {
        if (item->args_key[i] != nullptr && key == item->args_key[i].get()) {
            return item->args_value[i] != nullptr ? item->args_value[i].get() : "";
        }
    }
    return "";
}

// 负向 1: var 含负维 -> EZ0009 单首错(内层 GetShapeInfo formal 宏), 外层不得追加第二个条目。
TEST_F(TestSparseApplyRMSPropErrorCodeTiling, sparse_apply_rms_prop_negative_dim_single_ez0009)
{
    ResetErrMgr();
    ErrorCodeTilingArgs args{/*var=*/{4, -1}, /*grad=*/{2, -1}, /*indices=*/{2},
                             ge::DT_FLOAT,    ge::DT_INT32,     ge::FORMAT_ND};
    auto status = RunSparseApplyRMSPropTiling(args);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_EQ(std::string(errors[0].error_id.get()), "EZ0009");
    EXPECT_EQ(ArgValue(&errors[0], "param_name"), "var");
    EXPECT_NE(ArgValue(&errors[0], "reason").find("negative"), std::string::npos);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 负向 2: innerDim 乘法溢出 int64 -> EZ0009 单首错。
TEST_F(TestSparseApplyRMSPropErrorCodeTiling, sparse_apply_rms_prop_innerdim_overflow_single_ez0009)
{
    ResetErrMgr();
    ErrorCodeTilingArgs args{/*var=*/{1, 4611686018427387904L, 4},
                             /*grad=*/{2, 4611686018427387904L, 4},
                             /*indices=*/{2},
                             ge::DT_FLOAT,
                             ge::DT_INT32,
                             ge::FORMAT_ND};
    auto status = RunSparseApplyRMSPropTiling(args);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_EQ(std::string(errors[0].error_id.get()), "EZ0009");
    EXPECT_EQ(ArgValue(&errors[0], "param_name"), "var");
    EXPECT_NE(ArgValue(&errors[0], "reason").find("overflows int64"), std::string::npos);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 负向 3: totalIndices * innerDim 溢出 int64 -> EZ0015 单首错(param_name=indices)。
TEST_F(TestSparseApplyRMSPropErrorCodeTiling, sparse_apply_rms_prop_totalwork_overflow_single_ez0015)
{
    ResetErrMgr();
    ErrorCodeTilingArgs args{/*var=*/{2, 4611686018427387904L},
                             /*grad=*/{3, 4611686018427387904L},
                             /*indices=*/{3},
                             ge::DT_FLOAT,
                             ge::DT_INT32,
                             ge::FORMAT_ND};
    auto status = RunSparseApplyRMSPropTiling(args);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_EQ(std::string(errors[0].error_id.get()), "EZ0015");
    EXPECT_EQ(ArgValue(&errors[0], "param_name"), "indices");
    EXPECT_NE(ArgValue(&errors[0], "reason").find("overflows int64"), std::string::npos);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
