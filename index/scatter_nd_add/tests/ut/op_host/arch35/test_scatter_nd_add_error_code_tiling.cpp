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
 * ScatterNdAdd Tiling 错误码负向用例:
 * 通过真实注册 tiling 回调(Tiling4ScatterNdAdd -> ScatterNdAddSimtTiling::DoTiling)触发参数错误,
 * 断言 ErrorManager 唯一首错、精确正式码与字段。
 * 整改对应: op_host/arch35/scatter_nd_add_tiling.cpp 外层重复上报改 OP_LOGE_WITHOUT_REPORT 透传;
 * 活路径(op_host/arch35/scatter_nd_add_tiling_base.cpp)平台/资源检查按范本保留单次内部上报。
 */

#include <gtest/gtest.h>

#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "base/err_mgr.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class TestScatterNdAddErrorCodeTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TestScatterNdAddErrorCodeTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "TestScatterNdAddErrorCodeTiling TearDown" << std::endl; }
};

static const char* SCATTER_ND_ADD_PLATFORM_JSON = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                      "CORE_NUM": 64}
                      })";

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// 与生产 ScatterCompileInfo 同布局(索引布局见 op_host/arch35/scatter_tiling_util.h)
struct ScatterNdAddUtCompileInfo {
    int64_t core_num;
    int64_t ub_size;
    int64_t var_size;
    int64_t indices_size;
    int64_t support_atomic;
};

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

// 输入: var(0) / indices(1) / updates(2), 输出 out(0) = var 同 shape。
static ge::graphStatus RunScatterNdAddTiling(const std::vector<int64_t>& varDims,
                                             const std::vector<int64_t>& indicesDims,
                                             const std::vector<int64_t>& updatesDims, ge::DataType varDtype,
                                             ge::DataType indicesDtype)
{
    std::string opType("ScatterNdAdd");
    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    if (tilingFunc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(SCATTER_ND_ADD_PLATFORM_JSON, socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    ScatterNdAddUtCompileInfo compileInfo{48, 253952, 4, 4, 1};

    auto varStorage = MakeStorageShape(varDims);
    auto indicesStorage = MakeStorageShape(indicesDims);
    auto updatesStorage = MakeStorageShape(updatesDims);
    auto outStorage = MakeStorageShape(varDims);

    gert::StorageFormat storageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::TensorV2 varTensor(varStorage, storageFormat, gert::TensorPlacement::kOnHost, varDtype, nullptr);
    gert::TensorV2 indicesTensor(indicesStorage, storageFormat, gert::TensorPlacement::kOnHost, indicesDtype, nullptr);
    gert::TensorV2 updatesTensor(updatesStorage, storageFormat, gert::TensorPlacement::kOnHost, varDtype, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&varTensor, &indicesTensor, &updatesTensor};

    auto param = gert::TilingData::CreateCap(8192);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(32);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(inputTensors)
                      .OutputShapes({&outStorage})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    return tilingFunc(ctx);
}

// 正向: 合法输入 tiling 成功且不产生任何 ErrorManager 上报。
TEST_F(TestScatterNdAddErrorCodeTiling, scatter_nd_add_valid_input_no_error_report)
{
    ResetErrMgr();
    auto status = RunScatterNdAddTiling({4, 8}, {2, 1}, {2, 8}, ge::DT_FLOAT, ge::DT_INT32);
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 负向 1: indices 最后一维(rankSize)超过 [1,7] -> EZ0026 单首错(VALUE_WITH_REASON)。
TEST_F(TestScatterNdAddErrorCodeTiling, scatter_nd_add_rank_size_out_of_range_single_ez0026)
{
    ResetErrMgr();
    auto status = RunScatterNdAddTiling({4, 8}, {2, 8}, {2, 8}, ge::DT_FLOAT, ge::DT_INT32);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_EQ(std::string(errors[0].error_id.get()), "EZ0026");
    EXPECT_EQ(ArgValue(&errors[0], "param_name"), "rankSize");
    EXPECT_NE(ArgValue(&errors[0], "reason").find("[1, 7]"), std::string::npos);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 负向 2: var shape size <= 0 -> EZ0015 单首错(SHAPESIZE_WITH_REASON, 内层 formal 宏首报)。
TEST_F(TestScatterNdAddErrorCodeTiling, scatter_nd_add_var_shape_size_non_positive_single_ez0015)
{
    ResetErrMgr();
    auto status = RunScatterNdAddTiling({0}, {1, 1}, {1}, ge::DT_FLOAT, ge::DT_INT32);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_EQ(std::string(errors[0].error_id.get()), "EZ0015");
    EXPECT_EQ(ArgValue(&errors[0], "param_name"), "var");
    EXPECT_NE(ArgValue(&errors[0], "reason").find("greater than 0"), std::string::npos);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
