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
 * InplaceApplyAdagradDA Tiling 错误码负向用例:
 * 通过真实注册 tiling 回调触发参数错误, 断言 ErrorManager 唯一首错、精确正式码与字段。
 * 整改对应: op_host/arch35/inplace_apply_adagrad_da_tiling_arch35.cpp 泛化 OP_LOGE ->
 * EZ0011/EZ0009/EZ0017/EZ0010/EZ0019/EZ0021 正式语义宏, 外层包装改 OP_LOGE_WITHOUT_REPORT 透传。
 */

#include <array>
#include <iostream>
#include <map>
#include <string>
#include "base/err_mgr.h"
#include "log/log.h"
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ge;
using namespace ut_util;
using namespace std;

namespace optiling {
struct InplaceApplyAdagradDACompileInfo {};
} // namespace optiling

class InplaceApplyAdagradDAErrorCodeTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyAdagradDA ErrorCode Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceApplyAdagradDA ErrorCode Tiling TearDown" << std::endl; }
};

static void ResetErrMgr()
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    // INTERNAL_MODE records against a work stream; the default id 0 is invalid,
    // so bind a stable non-zero id before observing the tiling call.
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

// 与 test_inplace_apply_adagrad_da_tiling.cpp 相同的注册回调获取与 faker 组装,
// 返回 tiling 回调的执行结果以便负向用例断言。
static ge::graphStatus RunTiling(ge::DataType varDtype, ge::DataType gsDtype, gert::StorageShape& varShape,
                                 gert::StorageShape& scalarShape, int32_t dtypeInputIndex = -1,
                                 ge::DataType inputDtype = ge::DT_UNDEFINED, gert::StorageShape* auxShape = nullptr,
                                 int32_t formatInputIndex = -1)
{
    std::string opType("InplaceApplyAdagradDA");
    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    if (tilingFunc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64}
    })";
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::InplaceApplyAdagradDACompileInfo compileInfo;

    auto param = gert::TilingData::CreateCap(8192);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(32);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    gert::StorageShape* effectiveAuxShape = auxShape == nullptr ? &varShape : auxShape;
    std::array<ge::DataType, 8> inputDtypes = {varDtype, varDtype, varDtype, varDtype,
                                               varDtype, varDtype, varDtype, gsDtype};
    if (dtypeInputIndex >= 0) {
        inputDtypes[static_cast<size_t>(dtypeInputIndex)] = inputDtype;
    }
    std::array<gert::StorageShape*, 8> inputShapes = {&varShape,    effectiveAuxShape, &varShape,    &varShape,
                                                      &scalarShape, &scalarShape,      &scalarShape, &scalarShape};
    std::array<ge::Format, 8> inputFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                              ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
    if (formatInputIndex >= 0) {
        inputFormats[static_cast<size_t>(formatInputIndex)] = ge::FORMAT_NCHW;
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(8, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({inputShapes[0], inputShapes[1], inputShapes[2], inputShapes[3], inputShapes[4],
                                    inputShapes[5], inputShapes[6], inputShapes[7]})
                      .OutputShapes({&varShape, &varShape, &varShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, inputDtypes[0], inputFormats[0], inputFormats[0])
                      .NodeInputTd(1, inputDtypes[1], inputFormats[1], inputFormats[1])
                      .NodeInputTd(2, inputDtypes[2], inputFormats[2], inputFormats[2])
                      .NodeInputTd(3, inputDtypes[3], inputFormats[3], inputFormats[3])
                      .NodeInputTd(4, inputDtypes[4], inputFormats[4], inputFormats[4])
                      .NodeInputTd(5, inputDtypes[5], inputFormats[5], inputFormats[5])
                      .NodeInputTd(6, inputDtypes[6], inputFormats[6], inputFormats[6])
                      .NodeInputTd(7, inputDtypes[7], inputFormats[7], inputFormats[7])
                      .NodeOutputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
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

// GetErrMgrRawErrorMessages 为取出即消费语义: 一次取出后复用同一 vector 断言字段。
// gtest ASSERT_* 只能用于 void 函数, 故经 out 参数交出消息供调用方断言字段。
static void AssertSingleFormalError(const std::string& expectedCode,
                                    std::vector<error_message::ErrMsgRawItem>& errorsOut)
{
    auto errors = error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(errors.size(), 1U);
    if (errors.size() == 1U) {
        EXPECT_NE(errors[0].error_id, nullptr);
        if (errors[0].error_id != nullptr) {
            EXPECT_EQ(std::string(errors[0].error_id.get()), expectedCode);
        }
    }
    errorsOut = std::move(errors);
}

// 负向 1: var dtype 不支持 -> EZ0019 单首错; 外层包装不得追加第二个 ErrorManager 条目。
TEST_F(InplaceApplyAdagradDAErrorCodeTilingTest, tiling_var_dtype_invalid_single_ez0019)
{
    ResetErrMgr();
    gert::StorageShape varShape = {{1024}, {1024}};
    gert::StorageShape scalarShape = {{1}, {1}};
    // rank 超限会先触发, 因此用合法 rank 的非法 dtype。
    auto status = RunTiling(ge::DT_INT32, ge::DT_INT32, varShape, scalarShape);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    std::vector<error_message::ErrMsgRawItem> errors;
    AssertSingleFormalError("EZ0019", errors);
    if (errors.size() == 1U) {
        EXPECT_EQ(ArgValue(&errors[0], "param_name"), "var");
        EXPECT_EQ(ArgValue(&errors[0], "incorrect_dtype"), "DT_INT32");
        EXPECT_EQ(ArgValue(&errors[0], "correct_dtype"), "FLOAT or FLOAT16");
    }
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 负向 2: 输入 format 非 ND -> EZ0017 单首错。
TEST_F(InplaceApplyAdagradDAErrorCodeTilingTest, tiling_input_format_not_nd_single_ez0017)
{
    ResetErrMgr();
    gert::StorageShape varShape = {{1024}, {1024}};
    gert::StorageShape scalarShape = {{1}, {1}};
    auto status = RunTiling(ge::DT_FLOAT, ge::DT_INT32, varShape, scalarShape, -1, ge::DT_UNDEFINED, nullptr, 0);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    std::vector<error_message::ErrMsgRawItem> errors;
    AssertSingleFormalError("EZ0017", errors);
    if (errors.size() == 1U) {
        EXPECT_EQ(ArgValue(&errors[0], "param_name"), "var");
        EXPECT_NE(ArgValue(&errors[0], "incorrect_format").find("NCHW"), std::string::npos);
        EXPECT_EQ(ArgValue(&errors[0], "correct_format"), "ND");
    }
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 负向 3: tensor 输入 shape 与 var 不一致 -> EZ0010 单首错。
TEST_F(InplaceApplyAdagradDAErrorCodeTilingTest, tiling_shape_mismatch_single_ez0010)
{
    ResetErrMgr();
    gert::StorageShape varShape = {{8, 16}, {8, 16}};
    gert::StorageShape mismatchShape = {{8, 32}, {8, 32}};
    gert::StorageShape scalarShape = {{1}, {1}};
    auto status = RunTiling(ge::DT_FLOAT, ge::DT_INT32, varShape, scalarShape, -1, ge::DT_UNDEFINED, &mismatchShape);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    std::vector<error_message::ErrMsgRawItem> errors;
    AssertSingleFormalError("EZ0010", errors);
    if (errors.size() == 1U) {
        EXPECT_EQ(ArgValue(&errors[0], "param_names"), "gradient_accumulator, var");
        EXPECT_EQ(ArgValue(&errors[0], "incorrect_shapes"), "[8, 32], [8, 16]");
        EXPECT_NE(ArgValue(&errors[0], "reason").find("var shape"), std::string::npos);
    }
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 负向 4: 标量输入 shape 非 []/[1] -> EZ0009 单首错。
TEST_F(InplaceApplyAdagradDAErrorCodeTilingTest, tiling_scalar_shape_invalid_single_ez0009)
{
    ResetErrMgr();
    gert::StorageShape varShape = {{1024}, {1024}};
    gert::StorageShape badScalarShape = {{2}, {2}}; // lr(4) 必须为 [] 或 [1]
    gert::StorageShape scalarShape = {{1}, {1}};
    (void)scalarShape;
    auto status = RunTiling(ge::DT_FLOAT, ge::DT_INT32, varShape, badScalarShape);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    std::vector<error_message::ErrMsgRawItem> errors;
    AssertSingleFormalError("EZ0009", errors);
    if (errors.size() == 1U) {
        EXPECT_EQ(ArgValue(&errors[0], "param_name"), "lr");
        EXPECT_EQ(ArgValue(&errors[0], "incorrect_shape"), "[2]");
        EXPECT_NE(ArgValue(&errors[0], "reason").find("Scalar inputs"), std::string::npos);
    }
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
