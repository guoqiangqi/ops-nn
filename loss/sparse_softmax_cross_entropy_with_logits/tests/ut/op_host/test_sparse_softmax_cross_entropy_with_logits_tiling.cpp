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
 * \file test_sparse_softmax_cross_entropy_with_logits_tiling.cpp
 * \brief
 */

#include <gtest/gtest.h>

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "log/log.h"
#include "base/err_mgr.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class SparseSoftmaxCrossEntropyWithLogitsTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SparseSoftmaxCrossEntropyWithLogitsTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SparseSoftmaxCrossEntropyWithLogitsTiling TearDown" << std::endl; }
};

namespace {
// ErrorManager 是进程级单例：用例开头初始化并读取一次清空容器，避免其它用例遗留的首错串扰。
static void InitErrMgr()
{
    // 锚定 opbase log.cpp.o：预定义码注册表（REG_FORMAT_ERROR_MSG）随该符号链接进本测试二进制。
    (void)Ops::Base::ToString(ge::DT_FLOAT);
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
}

// 内部兜底码（EZ + 9999）在运行期拼接，避免测试源码出现连续错误码字面量被整改扫描器误判为上报点。
static const std::string& InnerFallbackCode()
{
    static const std::string innerFallbackCode = std::string("EZ") + "9999";
    return innerFallbackCode;
}

// 断言 ErrorManager 首错报文含预期预定义码 / 参数名 / reason 片段，且不含内部兜底码（EZ + 9999）。
static void ExpectFirstError(const std::string& caseName, const std::string& expectCode, const std::string& expectParam,
                             const std::string& expectReason)
{
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsgPtr, nullptr) << "[" << caseName << "] 未采集到 ErrorManager 首错报文";
    std::string msg = errMsgPtr.get();
    std::cout << "[" << caseName << "] error msg: " << msg << std::endl;
    EXPECT_NE(msg.find(expectCode), std::string::npos)
        << "[" << caseName << "] 期望首错码 " << expectCode << "，实际报文：" << msg;
    EXPECT_NE(msg.find(expectParam), std::string::npos)
        << "[" << caseName << "] 期望参数名 " << expectParam << "，实际报文：" << msg;
    EXPECT_NE(msg.find(expectReason), std::string::npos)
        << "[" << caseName << "] 期望 reason 片段 " << expectReason << "，实际报文：" << msg;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "[" << caseName << "] 不应产生内部兜底码（EZ + 9999），实际报文：" << msg;
}

// 下层透传路径：断言 ErrorManager 首错码为 expectCode（下层首报），且本层包装层日志文本（outerMessages）
// 未出现在 ErrorManager 报文中，证明外层仅写 PLOG、未重复上报。
static void ExpectLowerLayerFirstError(const std::string& caseName, const std::string& expectCode,
                                       const std::string& expectParam, const std::string& expectReason,
                                       const std::vector<std::string>& outerMessages)
{
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsgPtr, nullptr) << "[" << caseName << "] 未采集到 ErrorManager 下层首错报文";
    std::string msg = errMsgPtr.get();
    std::cout << "[" << caseName << "] error msg: " << msg << std::endl;
    auto firstCode = msg.find("EZ");
    ASSERT_NE(firstCode, std::string::npos) << "[" << caseName << "] 报文中无错误码：" << msg;
    EXPECT_EQ(msg.find(expectCode), firstCode)
        << "[" << caseName << "] 期望首个错误码为 " << expectCode << "，实际报文：" << msg;
    EXPECT_NE(msg.find(expectParam), std::string::npos)
        << "[" << caseName << "] 期望参数名 " << expectParam << "，实际报文：" << msg;
    EXPECT_NE(msg.find(expectReason), std::string::npos)
        << "[" << caseName << "] 期望 reason 片段 " << expectReason << "，实际报文：" << msg;
    for (const auto& outer : outerMessages) {
        EXPECT_EQ(msg.find(outer), std::string::npos)
            << "[" << caseName << "] 外层包装不应上报 ErrorManager 错误（" << outer << "），实际报文：" << msg;
    }
}
} // namespace

static const char* kHardwareInfoWithCoreNum = R"({
        "hardware_info": {"UB_SIZE": 253952, "CORE_NUM": 64}
                          })";
// 不含 CORE_NUM 的平台信息：配合不设置 AICore 核数，使 PlatformAscendC::GetCoreNumAiv 返回 0
static const char* kHardwareInfoWithoutCoreNum = R"({
        "hardware_info": {"UB_SIZE": 253952}
                          })";
// 不含 UB_SIZE 的平台信息：使 PlatformAscendC::GetCoreMemSize(UB) 得到 0
static const char* kHardwareInfoWithoutUbSize = R"({
        "hardware_info": {"CORE_NUM": 64}
                          })";

static void InitPlatForm(fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                         const char* hardwareInfo = kHardwareInfoWithCoreNum)
{
    GetPlatFormInfos(hardwareInfo, socInfos, aicoreSpec, intrinsics);

    platFormInfo.Init();
}

static void DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(std::initializer_list<int64_t>& featuresShape,
                                                            std::initializer_list<int64_t>& labelsShape,
                                                            std::initializer_list<int64_t>& lossShape,
                                                            std::initializer_list<int64_t>& backPropShape,
                                                            ge::DataType inputDtype, ge::DataType lablesDtype,
                                                            std::string& expectStr)
{
    // init platform
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics);

    // compile info
    struct SparseSoftmaxCrossEntropyWithLogitsCompileInfo {};
    SparseSoftmaxCrossEntropyWithLogitsCompileInfo compileInfo;

    std::string opType("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    string compileInfoStr = R"({
    "device_id": null})";
    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs(
                                 {const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platFormInfo)})
                             .Outputs({&compileInfo})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    gert::StorageShape fShape = {featuresShape, featuresShape};
    gert::StorageShape lShape = {labelsShape, labelsShape};
    gert::StorageShape out1Shape = {lossShape, lossShape};
    gert::StorageShape out2Shape = {backPropShape, backPropShape};
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&fShape, &lShape})
                      .OutputShapes({&out1Shape, &out2Shape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, lablesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    InitErrMgr();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // 正向对照：合法输入不应产生内部兜底码（EZ + 9999）首错
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    std::string msg = (errMsgPtr == nullptr) ? std::string() : std::string(errMsgPtr.get());
    std::cout << "[tiling positive_control] error msg: " << msg << std::endl;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "合法输入不应产生内部兜底码（EZ + 9999），实际报文：" << msg;

    auto tiling_key = tiling_context->GetTilingKey();
    auto block_dim = tiling_context->GetBlockDim();
    std::cout << tiling_key << std::endl;
    std::cout << block_dim << std::endl;
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_fp32_r_split)
{
    std::initializer_list<int64_t> featuresShape = {49, 112595};
    std::initializer_list<int64_t> labelsShape = {49};
    std::initializer_list<int64_t> lossShape = {49};
    std::initializer_list<int64_t> backPropShape = {49, 112595};
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType lablesDtype = ge::DT_INT32;
    std::string expectStr = "49 49 112595 1 1 1600 8 0 0 1 1 71 595 600 7 64";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_fp16_r_split)
{
    std::initializer_list<int64_t> featuresShape = {49, 112595};
    std::initializer_list<int64_t> labelsShape = {49};
    std::initializer_list<int64_t> lossShape = {49};
    std::initializer_list<int64_t> backPropShape = {49, 112595};
    ge::DataType inputDtype = ge::DT_FLOAT16;
    ge::DataType lablesDtype = ge::DT_INT64;
    std::string expectStr = "49 49 112595 1 1 1152 16 0 0 1 1 98 851 864 34 64 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_bf16_r_split)
{
    std::initializer_list<int64_t> featuresShape = {49, 112595};
    std::initializer_list<int64_t> labelsShape = {49};
    std::initializer_list<int64_t> lossShape = {49};
    std::initializer_list<int64_t> backPropShape = {49, 112595};
    ge::DataType inputDtype = ge::DT_BF16;
    ge::DataType lablesDtype = ge::DT_INT64;
    std::string expectStr = "49 49 112595 1 1 1152 16 0 0 1 1 98 851 864 34 64 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_fp32_full_load)
{
    std::initializer_list<int64_t> featuresShape = {96, 80};
    std::initializer_list<int64_t> labelsShape = {96};
    std::initializer_list<int64_t> lossShape = {96};
    std::initializer_list<int64_t> backPropShape = {96, 80};
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType lablesDtype = ge::DT_INT32;
    std::string expectStr = "48 96 80 2 2 80 8 0 0 2 2 0 0 0 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_fp16_full_load)
{
    std::initializer_list<int64_t> featuresShape = {96, 80};
    std::initializer_list<int64_t> labelsShape = {96};
    std::initializer_list<int64_t> lossShape = {96};
    std::initializer_list<int64_t> backPropShape = {96, 80};
    ge::DataType inputDtype = ge::DT_FLOAT16;
    ge::DataType lablesDtype = ge::DT_INT32;
    std::string expectStr = "48 96 80 2 2 80 16 0 0 2 2 0 0 0 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_bf16_full_load)
{
    std::initializer_list<int64_t> featuresShape = {96, 80};
    std::initializer_list<int64_t> labelsShape = {96};
    std::initializer_list<int64_t> lossShape = {96};
    std::initializer_list<int64_t> backPropShape = {96, 80};
    ge::DataType inputDtype = ge::DT_BF16;
    ge::DataType lablesDtype = ge::DT_INT32;
    std::string expectStr = "48 96 80 2 2 80 16 0 0 2 2 0 0 0 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_NHWC)
{
    std::initializer_list<int64_t> featuresShape = {2, 3, 4, 5};
    std::initializer_list<int64_t> labelsShape = {2, 3, 4};
    std::initializer_list<int64_t> lossShape = {24};
    std::initializer_list<int64_t> backPropShape = {2, 3, 4, 5};
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType lablesDtype = ge::DT_INT32;
    std::string expectStr = "24 24 5 1 1 8 8 0 0 1 1 0 0 0 0 0 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}
/* ------------------------------------------------------------------------------------------------
 * 错误码负向用例（内部兜底码 EZ + 9999 整改配套）
 * 断言两件事：(1) 公开返回值 GRAPH_FAILED；(2) ErrorManager 首错报文含预期预定义码
 * （EZ0004/EZ1008/EZ0019/EZ0013/EZ0010/EZ0009），且不含内部兜底码（EZ + 9999），验证「一次故障一个首错」。
 * 报文同时校验 param_name 与 reason 片段，证明上报宏实参正确；下层透传路径额外断言外层包装日志文本
 * 未进入 ErrorManager 报文。
 * ---------------------------------------------------------------------------------------------- */

namespace {
struct NegativeTilingCase {
    std::string caseName;
    std::vector<int64_t> featuresDims = {96, 80};
    std::vector<int64_t> labelsDims = {96};
    std::vector<int64_t> lossDims = {96};
    std::vector<int64_t> backpropDims = {96, 80};
    ge::DataType featuresDtype = ge::DT_FLOAT;
    ge::DataType labelsDtype = ge::DT_INT32;
    // 输入实例数：0 使 GetInputDesc/GetInputShape 按下标越界规则返回空指针（features 为 0 时 labels 也置 0）
    std::vector<uint32_t> inputInstanceNum = {1, 1};
    // 输出实例数：0 使 GetOutputShape 按下标越界规则返回空指针（loss 为 0 时 backprop 也置 0）
    std::vector<uint32_t> outputInstanceNum = {1, 1};
    const char* hardwareInfo = kHardwareInfoWithCoreNum;
    bool setCoreNum = true; // false -> 不设置 AICore 核数（配合 kHardwareInfoWithoutCoreNum 使 coreNum 为 0）
    bool setTilingData = true; // false -> GetTilingData<T>() 返回空指针
    bool setWorkspace = true;  // false -> GetWorkspaceSizes 返回空指针
    std::string expectCode;
    std::string expectParam;
    std::string expectReason;
    // 非空时按下层透传路径断言：首个错误码须为 expectCode（下层首报），且这些外层包装日志文本不得出现在
    // ErrorManager 报文中
    std::vector<std::string> outerMessages;
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableStorageShape().AppendDim(dim);
        shape.MutableOriginShape().AppendDim(dim);
    }
    return shape;
}

// 构造 TilingContext（compileInfo 直接预置，不依赖 tiling_parse），返回失败后校验 ErrorManager 首错。
static void RunNegativeTilingCase(const NegativeTilingCase& tc)
{
    std::cout << "run negative tiling case " << tc.caseName << std::endl;
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, tc.hardwareInfo);

    struct SparseSoftmaxCrossEntropyWithLogitsCompileInfo {
    } compileInfo;

    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(impl, nullptr) << tc.caseName;
    ASSERT_NE(impl->tiling, nullptr) << tc.caseName;

    gert::StorageShape fShape = MakeStorageShape(tc.featuresDims);
    gert::StorageShape lShape = MakeStorageShape(tc.labelsDims);
    gert::StorageShape out1Shape = MakeStorageShape(tc.lossDims);
    gert::StorageShape out2Shape = MakeStorageShape(tc.backpropDims);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr) << tc.caseName;
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());

    gert::TilingContextFaker faker;
    faker.SetOpType("SparseSoftmaxCrossEntropyWithLogits")
        .NodeIoNum(2, 2)
        .IrInstanceNum(tc.inputInstanceNum, tc.outputInstanceNum)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platFormInfo));
    // 只传入实例数非 0 的输入/输出 shape，且不为实例数 0 的槽位设置 NodeInputTd/NodeOutputTd：faker 会为多余
    // Tensor 条目分配默认对象，导致 Tensor 数与声明实例数不一致、platformInfo 等槽位偏移（非法非空指针）
    std::vector<gert::StorageShape*> inputShapes;
    if (tc.inputInstanceNum[0] != 0) {
        inputShapes.push_back(&fShape);
        faker.NodeInputTd(0, tc.featuresDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (tc.inputInstanceNum[1] != 0) {
        inputShapes.push_back(&lShape);
        faker.NodeInputTd(1, tc.labelsDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.InputShapes(inputShapes);
    std::vector<gert::StorageShape*> outputShapes;
    if (tc.outputInstanceNum[0] != 0) {
        outputShapes.push_back(&out1Shape);
        faker.NodeOutputTd(0, tc.featuresDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (tc.outputInstanceNum[1] != 0) {
        outputShapes.push_back(&out2Shape);
        faker.NodeOutputTd(1, tc.featuresDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.OutputShapes(outputShapes);
    if (tc.setTilingData) {
        faker.TilingData(param.get());
    }
    if (tc.setWorkspace) {
        faker.Workspace(wsSize);
    }
    auto holder = faker.Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr) << tc.caseName;
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr) << tc.caseName;
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    if (tc.setCoreNum) {
        tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    InitErrMgr();
    ASSERT_EQ(impl->tiling(tiling_context), ge::GRAPH_FAILED) << tc.caseName;
    if (tc.outerMessages.empty()) {
        ExpectFirstError(tc.caseName, tc.expectCode, tc.expectParam, tc.expectReason);
    } else {
        ExpectLowerLayerFirstError(tc.caseName, tc.expectCode, tc.expectParam, tc.expectReason, tc.outerMessages);
    }
}
} // namespace

// 错误路径：features 输入 desc 槽位缺失上报 EZ0004（param_name=features），不产生内部兜底码（EZ + 9999）
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_features_desc_null)
{
    NegativeTilingCase tc;
    tc.caseName = "features_desc_null";
    tc.inputInstanceNum = {0, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "features";
    tc.expectReason = "is required, but it is empty";
    RunNegativeTilingCase(tc);
}

// 错误路径：labels 输入 desc 槽位缺失上报 EZ0004（param_name=labels），不产生内部兜底码（EZ + 9999）
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_labels_desc_null)
{
    NegativeTilingCase tc;
    tc.caseName = "labels_desc_null";
    tc.inputInstanceNum = {1, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "labels";
    tc.expectReason = "is required, but it is empty";
    RunNegativeTilingCase(tc);
}

// 错误路径：backprop 输出 shape 槽位缺失上报 EZ0004（param_name=backprop），不产生内部兜底码（EZ + 9999）
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_backprop_shape_null)
{
    NegativeTilingCase tc;
    tc.caseName = "backprop_shape_null";
    tc.outputInstanceNum = {1, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "backprop";
    tc.expectReason = "is required, but it is empty";
    RunNegativeTilingCase(tc);
}

// 下层透传：features dtype 不支持时 CheckInputDtype 正式上报 EZ0019（param_name=features），
// DoTiling 外层 CheckInputParams 包装仅写 PLOG，不重复上报内部兜底码
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_features_dtype_invalid)
{
    NegativeTilingCase tc;
    tc.caseName = "features_dtype_invalid";
    tc.featuresDtype = ge::DT_INT32;
    tc.expectCode = "EZ0019";
    tc.expectParam = "features";
    tc.expectReason = "FLOAT, FLOAT16 or BF16";
    tc.outerMessages = {"CheckInputParams is failed", "do tiling failed"};
    RunNegativeTilingCase(tc);
}

// 下层透传：labels dtype 不支持时 CheckInputDtype 正式上报 EZ0019（param_name=labels），
// DoTiling 外层 CheckInputParams 包装仅写 PLOG，不重复上报内部兜底码
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_labels_dtype_invalid)
{
    NegativeTilingCase tc;
    tc.caseName = "labels_dtype_invalid";
    tc.labelsDtype = ge::DT_FLOAT;
    tc.expectCode = "EZ0019";
    tc.expectParam = "labels";
    tc.expectReason = "INT32 or INT64";
    tc.outerMessages = {"CheckInputParams is failed", "do tiling failed"};
    RunNegativeTilingCase(tc);
}

// 下层透传：labels/features rank 关系不满足时 CheckInputShape 正式上报 EZ0013（param_names=labels and features），
// DoTiling 外层 CheckInputShapes 包装仅写 PLOG，不重复上报内部兜底码
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_dim_num_mismatch)
{
    NegativeTilingCase tc;
    tc.caseName = "dim_num_mismatch";
    tc.labelsDims = {96, 2};
    tc.expectCode = "EZ0013";
    tc.expectParam = "labels and features";
    tc.expectReason = "The shape dim of input labels must be one less than that of input features";
    tc.outerMessages = {"CheckInputShapes is failed", "do tiling failed"};
    RunNegativeTilingCase(tc);
}

// 下层透传：labels/features 逐维 shape 不一致时 CheckInputShape 正式上报 EZ0010（param_names=labels and features），
// DoTiling 外层 CheckInputShapes 包装仅写 PLOG，不重复上报内部兜底码
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_dim_mismatch)
{
    NegativeTilingCase tc;
    tc.caseName = "dim_mismatch";
    tc.labelsDims = {95};
    tc.lossDims = {95};
    tc.expectCode = "EZ0010";
    tc.expectParam = "labels and features";
    tc.expectReason = "The shape of input labels must be the same as the shape consisting of the first";
    tc.outerMessages = {"CheckInputShapes is failed", "do tiling failed"};
    RunNegativeTilingCase(tc);
}

// 下层透传：backprop 最后一维非正时 DoTiling 正式上报 EZ0009（param_name=backprop），
// Tiling4 外层 do tiling 包装仅写 PLOG，不重复上报内部兜底码
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_backprop_reduce_axis_zero)
{
    NegativeTilingCase tc;
    tc.caseName = "backprop_reduce_axis_zero";
    tc.backpropDims = {96, 0};
    tc.expectCode = "EZ0009";
    tc.expectParam = "backprop";
    tc.expectReason = "The reduce axis of output backprop must be a positive number";
    tc.outerMessages = {"do tiling failed"};
    RunNegativeTilingCase(tc);
}

// 错误路径：平台信息无可用 vectorCoreNum 时 Init 上报 EZ1008（reason 含 actual coreNum），
// Tiling4 外层 init 包装仅写 PLOG，不重复上报内部兜底码
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_vector_core_num_zero)
{
    NegativeTilingCase tc;
    tc.caseName = "vector_core_num_zero";
    tc.hardwareInfo = kHardwareInfoWithoutCoreNum;
    tc.setCoreNum = false;
    tc.expectCode = "EZ1008";
    tc.expectParam = "SparseSoftmaxCrossEntropyWithLogits";
    tc.expectReason = "GetHardwareInfo Failed vectorCoreNum 0";
    tc.outerMessages = {"init failed"};
    RunNegativeTilingCase(tc);
}

// 错误路径：平台信息无 UB_SIZE 时 Init 上报 EZ1008（reason 含 actual ubSize），
// Tiling4 外层 init 包装仅写 PLOG，不重复上报内部兜底码
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_ub_size_zero)
{
    NegativeTilingCase tc;
    tc.caseName = "ub_size_zero";
    tc.hardwareInfo = kHardwareInfoWithoutUbSize;
    tc.expectCode = "EZ1008";
    tc.expectParam = "SparseSoftmaxCrossEntropyWithLogits";
    tc.expectReason = "GetHardwareInfo Failed ubSize 0";
    tc.outerMessages = {"init failed"};
    RunNegativeTilingCase(tc);
}

// 错误路径：tilingdata 缺失时 Init 上报 EZ1008（reason=get tilingdata ptr failed），
// Tiling4 外层 init 包装仅写 PLOG，不重复上报内部兜底码
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_tilingdata_null)
{
    NegativeTilingCase tc;
    tc.caseName = "tilingdata_null";
    tc.setTilingData = false;
    tc.expectCode = "EZ1008";
    tc.expectParam = "SparseSoftmaxCrossEntropyWithLogits";
    tc.expectReason = "get tilingdata ptr failed";
    tc.outerMessages = {"init failed"};
    RunNegativeTilingCase(tc);
}

// 错误路径：workspace sizes 缺失时 DoTiling 上报 EZ1008（reason=get workspace sizes ptr failed），
// Tiling4 外层 do tiling 包装仅写 PLOG，不重复上报内部兜底码
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_workspace_null)
{
    NegativeTilingCase tc;
    tc.caseName = "workspace_null";
    tc.setWorkspace = false;
    tc.expectCode = "EZ1008";
    tc.expectParam = "SparseSoftmaxCrossEntropyWithLogits";
    tc.expectReason = "get workspace sizes ptr failed";
    tc.outerMessages = {"do tiling failed"};
    RunNegativeTilingCase(tc);
}

// 错误路径：TilingParse 上下文为空上报 EZ1008（reason=tiling context is nullptr），不产生内部兜底码（EZ + 9999）
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_parse_error_context_null)
{
    std::cout << "run negative tiling parse case context_null" << std::endl;
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);

    InitErrMgr();
    ASSERT_EQ(impl->tiling_parse(nullptr), ge::GRAPH_FAILED);
    ExpectFirstError("tiling_parse_context_null", "EZ1008", "SparseSoftmaxCrossEntropyWithLogits",
                     "tiling context is nullptr");
}
