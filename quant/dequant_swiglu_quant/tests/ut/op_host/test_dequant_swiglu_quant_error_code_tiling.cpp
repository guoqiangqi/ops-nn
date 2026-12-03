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
 * \file test_dequant_swiglu_quant_error_code_tiling.cpp
 * \brief DequantSwigluQuant host 侧 arch35（Ascend950）tiling 错误码逐点单元测试
 *
 * 被测：op_host/dequant_swiglu_quant_tiling_arch35.cpp 的错误码整改上报点。
 * 合法基线取自 docs/aclnnDequantSwigluQuant.md 调用示例：
 *   x{2,32} FLOAT16, quant_scale{1} FLOAT, quant_offset{1} FLOAT -> y{2,16} INT8, scale{2} FLOAT,
 *   activateLeft=false, quantMode="static"，其余属性取原型默认值。
 *
 * 断言口径：返回 GRAPH_FAILED；错误码精确等于目标码；关键 Arglist 字段；单故障 error.count==1。
 */

#include <map>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "tiling_context_faker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "base/err_mgr.h"
#include "error_util.h"
#include "test_dequant_swiglu_quant_tiling.h"

namespace {
class ScopedErrorContext {
public:
    ScopedErrorContext() : savedContext_(error_message::GetErrMgrContext())
    {
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    ~ScopedErrorContext()
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }

    ScopedErrorContext(const ScopedErrorContext&) = delete;
    ScopedErrorContext& operator=(const ScopedErrorContext&) = delete;

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    captured.count = errors.size();
    if (errors.empty()) {
        return captured;
    }
    const auto& error = errors.back();
    captured.code = error.error_id == nullptr ? "" : error.error_id.get();
    for (const auto& key : error.args_key) {
        captured.keys.emplace_back(key == nullptr ? "" : key.get());
    }
    for (const auto& value : error.args_value) {
        captured.values.emplace_back(value == nullptr ? "" : value.get());
    }
    return captured;
}

std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}

constexpr const char* kOpName = "DequantSwigluQuant";

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape{};
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

std::string MakeCompileInfoJson(uint64_t ubSize)
{
    std::string json = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1nz": false,
                          "UB_SIZE": )";
    json += std::to_string(ubSize) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend950"}
                          })";
    return json;
}

struct DequantSwigluQuantParams {
    ge::DataType xDtype = ge::DT_FLOAT16;
    std::vector<int64_t> xDims = {2, 32};
    bool hasWeightScale = false;
    std::vector<int64_t> weightScaleDims = {32};
    ge::DataType weightScaleDtype = ge::DT_FLOAT;
    bool hasActivationScale = false;
    std::vector<int64_t> activationScaleDims = {2};
    ge::DataType activationScaleDtype = ge::DT_FLOAT;
    bool hasBias = false;
    std::vector<int64_t> biasDims = {32};
    ge::DataType biasDtype = ge::DT_FLOAT;
    bool hasQuantScale = true;
    std::vector<int64_t> quantScaleDims = {1};
    ge::DataType quantScaleDtype = ge::DT_FLOAT;
    bool hasQuantOffset = true;
    std::vector<int64_t> quantOffsetDims = {1};
    ge::DataType quantOffsetDtype = ge::DT_FLOAT;
    bool hasGroupIndex = false;
    std::vector<int64_t> groupIndexDims = {1};
    ge::DataType groupIndexDtype = ge::DT_INT64;
    std::vector<int64_t> yDims = {2, 16};
    ge::DataType yDtype = ge::DT_INT8;
    std::vector<int64_t> scaleDims = {2};
    ge::DataType scaleDtype = ge::DT_FLOAT;
    bool activateLeft = false;
    std::string quantMode = "static";
    int64_t dstType = 2;
    std::string roundMode = "rint";
    int64_t activateDim = -1;
    int64_t swigluMode = 0;
    float clampLimit = 7.0f;
    float gluAlpha = 1.702f;
    float gluBias = 1.0f;
};

// 可选输入索引：1 weight_scale, 2 activation_scale, 3 bias, 4 quant_scale, 5 quant_offset, 6 group_index
struct RawOptions {
    bool withPlatform = true;
    bool withAttrs = true;
    bool withTilingData = true;
    bool withWorkspace = true;
    size_t xInstanceNum = 1;
    uint64_t ubSize = 245760;
};

struct RawContext {
    gert::KernelRunContextHolder holder;
    gert::StorageShape xShape;
    gert::StorageShape weightScaleShape;
    gert::StorageShape activationScaleShape;
    gert::StorageShape biasShape;
    gert::StorageShape quantScaleShape;
    gert::StorageShape quantOffsetShape;
    gert::StorageShape groupIndexShape;
    gert::StorageShape yShape;
    gert::StorageShape scaleShape;
    fe::PlatFormInfos platformInfo;
    optiling::DequantSwigluQuantCompileInfo compileInfo;
    std::unique_ptr<uint8_t[]> tilingData;
    std::unique_ptr<uint8_t[]> workspace;
};

std::unique_ptr<RawContext> BuildRawContext(const DequantSwigluQuantParams& p, const RawOptions& o)
{
    auto raw = std::make_unique<RawContext>();
    raw->xShape = MakeShape(p.xDims);
    raw->weightScaleShape = MakeShape(p.weightScaleDims);
    raw->activationScaleShape = MakeShape(p.activationScaleDims);
    raw->biasShape = MakeShape(p.biasDims);
    raw->quantScaleShape = MakeShape(p.quantScaleDims);
    raw->quantOffsetShape = MakeShape(p.quantOffsetDims);
    raw->groupIndexShape = MakeShape(p.groupIndexDims);
    raw->yShape = MakeShape(p.yDims);
    raw->scaleShape = MakeShape(p.scaleDims);

    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersions = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    const std::string compileInfoStr = MakeCompileInfoJson(o.ubSize);
    if (o.withPlatform) {
        GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
        raw->platformInfo.Init();
    }
    if (o.withTilingData) {
        raw->tilingData = gert::TilingData::CreateCap(4096);
    }
    if (o.withWorkspace) {
        raw->workspace = gert::ContinuousVector::Create<size_t>(4096);
    }

    // TilingContextFaker 的 InputShapes / NodeInputTd / NodeOutputTd 按"实例顺序"索引（跳过实例数为 0 的输入），
    // 与 IrInstanceNum 的 IR 输入顺序不同。
    struct InstanceSpec {
        uint32_t instanceNum;
        void* shape;
        ge::DataType dtype;
    };
    const std::vector<InstanceSpec> inputSpecs = {
        {static_cast<uint32_t>(o.xInstanceNum), static_cast<void*>(&raw->xShape), p.xDtype},
        {static_cast<uint32_t>(p.hasWeightScale), static_cast<void*>(&raw->weightScaleShape), p.weightScaleDtype},
        {static_cast<uint32_t>(p.hasActivationScale), static_cast<void*>(&raw->activationScaleShape),
         p.activationScaleDtype},
        {static_cast<uint32_t>(p.hasBias), static_cast<void*>(&raw->biasShape), p.biasDtype},
        {static_cast<uint32_t>(p.hasQuantScale), static_cast<void*>(&raw->quantScaleShape), p.quantScaleDtype},
        {static_cast<uint32_t>(p.hasQuantOffset), static_cast<void*>(&raw->quantOffsetShape), p.quantOffsetDtype},
        {static_cast<uint32_t>(p.hasGroupIndex), static_cast<void*>(&raw->groupIndexShape), p.groupIndexDtype},
    };
    const std::vector<InstanceSpec> outputSpecs = {
        {1U, static_cast<void*>(&raw->yShape), p.yDtype},
        {1U, static_cast<void*>(&raw->scaleShape), p.scaleDtype},
    };
    std::vector<uint32_t> inputInstanceNum;
    for (const auto& spec : inputSpecs) {
        inputInstanceNum.push_back(spec.instanceNum);
    }

    auto faker = gert::TilingContextFaker();
    faker.SetOpType(kOpName).NodeIoNum(7, 2).IrInstanceNum(inputInstanceNum).CompileInfo(&raw->compileInfo);
    std::vector<void*> inputShapes;
    int32_t inputIndex = 0;
    for (const auto& spec : inputSpecs) {
        if (spec.instanceNum == 0) {
            continue;
        }
        inputShapes.push_back(spec.shape);
        faker.NodeInputTd(inputIndex++, spec.dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    std::vector<void*> outputShapes;
    int32_t outputIndex = 0;
    for (const auto& spec : outputSpecs) {
        if (spec.instanceNum == 0) {
            continue;
        }
        outputShapes.push_back(spec.shape);
        faker.NodeOutputTd(outputIndex++, spec.dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.InputShapes(inputShapes).OutputShapes(outputShapes);
    if (o.withAttrs) {
        faker.NodeAttrs({
            {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(p.activateLeft)},
            {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>(p.quantMode)},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(p.dstType)},
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(p.roundMode)},
            {"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(p.activateDim)},
            {"swiglu_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(p.swigluMode)},
            {"clamp_limit", Ops::NN::AnyValue::CreateFrom<float>(p.clampLimit)},
            {"glu_alpha", Ops::NN::AnyValue::CreateFrom<float>(p.gluAlpha)},
            {"glu_bias", Ops::NN::AnyValue::CreateFrom<float>(p.gluBias)},
        });
    }
    if (o.withTilingData) {
        faker.TilingData(raw->tilingData.get());
    }
    if (o.withWorkspace) {
        faker.Workspace(reinterpret_cast<gert::ContinuousVector*>(raw->workspace.get()));
    }
    if (o.withPlatform) {
        faker.PlatformInfo(reinterpret_cast<char*>(&raw->platformInfo));
    }
    raw->holder = faker.Build();
    auto* ctx = raw->holder.GetContext<gert::TilingContext>();
    if (ctx != nullptr && ctx->GetPlatformInfo() != nullptr) {
        ctx->GetPlatformInfo()->SetPlatformRes("version", socVersions);
        ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    }
    return raw;
}

ge::graphStatus RunTiling(const std::unique_ptr<RawContext>& raw)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName);
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return opImpl->tiling(raw->holder.GetContext<gert::TilingContext>());
}

void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode)
{
    EXPECT_EQ(error.count, 1U) << "expected exactly one first error, actual code=" << error.code;
    if (error.code != expectedCode) {
        for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
            std::cout << "[actual error] " << error.keys[i] << "=" << error.values[i] << std::endl;
        }
    }
    EXPECT_EQ(error.code, expectedCode);
}

void ExpectRequiredInputError(const CapturedError& error, const std::string& paramName)
{
    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), paramName);
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

void ExpectExecFailure(const CapturedError& error, const std::string& reasonPrefix)
{
    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_TRUE(ErrorValue(error, "reason").find(reasonPrefix) != std::string::npos)
        << "reason=" << ErrorValue(error, "reason");
}

// 非尾轴 activate_dim 仅动态量化有实现：DskTiling::IsCapable 返回 false 后由 NlastTiling 接管
DequantSwigluQuantParams NlastBaseline()
{
    DequantSwigluQuantParams p;
    p.quantMode = "dynamic";
    p.hasQuantScale = false;
    p.hasQuantOffset = false;
    p.activateDim = 0;
    p.yDims = {1, 32};
    p.scaleDims = {1};
    return p;
}

class DequantSwigluQuantErrorCodeTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", true);
        // 单算子 UT 不链接 libops_base.so，引用 Ops::Base::ToString 强制链入 log.cpp.o，
        // 使 EZ0001~EZ0038 模板在 static-init 阶段注册（等价生产环境加载 libops_base.so）。
        (void)Ops::Base::ToString(ge::DT_FLOAT16);
    }

    static void TearDownTestCase() { unsetenv("ASCEND_SLOG_PRINT_TO_STDOUT"); }
};
} // namespace

// ======== 正例基线 ========

TEST_F(DequantSwigluQuantErrorCodeTilingTest, tiling_doc_baseline_reports_no_error)
{
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(DequantSwigluQuantParams{}, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    const auto status = RunTiling(raw);
    const auto error = CaptureError();
    if (status != ge::GRAPH_SUCCESS || error.count != 0U) {
        std::cout << "[baseline] status=" << status << " count=" << error.count << " code=" << error.code << std::endl;
        for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
            std::cout << "[baseline error] " << error.keys[i] << "=" << error.values[i] << std::endl;
        }
    }
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(error.count, 0U);
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, tiling_nlast_baseline_reports_no_error)
{
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(NlastBaseline(), RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    const auto nlastStatus = RunTiling(raw);
    const auto nlastError = CaptureError();
    if (nlastStatus != ge::GRAPH_SUCCESS || nlastError.count != 0U) {
        std::cout << "[nlast baseline] status=" << nlastStatus << " count=" << nlastError.count
                  << " code=" << nlastError.code << std::endl;
        for (size_t i = 0; i < nlastError.keys.size() && i < nlastError.values.size(); ++i) {
            std::cout << "[nlast baseline error] " << nlastError.keys[i] << "=" << nlastError.values[i] << std::endl;
        }
    }
    EXPECT_EQ(nlastStatus, ge::GRAPH_SUCCESS);
    EXPECT_EQ(nlastError.count, 0U);
}

// ======== 框架契约 / tiling 执行失败：EZ1008 ========

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l1233_workspaces_null_reports_ez1008_once)
{
    RawOptions o;
    o.withWorkspace = false;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(DequantSwigluQuantParams{}, o);
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    ExpectExecFailure(CaptureError(), "workspace sizes is null.");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l1476_nlast_workspaces_null_reports_ez1008_once)
{
    RawOptions o;
    o.withWorkspace = false;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(NlastBaseline(), o);
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    ExpectExecFailure(CaptureError(), "workspace sizes is null.");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l1134_ub_insufficient_full_load_reports_ez1008_once)
{
    RawOptions o;
    o.ubSize = 1024;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(DequantSwigluQuantParams{}, o);
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectExecFailure(error, "x last dim 32 is too large to full load: required UB bytes per row is ");
    EXPECT_NE(ErrorValue(error, "reason").find("available UB bytes is "), std::string::npos);
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l1390_ub_insufficient_nlast_reports_ez1008_once)
{
    RawOptions o;
    o.ubSize = 1024;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(NlastBaseline(), o);
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectExecFailure(error, "UB size cannot load last dim of input x: required UB bytes per row is ");
    EXPECT_NE(ErrorValue(error, "reason").find(", last dim of x is 32."), std::string::npos);
}

// ======== 必选输入/输出判空：EZ0004 ========
// TilingContextFaker 构建的上下文中，必选输入/输出的 desc 与 shape 由 GE builder 统一分配：
// 实例数为 0 时 desc 仍为非空默认值，InputShapes 传 nullptr 则破坏 holder 布局（平台信息查找失败），
// 因此源码中 23 处 OP_CHECK_NULL_WITH_INVALID_INPUT 判空分支无法经 faker 触达，这里直接验证入口宏契约。

ge::graphStatus InvokeRequiredInputNullEntry(const gert::TilingContext* ctx, const void* ptr, const char* name)
{
    OP_CHECK_NULL_WITH_INVALID_INPUT(ctx, ptr, name);
    return ge::GRAPH_SUCCESS;
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, required_input_null_entry_reports_ez0004_once)
{
    auto raw = BuildRawContext(DequantSwigluQuantParams{}, RawOptions{});
    auto* ctx = raw->holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ScopedErrorContext errorContext;
    EXPECT_EQ(InvokeRequiredInputNullEntry(ctx, nullptr, "x"), ge::GRAPH_FAILED);
    ExpectRequiredInputError(CaptureError(), "x");
    EXPECT_EQ(InvokeRequiredInputNullEntry(ctx, nullptr, "scale"), ge::GRAPH_FAILED);
    ExpectRequiredInputError(CaptureError(), "scale");
    EXPECT_EQ(InvokeRequiredInputNullEntry(ctx, raw.get(), "x"), ge::GRAPH_SUCCESS);
    EXPECT_EQ(CaptureError().count, 0U);
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, x_instance_num_zero_still_yields_default_desc)
{
    RawOptions o;
    o.xInstanceNum = 0;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(DequantSwigluQuantParams{}, o);
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0019");
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "incorrect_dtype"), "DT_FLOAT");
}

DequantSwigluQuantParams Int32StaticBaseline()
{
    DequantSwigluQuantParams p;
    p.xDtype = ge::DT_INT32;
    p.hasWeightScale = true;
    p.weightScaleDims = {32};
    return p;
}

// ======== attrs 容器恒存在：缺省属性走默认值（L201/L726/L1285 不可达） ========

TEST_F(DequantSwigluQuantErrorCodeTilingTest, missing_attrs_fall_back_to_defaults)
{
    RawOptions o;
    o.withAttrs = false;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(DequantSwigluQuantParams{}, o);
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_SUCCESS);
    EXPECT_EQ(CaptureError().count, 0U);
}

// 不提供 PlatformInfo 时 GE builder 拒绝构建上下文，GetPlatformInfo() 中"compile info is null"分支不可达
TEST_F(DequantSwigluQuantErrorCodeTilingTest, raw_builder_refuses_context_without_platform)
{
    RawOptions o;
    o.withPlatform = false;
    auto raw = BuildRawContext(DequantSwigluQuantParams{}, o);
    EXPECT_EQ(raw->holder.GetContext<gert::TilingContext>(), nullptr);
}

// ======== 外层包装 OP_LOGE_WITHOUT_REPORT 不重复上报（count==1） ========

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l802_wrapper_x_dtype_fail_reports_once)
{
    DequantSwigluQuantParams p;
    p.xDtype = ge::DT_FLOAT;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0019");
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l804_wrapper_group_index_dtype_fail_reports_once)
{
    DequantSwigluQuantParams p = Int32StaticBaseline();
    p.hasGroupIndex = true;
    p.groupIndexDtype = ge::DT_FLOAT16;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0019");
    EXPECT_EQ(ErrorValue(error, "param_name"), "group_index");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l807_wrapper_activate_dim_fail_reports_once)
{
    DequantSwigluQuantParams p;
    p.activateDim = 2;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0026");
    EXPECT_EQ(ErrorValue(error, "param_name"), "activate_dim");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l809_wrapper_quant_mode_fail_reports_once)
{
    DequantSwigluQuantParams p;
    p.quantMode = "foo";
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0026");
    EXPECT_EQ(ErrorValue(error, "param_name"), "quant_mode");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l812_wrapper_y_dtype_fail_reports_once)
{
    DequantSwigluQuantParams p;
    p.yDtype = ge::DT_FLOAT16;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0019");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l814_wrapper_weight_scale_missing_fail_reports_once)
{
    DequantSwigluQuantParams p;
    p.xDtype = ge::DT_INT32;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0026");
    EXPECT_EQ(ErrorValue(error, "param_name"), "weight_scale");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l817_wrapper_activation_scale_forbidden_fail_reports_once)
{
    DequantSwigluQuantParams p;
    p.hasActivationScale = true;
    p.activationScaleDims = {2, 1};
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0026");
    EXPECT_EQ(ErrorValue(error, "param_name"), "activation_scale");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l820_wrapper_bias_dtype_fail_reports_once)
{
    DequantSwigluQuantParams p = Int32StaticBaseline();
    p.hasBias = true;
    p.biasDtype = ge::DT_INT8;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0019");
    EXPECT_EQ(ErrorValue(error, "param_name"), "bias");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l822_wrapper_quant_scale_dtype_fail_reports_once)
{
    DequantSwigluQuantParams p;
    p.quantScaleDtype = ge::DT_FLOAT16;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0019");
    EXPECT_EQ(ErrorValue(error, "param_name"), "quant_scale");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l825_wrapper_quant_offset_dynamic_fail_reports_once)
{
    DequantSwigluQuantParams p;
    p.quantMode = "dynamic";
    p.quantScaleDims = {16};
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0026");
    EXPECT_EQ(ErrorValue(error, "param_name"), "quant_offset");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l830_wrapper_static_size_mismatch_fail_reports_once)
{
    DequantSwigluQuantParams p;
    p.quantScaleDims = {16};
    p.quantOffsetDims = {1};
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0016");
    EXPECT_EQ(ErrorValue(error, "param_names"), "quant_scale, quant_offset");
}

TEST_F(DequantSwigluQuantErrorCodeTilingTest, l834_wrapper_scale_dtype_fail_reports_once)
{
    DequantSwigluQuantParams p;
    p.scaleDtype = ge::DT_INT8;
    ScopedErrorContext errorContext;
    auto raw = BuildRawContext(p, RawOptions{});
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    EXPECT_EQ(RunTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0019");
    EXPECT_EQ(ErrorValue(error, "param_name"), "scale");
}
