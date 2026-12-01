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
 * \file test_scatter_add_with_sorted_context_error_reporting_tiling.cpp
 * \brief ScatterAddWithSorted 在 Tiling 上下文缺失 shape/desc/属性/平台信息时的错误上报用例
 *
 * TilingContextFaker 会为每个声明的输入物化 Tensor，因此“存储缺失”通过清空对应输入槽位
 * （KernelContext::MutableInput()->Set(nullptr, nullptr)）构造；输入个数不足（ComputeNodeInfo
 * 的 inputs_num_ 变小）的场景通过 IrInstanceNum 将尾部输入实例数置 0 构造，此时越界下标的
 * GetInputShape/GetInputDesc 按 args num 越界规则返回空指针。
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "tiling_context_faker.h"

#include "../../../op_host/scatter_add_with_sorted_tiling_base.h"

using namespace std;
using namespace ge;

namespace {
constexpr const char* OP_TYPE = "ScatterAddWithSorted";
constexpr size_t VAR_INDEX = 0;
constexpr size_t VALUE_INDEX = 1;
constexpr size_t SORTED_INDEX_INDEX = 2;
constexpr size_t POS_INDEX = 3;

using ErrSnapshot = std::decay_t<decltype(ErrorManager::GetInstance().GetRawErrorMessages())>;

ErrSnapshot TakeSnapshot() { return ErrorManager::GetInstance().GetRawErrorMessages(); }

void ClearErrors()
{
    EXPECT_EQ(ErrorManager::GetInstance().Init(), 0);
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
}

// 上下文缺失属于参数/上下文错误，正式首报码固定为 EZ1008，不允许混入其他错误码
void ExpectOnlyReportCode(const ErrSnapshot& errors, const string& expectedCode)
{
    ASSERT_FALSE(errors.empty());
    for (const auto& error : errors) {
        EXPECT_EQ(error.error_id, expectedCode);
    }
}

// 仅用于暴露基类 protected 的检查入口，不改变被测逻辑
struct ExposedScatterAddWithSortedTiling : optiling::ScatterAddWithSortedBaseTiling {
    using ScatterAddWithSortedBaseTiling::ScatterAddWithSortedBaseTiling;
    void SetTilingData() override {}
    ge::graphStatus RunGetPlatformInfo() { return GetPlatformInfo(); }
    ge::graphStatus RunGetShapeAttrsInfo() { return GetShapeAttrsInfo(); }
    ge::graphStatus RunCheckInputDtype() { return CheckInputDtype(); }
};

struct TilingResources {
    // 与 op_host 侧注册的 TilingParse 编译信息保持同一布局；此处不引 tiling.h，避免 TilingData 注册类重复定义
    struct CompileInfo {
        int32_t totalCoreNum = 30;
        uint64_t ubSizePlatForm = 196608;
        uint64_t workspaceSize = 0;
    } compileInfo;
    gert::StorageShape var{{4, 8}, {4, 8}};
    gert::StorageShape value{{3, 8}, {3, 8}};
    gert::StorageShape sortedIndex{{3}, {3}};
    gert::StorageShape pos{{3}, {3}};
    gert::StorageShape output{{4, 8}, {4, 8}};
    fe::PlatFormInfos platform;

    TilingResources() { platform.Init(); }
};

// tiling data / workspace 存放于静态缓冲区，保证其生命周期长于 faker 构建出的上下文
void* TilingDataBuffer()
{
    static auto tilingData = gert::TilingData::CreateCap(4096);
    return tilingData.get();
}

gert::ContinuousVector* WorkspaceBuffer()
{
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    return reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
}

// 四个输入全部就位；withReductionAttr=false 时不物化 reduction 属性，GetAttrPointer<char>(0) 返回空指针
gert::KernelRunContextHolder BuildFullTilingContext(TilingResources& res, bool withReductionAttr)
{
    gert::TilingContextFaker faker;
    faker.SetOpType(OP_TYPE)
        .NodeIoNum(4, 1)
        .IrInstanceNum({1, 1, 1, 1})
        .InputShapes({&res.var, &res.value, &res.sortedIndex, &res.pos})
        .OutputShapes({&res.output})
        .NodeInputTd(VAR_INDEX, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(VALUE_INDEX, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(SORTED_INDEX_INDEX, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(POS_INDEX, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&res.compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&res.platform))
        .TilingData(TilingDataBuffer())
        .Workspace(WorkspaceBuffer());
    if (withReductionAttr) {
        faker.NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("add")}});
    } else {
        faker.NodeAttrs({});
    }
    return faker.Build();
}

// 尾部输入实例数置 0：withSortedIndex=true 时 inputs_num_ 为 3，否则为 2
gert::KernelRunContextHolder BuildTruncatedTilingContext(TilingResources& res, bool withSortedIndex)
{
    std::vector<uint32_t> instanceNum = {1, 1, 0, 0};
    std::vector<gert::StorageShape*> shapes = {&res.var, &res.value};
    if (withSortedIndex) {
        instanceNum = {1, 1, 1, 0};
        shapes = {&res.var, &res.value, &res.sortedIndex};
    }
    gert::TilingContextFaker faker;
    faker.SetOpType(OP_TYPE)
        .NodeIoNum(4, 1)
        .IrInstanceNum(instanceNum, {1})
        .InputShapes(shapes)
        .OutputShapes({&res.output})
        .NodeInputTd(VAR_INDEX, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(VALUE_INDEX, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    if (withSortedIndex) {
        faker.NodeInputTd(SORTED_INDEX_INDEX, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("add")}})
        .CompileInfo(&res.compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&res.platform))
        .TilingData(TilingDataBuffer())
        .Workspace(WorkspaceBuffer());
    return faker.Build();
}

// 清空第 index 个输入槽位，模拟该输入的 shape 存储缺失
bool ClearInputTensorSlot(gert::KernelRunContextHolder& holder, size_t index)
{
    auto* kernel = holder.GetContext<gert::KernelContext>();
    if (kernel == nullptr || kernel->MutableInput(index) == nullptr) {
        return false;
    }
    kernel->MutableInput(index)->Set(nullptr, nullptr);
    return true;
}

ge::graphStatus RunRegisteredTiling(gert::TilingContext* context)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return opImpl->tiling(context);
}
} // namespace

// 负向场景 1：var/value/sorted_index 的 shape 存储缺失（Init 逐输入判空）。
// 清空任一输入槽位后 GetInputShape(index) 返回空指针，Init 必须先报 EZ1008 并返回失败。
TEST(ScatterAddWithSortedContextErrorReporting, TilingInitMissingInputShapeReportsFailure)
{
    TilingResources res;
    auto holder = BuildFullTilingContext(res, true);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetInputShape(VAR_INDEX), nullptr);
    ASSERT_TRUE(ClearInputTensorSlot(holder, VAR_INDEX));
    ASSERT_EQ(context->GetInputShape(VAR_INDEX), nullptr);
    ASSERT_NE(context->GetInputShape(VALUE_INDEX), nullptr);
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    ASSERT_NE(opImpl, nullptr);

    ClearErrors();
    EXPECT_EQ(RunRegisteredTiling(context), ge::GRAPH_FAILED);
    ExpectOnlyReportCode(TakeSnapshot(), "EZ1008");
}

// 负向场景 2：reduction 属性未物化，GetAttrs()->GetAttrPointer<char>(0) 返回空指针。
TEST(ScatterAddWithSortedContextErrorReporting, TilingInitMissingReductionAttrReportsFailure)
{
    TilingResources res;
    auto holder = BuildFullTilingContext(res, false);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetInputShape(VAR_INDEX), nullptr);
    ASSERT_NE(context->GetAttrs(), nullptr);
    ASSERT_EQ(context->GetAttrs()->GetAttrPointer<char>(0), nullptr);
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    ASSERT_NE(opImpl, nullptr);

    ClearErrors();
    EXPECT_EQ(RunRegisteredTiling(context), ge::GRAPH_FAILED);
    ExpectOnlyReportCode(TakeSnapshot(), "EZ1008");
}

// 负向场景 3：平台信息槽位缺失，ScatterAddWithSortedBaseTiling::GetPlatformInfo 必须报错返回。
TEST(ScatterAddWithSortedContextErrorReporting, BaseTilingMissingPlatformInfoReportsFailure)
{
    TilingResources res;
    auto holder = BuildFullTilingContext(res, true);
    auto* context = holder.GetContext<gert::TilingContext>();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetComputeNodeInfo(), nullptr);
    const size_t platformSlot = context->GetComputeNodeInfo()->GetInputsNum() +
                                context->GetComputeNodeInfo()->GetOutputsNum() + 1U;
    ASSERT_NE(kernel->MutableInput(platformSlot), nullptr);
    kernel->MutableInput(platformSlot)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetPlatformInfo(), nullptr);

    ExposedScatterAddWithSortedTiling tiling(context);
    ClearErrors();
    EXPECT_EQ(tiling.RunGetPlatformInfo(), ge::GRAPH_FAILED);
    ExpectOnlyReportCode(TakeSnapshot(), "EZ1008");
}

// 负向场景 4-6：GetShapeAttrsInfo 中 var/sorted_index/value 的 shape 判空分支
TEST(ScatterAddWithSortedContextErrorReporting, GetShapeAttrsInfoMissingVarShapeReportsFailure)
{
    TilingResources res;
    auto holder = BuildFullTilingContext(res, true);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(ClearInputTensorSlot(holder, VAR_INDEX));
    ASSERT_EQ(context->GetInputShape(VAR_INDEX), nullptr);

    ExposedScatterAddWithSortedTiling tiling(context);
    ClearErrors();
    EXPECT_EQ(tiling.RunGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    ExpectOnlyReportCode(TakeSnapshot(), "EZ1008");
}

TEST(ScatterAddWithSortedContextErrorReporting, GetShapeAttrsInfoMissingSortedIndexShapeReportsFailure)
{
    TilingResources res;
    auto holder = BuildFullTilingContext(res, true);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetInputShape(VAR_INDEX), nullptr);
    ASSERT_TRUE(ClearInputTensorSlot(holder, SORTED_INDEX_INDEX));
    ASSERT_EQ(context->GetInputShape(SORTED_INDEX_INDEX), nullptr);

    ExposedScatterAddWithSortedTiling tiling(context);
    ClearErrors();
    EXPECT_EQ(tiling.RunGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    ExpectOnlyReportCode(TakeSnapshot(), "EZ1008");
}

TEST(ScatterAddWithSortedContextErrorReporting, GetShapeAttrsInfoMissingValueShapeReportsFailure)
{
    TilingResources res;
    auto holder = BuildFullTilingContext(res, true);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetInputShape(VAR_INDEX), nullptr);
    ASSERT_NE(context->GetInputShape(SORTED_INDEX_INDEX), nullptr);
    ASSERT_TRUE(ClearInputTensorSlot(holder, VALUE_INDEX));
    ASSERT_EQ(context->GetInputShape(VALUE_INDEX), nullptr);

    ExposedScatterAddWithSortedTiling tiling(context);
    ClearErrors();
    EXPECT_EQ(tiling.RunGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    ExpectOnlyReportCode(TakeSnapshot(), "EZ1008");
}

// 负向场景 7：sorted_index 的描述符越界（inputs_num_ 为 2），CheckInputDtype 首检即判空。
TEST(ScatterAddWithSortedContextErrorReporting, CheckInputDtypeMissingSortedIndexDescReportsFailure)
{
    TilingResources res;
    auto holder = BuildTruncatedTilingContext(res, false);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetInputDesc(VAR_INDEX), nullptr);
    ASSERT_EQ(context->GetInputDesc(SORTED_INDEX_INDEX), nullptr);

    ExposedScatterAddWithSortedTiling tiling(context);
    ClearErrors();
    EXPECT_EQ(tiling.RunCheckInputDtype(), ge::GRAPH_FAILED);
    ExpectOnlyReportCode(TakeSnapshot(), "EZ1008");
}

// 负向场景 8：pos 为可选输入且已标记存在，但其描述符越界（inputs_num_ 为 3）。
TEST(ScatterAddWithSortedContextErrorReporting, CheckInputDtypeMissingPosDescReportsFailure)
{
    TilingResources res;
    auto holder = BuildTruncatedTilingContext(res, true);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetInputDesc(SORTED_INDEX_INDEX), nullptr);
    ASSERT_EQ(context->GetInputDesc(POS_INDEX), nullptr);

    ExposedScatterAddWithSortedTiling tiling(context);
    tiling.hasPos_ = true;
    ClearErrors();
    EXPECT_EQ(tiling.RunCheckInputDtype(), ge::GRAPH_FAILED);
    ExpectOnlyReportCode(TakeSnapshot(), "EZ1008");
}

// 未单独构造的检查点说明（受 TilingContext 取数规则限制，无法构造出“shape 有效、desc 为空”）：
// 1. ScatterAddWithSortedTiling::Init 的 GetInputDesc 判空：与 GetInputShape 同受 inputs_num_ 越界约束，
//    同一输入下标上 shape 判空必然先行返回；
// 2. CheckInputDtype 中 var/value 的描述符判空：进入该分支前已校验 sorted_index 的描述符，
//    其下标更小，故 var/value 的描述符不可能为空。
