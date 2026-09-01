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
 * \file max_pool_v3_grad_fusion_pass.cpp
 * \brief MaxPoolGrad fusion into MaxPoolV3Grad pass
 *   (MaxPoolGrad --> MaxPoolV3Grad)
 *
 *   x1  x2  grad                x1  x2  grad
 *    \   |   /                   \   |   /
 *    MaxPoolGrad      ==>     MaxPoolV3Grad
 *         |                          |
 *         y                          y
 *
 * The forward MaxPool --> MaxPoolV3 fusion is handled by MaxPoolFusionPass.
 * This pass fuses the paired backward MaxPoolGrad --> MaxPoolV3Grad using the
 * same attribute mapping (padding --> padding_mode, pads={0,0,0,0},
 * global_pooling=false, ceil_mode=false), so that the fused backward node keeps
 * attributes consistent with the fused forward MaxPoolV3 node.
 */

#include "max_pool_v3_grad_fusion_pass.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <string>
#include <vector>

#include "acl/acl_rt.h"
#include "common/inc/error_util.h"
#include "version/ge-compiler_version.h"
#include "es_nn_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/ge_utils.h"
#include "platform/platform_info.h"

// D1 scenario: uses kCompatibleInherited stage (9.0.0+).
// Strategy: compile-time macro guard + runtime version check + overall silence.
#define GE_COMPILER_VERSION_900 90000000

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
const std::string kPassName = "MaxPoolV3GradFusionPass";
const std::array<const char*, 1> kSourceOpTypes = {"MaxPoolGrad"};
const int64_t kCaptureOrigInput = 0L;
const int64_t kCaptureOrigOutput = 1L;
const int64_t kCaptureGrad = 2L;
const int64_t kCapturePool = 3L;
const size_t kShapeAttrSize = 4U;

struct MaxPoolV3GradFusionPassLoadTrace {
    MaxPoolV3GradFusionPassLoadTrace()
    {
        std::cout << "MaxPoolV3GradFusionPass: shared object loaded, compile_version="
                  << GE_COMPILER_VERSION_NUM << std::endl;
    }

    ~MaxPoolV3GradFusionPassLoadTrace()
    {
        std::cout << "MaxPoolV3GradFusionPass: shared object unloaded" << std::endl;
    }
};

MaxPoolV3GradFusionPassLoadTrace g_maxPoolV3GradFusionPassLoadTrace;

void PrintInt64Vector(const char* name, const std::vector<int64_t>& values)
{
    std::cout << "MaxPoolV3GradFusionPass: " << name << "=[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0U) {
            std::cout << ",";
        }
        std::cout << values[i];
    }
    std::cout << "], size=" << values.size() << std::endl;
}

void PrintTensorDesc(const char* name, TensorDesc& desc)
{
    std::cout << "MaxPoolV3GradFusionPass: " << name
              << " dtype=" << static_cast<int32_t>(desc.GetDataType())
              << " format=" << static_cast<int32_t>(desc.GetFormat()) << std::endl;
    const std::vector<int64_t> dims = desc.GetShape().GetDims();
    PrintInt64Vector(name, dims);
}

inline static bool IsRegbasePlatform()
{
    std::cout << "MaxPoolV3GradFusionPass: enter IsRegbasePlatform" << std::endl;
    PlatformInfo info;
    OptionalInfo optInfo;
    auto platformRet = PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(info, optInfo);
    std::cout << "MaxPoolV3GradFusionPass: GetPlatformInfoWithOutSocVersion ret="
              << static_cast<int32_t>(platformRet) << std::endl;
    OP_LOGE_IF(platformRet != SUCCESS, false, kPassName.c_str(), "Get platform_info failed.");
    const std::string socVersion = info.str_info.short_soc_version;
    bool isRegbasePlatform = (socVersion == "Ascend950" || socVersion == "MC62");
    std::cout << "MaxPoolV3GradFusionPass: soc=" << socVersion << " is_regbase=" << isRegbasePlatform << std::endl;
    OPS_LOG_D(kPassName.c_str(), "Platform short soc: %s, is_regbase: %d", socVersion.c_str(), isRegbasePlatform);
    std::cout << "MaxPoolV3GradFusionPass: exit IsRegbasePlatform, result="
              << isRegbasePlatform << std::endl;
    return isRegbasePlatform;
}

bool IsSupportedDtype(const DataType dtype)
{
    std::cout << "MaxPoolV3GradFusionPass: enter IsSupportedDtype, dtype="
              << static_cast<int32_t>(dtype) << std::endl;
    static const std::initializer_list<DataType> kSupportedDtypes = {DT_FLOAT, DT_FLOAT16, DT_BF16,  DT_INT8,  DT_INT16,
                                                                     DT_INT32, DT_INT64,   DT_UINT8, DT_UINT16};
    const bool supported =
        std::find(kSupportedDtypes.begin(), kSupportedDtypes.end(), dtype) != kSupportedDtypes.end();
    std::cout << "MaxPoolV3GradFusionPass: exit IsSupportedDtype, supported="
              << supported << std::endl;
    return supported;
}

// 读取指定名称的 int64 列表属性，并校验其长度必须为 4（kShapeAttrSize）
bool GetAttrList4(const GNode& node, const char* attrName, std::vector<int64_t>& values)
{
    std::cout << "MaxPoolV3GradFusionPass: enter GetAttrList4, attr=" << attrName << std::endl;
    auto attrRet = node.GetAttr(attrName, values);
    std::cout << "MaxPoolV3GradFusionPass: GetAttrList4 GetAttr ret="
              << static_cast<int32_t>(attrRet) << ", attr=" << attrName << std::endl;
    if (attrRet != SUCCESS) {
        std::cout << "MaxPoolV3GradFusionPass: GetAttrList4 failed, attr=" << attrName << std::endl;
        OPS_LOG_D(kPassName.c_str(), "Get attr %s failed.", attrName);
        return false;
    }
    PrintInt64Vector(attrName, values);
    if (values.size() != kShapeAttrSize) {
        std::cout << "MaxPoolV3GradFusionPass: GetAttrList4 invalid size, attr="
                  << attrName << ", actual=" << values.size()
                  << ", expected=" << kShapeAttrSize << std::endl;
        OPS_LOG_D(kPassName.c_str(), "Attr %s size %zu is invalid.", attrName, values.size());
        return false;
    }
    std::cout << "MaxPoolV3GradFusionPass: exit GetAttrList4 success, attr="
              << attrName << std::endl;
    return true;
}

es::EsTensorHolder CreatePatternPoolGrad(es::EsGraphBuilder& graphBuilder, const char* opType,
                                         const std::string& nodeName, const es::EsTensorHolder& x1,
                                         const es::EsTensorHolder& x2, const es::EsTensorHolder& grad)
{
    std::cout << "MaxPoolV3GradFusionPass: enter CreatePatternPoolGrad, opType="
              << opType << ", nodeName=" << nodeName << std::endl;
    std::cout << "MaxPoolV3GradFusionPass: CreatePatternPoolGrad get graph begin" << std::endl;
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    std::cout << "MaxPoolV3GradFusionPass: CreatePatternPoolGrad get graph end, graph_valid="
              << (graph != nullptr) << std::endl;
    std::cout << "MaxPoolV3GradFusionPass: CreatePatternPoolGrad build compliant node begin" << std::endl;
    auto pool = es::CompliantNodeBuilder(graph)
                    .OpType(opType)
                    .Name(nodeName.c_str())
                    .IrDefInputs({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"grad", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .Build();
    std::cout << "MaxPoolV3GradFusionPass: CreatePatternPoolGrad build compliant node end" << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: AddEdgeAndUpdatePeerDesc x1 begin, producer_index="
              << x1.GetProducerOutIndex() << std::endl;
    auto x1Ret =
        es::AddEdgeAndUpdatePeerDesc(*graph, *x1.GetProducer(), x1.GetProducerOutIndex(), pool, 0);
    std::cout << "MaxPoolV3GradFusionPass: AddEdgeAndUpdatePeerDesc x1 end, ret="
              << static_cast<int32_t>(x1Ret) << std::endl;
    OP_LOGE_IF(x1Ret != GRAPH_SUCCESS, es::EsTensorHolder(), kPassName.c_str(),
               "AddEdgeAndUpdatePeerDesc for x1 failed.");

    std::cout << "MaxPoolV3GradFusionPass: AddEdgeAndUpdatePeerDesc x2 begin, producer_index="
              << x2.GetProducerOutIndex() << std::endl;
    auto x2Ret =
        es::AddEdgeAndUpdatePeerDesc(*graph, *x2.GetProducer(), x2.GetProducerOutIndex(), pool, 1);
    std::cout << "MaxPoolV3GradFusionPass: AddEdgeAndUpdatePeerDesc x2 end, ret="
              << static_cast<int32_t>(x2Ret) << std::endl;
    OP_LOGE_IF(x2Ret != GRAPH_SUCCESS, es::EsTensorHolder(), kPassName.c_str(),
               "AddEdgeAndUpdatePeerDesc for x2 failed.");

    std::cout << "MaxPoolV3GradFusionPass: AddEdgeAndUpdatePeerDesc grad begin, producer_index="
              << grad.GetProducerOutIndex() << std::endl;
    auto gradRet =
        es::AddEdgeAndUpdatePeerDesc(*graph, *grad.GetProducer(), grad.GetProducerOutIndex(), pool, 2);
    std::cout << "MaxPoolV3GradFusionPass: AddEdgeAndUpdatePeerDesc grad end, ret="
              << static_cast<int32_t>(gradRet) << std::endl;
    OP_LOGE_IF(gradRet != GRAPH_SUCCESS, es::EsTensorHolder(), kPassName.c_str(),
               "AddEdgeAndUpdatePeerDesc for grad failed.");

    std::cout << "MaxPoolV3GradFusionPass: GetTensorHolderFromNode begin" << std::endl;
    auto* yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(pool, 0);
    std::cout << "MaxPoolV3GradFusionPass: GetTensorHolderFromNode end, holder_valid="
              << (yHolder != nullptr) << std::endl;
    std::cout << "MaxPoolV3GradFusionPass: exit CreatePatternPoolGrad" << std::endl;
    return es::EsTensorHolder(yHolder);
}
} // namespace

std::vector<PatternUniqPtr> MaxPoolV3GradFusionPass::Patterns()
{
    std::cout << "MaxPoolV3GradFusionPass: enter Patterns" << std::endl;
    std::vector<PatternUniqPtr> patterns;
    std::cout << "MaxPoolV3GradFusionPass: source op type count="
              << kSourceOpTypes.size() << std::endl;
    for (const char* opType : kSourceOpTypes) {
        std::cout << "MaxPoolV3GradFusionPass: build pattern for " << opType << std::endl;
        std::cout << "MaxPoolV3GradFusionPass: create EsGraphBuilder begin" << std::endl;
        auto graphBuilder = es::EsGraphBuilder(opType);
        std::cout << "MaxPoolV3GradFusionPass: create EsGraphBuilder end" << std::endl;

        std::cout << "MaxPoolV3GradFusionPass: CreateInput x1 begin" << std::endl;
        auto x1 = graphBuilder.CreateInput(0, "x1");
        std::cout << "MaxPoolV3GradFusionPass: CreateInput x1 end, producer_index="
                  << x1.GetProducerOutIndex() << std::endl;

        std::cout << "MaxPoolV3GradFusionPass: CreateInput x2 begin" << std::endl;
        auto x2 = graphBuilder.CreateInput(1, "x2");
        std::cout << "MaxPoolV3GradFusionPass: CreateInput x2 end, producer_index="
                  << x2.GetProducerOutIndex() << std::endl;

        std::cout << "MaxPoolV3GradFusionPass: CreateInput grad begin" << std::endl;
        auto grad = graphBuilder.CreateInput(2, "grad");
        std::cout << "MaxPoolV3GradFusionPass: CreateInput grad end, producer_index="
                  << grad.GetProducerOutIndex() << std::endl;

        std::cout << "MaxPoolV3GradFusionPass: CreatePatternPoolGrad call begin" << std::endl;
        auto y = CreatePatternPoolGrad(graphBuilder, opType, std::string(opType) + "Pattern", x1, x2, grad);
        std::cout << "MaxPoolV3GradFusionPass: CreatePatternPoolGrad call end, producer_index="
                  << y.GetProducerOutIndex() << std::endl;

        std::cout << "MaxPoolV3GradFusionPass: BuildAndReset pattern graph begin" << std::endl;
        auto graph = graphBuilder.BuildAndReset({y});
        std::cout << "MaxPoolV3GradFusionPass: BuildAndReset pattern graph end, graph_valid="
                  << (graph != nullptr) << std::endl;

        std::cout << "MaxPoolV3GradFusionPass: construct Pattern begin" << std::endl;
        auto pattern = std::make_unique<Pattern>(std::move(*graph));
        std::cout << "MaxPoolV3GradFusionPass: construct Pattern end, pattern_valid="
                  << (pattern != nullptr) << std::endl;

        std::cout << "MaxPoolV3GradFusionPass: CaptureTensor begin"
                  << ", orig_input_index=" << kCaptureOrigInput
                  << ", orig_output_index=" << kCaptureOrigOutput
                  << ", grad_index=" << kCaptureGrad
                  << ", pool_index=" << kCapturePool << std::endl;
        pattern->CaptureTensor({*x1.GetProducer(), 0})
            .CaptureTensor({*x2.GetProducer(), 0})
            .CaptureTensor({*grad.GetProducer(), 0})
            .CaptureTensor({*y.GetProducer(), 0});
        std::cout << "MaxPoolV3GradFusionPass: CaptureTensor end" << std::endl;

        std::cout << "MaxPoolV3GradFusionPass: emplace pattern begin" << std::endl;
        patterns.emplace_back(std::move(pattern));
        std::cout << "MaxPoolV3GradFusionPass: emplace pattern end, current_count="
                  << patterns.size() << std::endl;
    }
    std::cout << "MaxPoolV3GradFusionPass: exit Patterns, count=" << patterns.size() << std::endl;
    return patterns;
}

bool MaxPoolV3GradFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    std::cout << "MaxPoolV3GradFusionPass: enter MeetRequirements, match_result_valid="
              << (matchResult != nullptr) << std::endl;
    int32_t version = 0;
    char geCompilerName[] = "ge_compiler";
    auto versionRet = aclsysGetVersionNum(geCompilerName, &version);
    std::cout << "MaxPoolV3GradFusionPass: aclsysGetVersionNum ret="
              << static_cast<int32_t>(versionRet)
              << ", ge_compiler version=" << version << std::endl;
    OPS_LOG_D(kPassName.c_str(), "GE compiler version num: %d", version);
    if (version < GE_COMPILER_VERSION_900) {
        std::cout << "MaxPoolV3GradFusionPass: stop at version check, actual="
                  << version << ", expected_at_least=" << GE_COMPILER_VERSION_900 << std::endl;
        return false;
    }
    std::cout << "MaxPoolV3GradFusionPass: version check passed" << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: platform check begin" << std::endl;
    if (!IsRegbasePlatform()) {
        std::cout << "MaxPoolV3GradFusionPass: stop at platform check" << std::endl;
        return false;
    }
    std::cout << "MaxPoolV3GradFusionPass: platform check passed" << std::endl;

    NodeIo inputIo;
    std::cout << "MaxPoolV3GradFusionPass: GetCapturedTensor orig_input begin, capture_index="
              << kCaptureOrigInput << std::endl;
    auto inputCaptureRet = matchResult->GetCapturedTensor(kCaptureOrigInput, inputIo);
    std::cout << "MaxPoolV3GradFusionPass: GetCapturedTensor orig_input end, ret="
              << static_cast<int32_t>(inputCaptureRet)
              << ", output_index=" << inputIo.index << std::endl;
    OP_LOGE_IF(inputCaptureRet != SUCCESS, false, kPassName.c_str(), "Get captured input failed.");

    TensorDesc inputDesc;
    std::cout << "MaxPoolV3GradFusionPass: GetOutputDesc orig_input begin" << std::endl;
    auto inputDescRet = inputIo.node.GetOutputDesc(inputIo.index, inputDesc);
    std::cout << "MaxPoolV3GradFusionPass: GetOutputDesc orig_input end, ret="
              << static_cast<int32_t>(inputDescRet) << std::endl;
    OP_LOGE_IF(inputDescRet != SUCCESS, false, kPassName.c_str(), "Get input desc failed.");
    PrintTensorDesc("orig_input_desc", inputDesc);

    NodeIo origOutputIo;
    std::cout << "MaxPoolV3GradFusionPass: GetCapturedTensor orig_output begin, capture_index="
              << kCaptureOrigOutput << std::endl;
    auto origOutputCaptureRet = matchResult->GetCapturedTensor(kCaptureOrigOutput, origOutputIo);
    std::cout << "MaxPoolV3GradFusionPass: GetCapturedTensor orig_output end, ret="
              << static_cast<int32_t>(origOutputCaptureRet)
              << ", output_index=" << origOutputIo.index << std::endl;
    OP_LOGE_IF(origOutputCaptureRet != SUCCESS, false, kPassName.c_str(),
               "Get captured orig_output failed.");

    TensorDesc origOutputDesc;
    std::cout << "MaxPoolV3GradFusionPass: GetOutputDesc orig_output begin" << std::endl;
    auto origOutputDescRet = origOutputIo.node.GetOutputDesc(origOutputIo.index, origOutputDesc);
    std::cout << "MaxPoolV3GradFusionPass: GetOutputDesc orig_output end, ret="
              << static_cast<int32_t>(origOutputDescRet) << std::endl;
    OP_LOGE_IF(origOutputDescRet != SUCCESS, false, kPassName.c_str(),
               "Get orig_output desc failed.");
    PrintTensorDesc("orig_output_desc", origOutputDesc);

    NodeIo gradIo;
    std::cout << "MaxPoolV3GradFusionPass: GetCapturedTensor grad begin, capture_index="
              << kCaptureGrad << std::endl;
    auto gradCaptureRet = matchResult->GetCapturedTensor(kCaptureGrad, gradIo);
    std::cout << "MaxPoolV3GradFusionPass: GetCapturedTensor grad end, ret="
              << static_cast<int32_t>(gradCaptureRet)
              << ", output_index=" << gradIo.index << std::endl;
    OP_LOGE_IF(gradCaptureRet != SUCCESS, false, kPassName.c_str(), "Get captured grad failed.");

    TensorDesc gradDesc;
    std::cout << "MaxPoolV3GradFusionPass: GetOutputDesc grad begin" << std::endl;
    auto gradDescRet = gradIo.node.GetOutputDesc(gradIo.index, gradDesc);
    std::cout << "MaxPoolV3GradFusionPass: GetOutputDesc grad end, ret="
              << static_cast<int32_t>(gradDescRet) << std::endl;
    OP_LOGE_IF(gradDescRet != SUCCESS, false, kPassName.c_str(), "Get grad desc failed.");
    PrintTensorDesc("grad_desc", gradDesc);

    std::cout << "MaxPoolV3GradFusionPass: dtype check begin, dtype="
              << static_cast<int32_t>(inputDesc.GetDataType()) << std::endl;
    if (!IsSupportedDtype(inputDesc.GetDataType())) {
        std::cout << "MaxPoolV3GradFusionPass: stop at dtype check" << std::endl;
        return false;
    }
    std::cout << "MaxPoolV3GradFusionPass: dtype check passed" << std::endl;

    NodeIo poolIo;
    std::cout << "MaxPoolV3GradFusionPass: GetCapturedTensor pool begin, capture_index="
              << kCapturePool << std::endl;
    auto poolCaptureRet = matchResult->GetCapturedTensor(kCapturePool, poolIo);
    std::cout << "MaxPoolV3GradFusionPass: GetCapturedTensor pool end, ret="
              << static_cast<int32_t>(poolCaptureRet)
              << ", output_index=" << poolIo.index << std::endl;
    OP_LOGE_IF(poolCaptureRet != SUCCESS, false, kPassName.c_str(), "Get captured pool failed.");
    GNode sourceNode = poolIo.node;

    TensorDesc poolOutputDesc;
    std::cout << "MaxPoolV3GradFusionPass: GetOutputDesc pool output begin" << std::endl;
    auto poolOutputDescRet = sourceNode.GetOutputDesc(poolIo.index, poolOutputDesc);
    std::cout << "MaxPoolV3GradFusionPass: GetOutputDesc pool output end, ret="
              << static_cast<int32_t>(poolOutputDescRet) << std::endl;
    OP_LOGE_IF(poolOutputDescRet != SUCCESS, false, kPassName.c_str(), "Get pool output desc failed.");
    PrintTensorDesc("pool_output_desc", poolOutputDesc);

    std::vector<int64_t> ksize;
    std::cout << "MaxPoolV3GradFusionPass: ksize check begin" << std::endl;
    if (!GetAttrList4(sourceNode, "ksize", ksize)) {
        std::cout << "MaxPoolV3GradFusionPass: stop at ksize check" << std::endl;
        return false;
    }
    std::cout << "MaxPoolV3GradFusionPass: ksize check passed" << std::endl;

    std::vector<int64_t> strides;
    std::cout << "MaxPoolV3GradFusionPass: strides check begin" << std::endl;
    if (!GetAttrList4(sourceNode, "strides", strides)) {
        std::cout << "MaxPoolV3GradFusionPass: stop at strides check" << std::endl;
        return false;
    }
    std::cout << "MaxPoolV3GradFusionPass: strides check passed" << std::endl;

    AscendString paddingMode;
    std::cout << "MaxPoolV3GradFusionPass: padding GetAttr begin" << std::endl;
    auto paddingRet = sourceNode.GetAttr("padding", paddingMode);
    std::cout << "MaxPoolV3GradFusionPass: padding GetAttr end, ret="
              << static_cast<int32_t>(paddingRet) << std::endl;
    if (paddingRet != SUCCESS) {
        std::cout << "MaxPoolV3GradFusionPass: stop at padding get" << std::endl;
        return false;
    }
    const std::string padding = paddingMode.GetString();
    std::cout << "MaxPoolV3GradFusionPass: padding=" << padding << std::endl;
    if (padding != "SAME" && padding != "VALID") {
        std::cout << "MaxPoolV3GradFusionPass: stop at padding check, padding="
                  << padding << std::endl;
        return false;
    }
    std::cout << "MaxPoolV3GradFusionPass: padding check passed" << std::endl;

    Format inputFormat = inputDesc.GetFormat();
    std::cout << "MaxPoolV3GradFusionPass: format check begin, format="
              << static_cast<int32_t>(inputFormat)
              << ", FORMAT_NCHW=" << static_cast<int32_t>(FORMAT_NCHW)
              << ", FORMAT_NHWC=" << static_cast<int32_t>(FORMAT_NHWC) << std::endl;
    if (inputFormat != FORMAT_NCHW && inputFormat != FORMAT_NHWC) {
        std::cout << "MaxPoolV3GradFusionPass: stop at format check" << std::endl;
        return false;
    }
    std::cout << "MaxPoolV3GradFusionPass: format check passed" << std::endl;
    std::cout << "MaxPoolV3GradFusionPass: MeetRequirements return true" << std::endl;
    return true;
}

GraphUniqPtr MaxPoolV3GradFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    std::cout << "MaxPoolV3GradFusionPass: enter Replacement, match_result_valid="
              << (matchResult != nullptr) << std::endl;
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for MaxPoolV3GradFusionPass");

    NodeIo origInputIo;
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetCapturedTensor orig_input begin" << std::endl;
    auto origInputCaptureRet = matchResult->GetCapturedTensor(kCaptureOrigInput, origInputIo);
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetCapturedTensor orig_input end, ret="
              << static_cast<int32_t>(origInputCaptureRet)
              << ", output_index=" << origInputIo.index << std::endl;
    OP_LOGE_IF(origInputCaptureRet != SUCCESS, nullptr, kPassName.c_str(),
               "Get captured orig_input failed.");

    TensorDesc origInputDesc;
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetOutputDesc orig_input begin" << std::endl;
    auto origInputDescRet = origInputIo.node.GetOutputDesc(origInputIo.index, origInputDesc);
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetOutputDesc orig_input end, ret="
              << static_cast<int32_t>(origInputDescRet) << std::endl;
    OP_LOGE_IF(origInputDescRet != SUCCESS, nullptr, kPassName.c_str(), "Get orig_input desc failed.");
    PrintTensorDesc("replacement_orig_input_desc", origInputDesc);

    NodeIo origOutputIo;
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetCapturedTensor orig_output begin" << std::endl;
    auto origOutputCaptureRet = matchResult->GetCapturedTensor(kCaptureOrigOutput, origOutputIo);
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetCapturedTensor orig_output end, ret="
              << static_cast<int32_t>(origOutputCaptureRet)
              << ", output_index=" << origOutputIo.index << std::endl;
    OP_LOGE_IF(origOutputCaptureRet != SUCCESS, nullptr, kPassName.c_str(),
               "Get captured orig_output failed.");

    TensorDesc origOutputDesc;
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetOutputDesc orig_output begin" << std::endl;
    auto origOutputDescRet = origOutputIo.node.GetOutputDesc(origOutputIo.index, origOutputDesc);
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetOutputDesc orig_output end, ret="
              << static_cast<int32_t>(origOutputDescRet) << std::endl;
    OP_LOGE_IF(origOutputDescRet != SUCCESS, nullptr, kPassName.c_str(),
               "Get orig_output desc failed.");
    PrintTensorDesc("replacement_orig_output_desc", origOutputDesc);

    NodeIo gradIo;
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetCapturedTensor grad begin" << std::endl;
    auto gradCaptureRet = matchResult->GetCapturedTensor(kCaptureGrad, gradIo);
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetCapturedTensor grad end, ret="
              << static_cast<int32_t>(gradCaptureRet)
              << ", output_index=" << gradIo.index << std::endl;
    OP_LOGE_IF(gradCaptureRet != SUCCESS, nullptr, kPassName.c_str(), "Get captured grad failed.");

    TensorDesc gradDesc;
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetOutputDesc grad begin" << std::endl;
    auto gradDescRet = gradIo.node.GetOutputDesc(gradIo.index, gradDesc);
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetOutputDesc grad end, ret="
              << static_cast<int32_t>(gradDescRet) << std::endl;
    OP_LOGE_IF(gradDescRet != SUCCESS, nullptr, kPassName.c_str(), "Get grad desc failed.");
    PrintTensorDesc("replacement_grad_desc", gradDesc);

    NodeIo poolIo;
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetCapturedTensor pool begin" << std::endl;
    auto poolCaptureRet = matchResult->GetCapturedTensor(kCapturePool, poolIo);
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetCapturedTensor pool end, ret="
              << static_cast<int32_t>(poolCaptureRet)
              << ", output_index=" << poolIo.index << std::endl;
    OP_LOGE_IF(poolCaptureRet != SUCCESS, nullptr, kPassName.c_str(), "Get captured pool failed.");
    GNode sourceNode = poolIo.node;

    std::vector<int64_t> ksize;
    std::cout << "MaxPoolV3GradFusionPass: Replacement get ksize begin" << std::endl;
    OP_LOGE_IF(!GetAttrList4(sourceNode, "ksize", ksize), nullptr, kPassName.c_str(), "Get ksize failed.");
    std::cout << "MaxPoolV3GradFusionPass: Replacement get ksize end" << std::endl;

    std::vector<int64_t> strides;
    std::cout << "MaxPoolV3GradFusionPass: Replacement get strides begin" << std::endl;
    OP_LOGE_IF(!GetAttrList4(sourceNode, "strides", strides), nullptr, kPassName.c_str(), "Get strides failed.");
    std::cout << "MaxPoolV3GradFusionPass: Replacement get strides end" << std::endl;

    AscendString paddingMode;
    std::cout << "MaxPoolV3GradFusionPass: Replacement get padding begin" << std::endl;
    auto paddingRet = sourceNode.GetAttr("padding", paddingMode);
    std::cout << "MaxPoolV3GradFusionPass: Replacement get padding end, ret="
              << static_cast<int32_t>(paddingRet) << std::endl;
    OP_LOGE_IF(paddingRet != SUCCESS, nullptr, kPassName.c_str(), "Get padding failed.");
    std::cout << "MaxPoolV3GradFusionPass: Replacement padding="
              << paddingMode.GetString() << std::endl;

    std::vector<int64_t> pads = {0, 0, 0, 0};
    PrintInt64Vector("replacement_pads", pads);
    const char* dataFormat = "NCHW";
    std::cout << "MaxPoolV3GradFusionPass: Replacement choose data_format begin, input_format="
              << static_cast<int32_t>(origInputDesc.GetFormat()) << std::endl;
    if (origInputDesc.GetFormat() == FORMAT_NHWC) {
        dataFormat = "NHWC";
    }
    std::cout << "MaxPoolV3GradFusionPass: Replacement data_format="
              << dataFormat << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: Replacement create EsGraphBuilder begin" << std::endl;
    auto graphBuilder = es::EsGraphBuilder("replacement");
    std::cout << "MaxPoolV3GradFusionPass: Replacement create EsGraphBuilder end" << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: Replacement CreateInput orig_input begin" << std::endl;
    auto repOrigInput = graphBuilder.CreateInput(0, "orig_input", origInputDesc.GetDataType(),
                                                 origInputDesc.GetFormat(), origInputDesc.GetShape().GetDims());
    std::cout << "MaxPoolV3GradFusionPass: Replacement CreateInput orig_input end, producer_index="
              << repOrigInput.GetProducerOutIndex() << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: Replacement CreateInput orig_output begin" << std::endl;
    auto repOrigOutput = graphBuilder.CreateInput(1, "orig_output", origOutputDesc.GetDataType(),
                                                  origOutputDesc.GetFormat(), origOutputDesc.GetShape().GetDims());
    std::cout << "MaxPoolV3GradFusionPass: Replacement CreateInput orig_output end, producer_index="
              << repOrigOutput.GetProducerOutIndex() << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: Replacement CreateInput grad begin" << std::endl;
    auto repGrad = graphBuilder.CreateInput(2, "grad", gradDesc.GetDataType(), gradDesc.GetFormat(),
                                            gradDesc.GetShape().GetDims());
    std::cout << "MaxPoolV3GradFusionPass: Replacement CreateInput grad end, producer_index="
              << repGrad.GetProducerOutIndex() << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: Replacement create MaxPoolV3Grad begin" << std::endl;
    auto repY = es::MaxPoolV3Grad(repOrigInput, repOrigOutput, repGrad, ksize, strides, paddingMode.GetString(), pads,
                                  dataFormat, false, false);
    std::cout << "MaxPoolV3GradFusionPass: Replacement create MaxPoolV3Grad end, producer_index="
              << repY.GetProducerOutIndex() << std::endl;

    TensorDesc outputDesc;
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetOutputDesc source output begin" << std::endl;
    auto outputDescRet = sourceNode.GetOutputDesc(0, outputDesc);
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetOutputDesc source output end, ret="
              << static_cast<int32_t>(outputDescRet) << std::endl;
    OP_LOGE_IF(outputDescRet != SUCCESS, nullptr, kPassName.c_str(), "Get output desc failed.");
    PrintTensorDesc("replacement_output_desc", outputDesc);

    std::cout << "MaxPoolV3GradFusionPass: Replacement GetProducer begin" << std::endl;
    auto outNode = repY.GetProducer();
    std::cout << "MaxPoolV3GradFusionPass: Replacement GetProducer end" << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: Replacement UpdateOutputDesc begin" << std::endl;
    outNode->UpdateOutputDesc(0, outputDesc);
    std::cout << "MaxPoolV3GradFusionPass: Replacement UpdateOutputDesc end" << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: Replacement UpdateInputDesc 0 begin" << std::endl;
    outNode->UpdateInputDesc(0, origInputDesc);
    std::cout << "MaxPoolV3GradFusionPass: Replacement UpdateInputDesc 0 end" << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: Replacement UpdateInputDesc 1 begin" << std::endl;
    outNode->UpdateInputDesc(1, origOutputDesc);
    std::cout << "MaxPoolV3GradFusionPass: Replacement UpdateInputDesc 1 end" << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: Replacement UpdateInputDesc 2 begin" << std::endl;
    outNode->UpdateInputDesc(2, gradDesc);
    std::cout << "MaxPoolV3GradFusionPass: Replacement UpdateInputDesc 2 end" << std::endl;

    std::cout << "MaxPoolV3GradFusionPass: Replacement BuildAndReset begin" << std::endl;
    auto replaceGraph = graphBuilder.BuildAndReset({repY});
    std::cout << "MaxPoolV3GradFusionPass: Replacement BuildAndReset end, graph_valid="
              << (replaceGraph != nullptr) << std::endl;
    std::cout << "MaxPoolV3GradFusionPass: exit Replacement, data_format="
              << dataFormat << std::endl;
    return replaceGraph;
}

#if GE_COMPILER_VERSION_NUM >= GE_COMPILER_VERSION_900
namespace {
CustomPassStage GetMaxPoolV3GradFusionPassStage()
{
    std::cout << "MaxPoolV3GradFusionPass: enter GetMaxPoolV3GradFusionPassStage"
              << ", compile_version=" << GE_COMPILER_VERSION_NUM << std::endl;
    int32_t version = 0;
    char geCompilerName[] = "ge_compiler";
    auto versionRet = aclsysGetVersionNum(geCompilerName, &version);
    std::cout << "MaxPoolV3GradFusionPass: GetMaxPoolV3GradFusionPassStage aclsysGetVersionNum ret="
              << static_cast<int32_t>(versionRet)
              << ", ge_compiler version=" << version << std::endl;
    std::cout << "MaxPoolV3GradFusionPass: diagnostic force stage=kBeforeInferShape" << std::endl;
    return CustomPassStage::kBeforeInferShape;
}
} // namespace
REG_FUSION_PASS(MaxPoolV3GradFusionPass).Stage(GetMaxPoolV3GradFusionPassStage());
#endif

} // namespace ops