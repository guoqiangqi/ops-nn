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
 * \file inplace_add_layer_norm_fusion_pass.cpp
 * \brief AddLayerNorm --> InplaceAddLayerNorm (graph base route)
 *
 * 只使用 graph_metadef 的原生 Graph/GNode 接口改图，刻意不引入 PatternFusionPass、
 * Pattern/MatchResult、es::*、SubgraphRewriter、InferShapeUtil —— 这些接口的符号或
 * vtable 由 libge 侧解析，是「高版本编译、低版本运行」失败的来源。
 */
#include "inplace_add_layer_norm_fusion_pass.h"

#include <dlfcn.h>

#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "acl/acl_rt.h"
#include "common/inc/error_util.h"
#include "graph/operator_factory.h"
#include "platform/platform_info.h"
#include "version/ge-compiler_version.h"
// REG_FUSION_PASS 宏定义在 pattern_fusion_pass.h（不在 fusion_pass_reg.h）。
// 这里只用到宏与其中的类声明，不继承也不实例化 PatternFusionPass，不产生指向它的外部符号。
#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
namespace {
// CustomPassContext::GetOptionValue @since 9.0.0，按《Fusion Pass 对外接口清单》D4
// 场景走 dlsym（该类的新增成员方法被明确列为不可用弱符号）。直接调会留下强未定义符号，
// 而 GE 以 dlopen(RTLD_NOW) 加载 op_graph .so，8.5.0 上解析不到会让整个
// libopgraph_nn.so 加载失败，连累同包所有算子。
// mangled name 以实测为准（实际是 ge::CustomPassContext，非文档示例的 ge::fusion::）。
const char* const kGetOptionValueSymbol = "_ZNK2ge17CustomPassContext14GetOptionValueERKNS_12AscendStringERS1_";
using GetOptionValueFn = graphStatus (*)(const void*, const AscendString&, AscendString&);

// GE 库以 RTLD_GLOBAL 加载，故查全局符号表；dlsym 有开销，结果缓存。
GetOptionValueFn ResolveGetOptionValue()
{
    static GetOptionValueFn fn = reinterpret_cast<GetOptionValueFn>(dlsym(RTLD_DEFAULT, kGetOptionValueSymbol));
    return fn;
}

const std::string kPassName = "ZInplaceAddLayerNormFusionPass";
const std::string kPassStage = "kAfterBuiltinFusionPass";

const char* const kAddLayerNormType = "AddLayerNorm";
const char* const kInplaceAddLayerNormType = "InplaceAddLayerNorm";
const char* const kNewNodeNameSuffix = "_inplace";

// IR 位序：输入 x1 x2 gamma beta [bias]；输出 y/x1' mean rstd x/x2'
const int32_t kInputIdxX1 = 0;
const int32_t kInputIdxX2 = 1;
const int32_t kInputIdxGamma = 2;
const size_t kInputNumWithoutBias = 4U;
const size_t kInputNumWithBias = 5U;
const size_t kOutputNum = 4U;

// 只有 x1/x2 会被原地写回，独占性只需检查这两个输入
const int32_t kInputRefNums = 2;

// x1 与 y/x 共 4 份主数据，用于下界估算
const int64_t kMainPartsNums = 4L;
const int64_t kL2UpperFactor = 2L;
const int64_t kL2LowerFactor = 2L;

// 动态 shape 下的经验归约轴：末维等于它才认为原地有收益（沿用老规则常量，不改动）
const int64_t kReduceAxisValue = 5120L;

const char* const kAttrEpsilon = "epsilon";
const char* const kAttrAdditionalOutput = "additional_output";
const char* const kAttrContinuousOutput = "continuous_output";
const char* const kOptionGraphRunMode = "ge.graphRunMode";
const int32_t kGraphRunModeTrain = 1;
const int32_t kDecimalBase = 10;

// 9.0.0 是 8 位的 90000000，不是文档示例里的 7 位 9000000（照抄会让判断恒为假）。
const int32_t kMinGeCompilerVersion = 90000000;

// DFX 事件：一行一个 JSON。guard_rejected/skip/replacement_failed 必须带非空 reason。
void EmitEvent(const char* event, const char* reason = nullptr)
{
    std::cout << "{\"event\":\"" << event << "\",\"pass\":\"" << kPassName << "\",\"stage\":\"" << kPassStage << "\"";
    if (reason != nullptr) {
        std::cout << ",\"reason\":\"" << reason << "\"";
    }
    std::cout << "}" << std::endl;
}

// 任一维为负即动态 shape。GE 未提供作用于 Shape 的自由函数，自备。
bool IsDynamicShape(const Shape& shape)
{
    const size_t dimNum = shape.GetDimNum();
    for (size_t i = 0U; i < dimNum; ++i) {
        if (shape.GetDim(i) < 0L) {
            return true;
        }
    }
    return false;
}

enum class SceneCheckResult {
    INFERENCE,      // 判定为推理场景，可以原地
    TRAIN,          // 判定为训练场景，不可原地
    API_UNAVAILABLE // 运行时 < 9.0.0，判不出来
};

// 守卫 G1：训练场景不做原地改写。
// 运行时 < 9.0.0 时读不到 option，返回 API_UNAVAILABLE，由调用方让位给老规则。
SceneCheckResult CheckScene(CustomPassContext& passContext)
{
    // 闸一：运行期 GE 版本。查询失败会返回 0 —— 那是「查不到」不是「低版本」，
    // 此时不据此下结论，交给闸二判定，避免误伤正常环境。
    int32_t runtimeVersion = 0;
    char geCompilerName[] = "ge_compiler";
    (void)aclsysGetVersionNum(geCompilerName, &runtimeVersion);
    if (runtimeVersion > 0 && runtimeVersion < kMinGeCompilerVersion) {
        return SceneCheckResult::API_UNAVAILABLE;
    }

    // 闸二：符号可达性。这是真正决定能不能调的条件。
    const GetOptionValueFn getOptionValue = ResolveGetOptionValue();
    if (getOptionValue == nullptr) {
        return SceneCheckResult::API_UNAVAILABLE;
    }

    AscendString value;
    if (getOptionValue(&passContext, AscendString(kOptionGraphRunMode), value) != GRAPH_SUCCESS) {
        // key 没设：ATC 离线推理即如此，按推理场景放行
        std::cout << kPassName << ": option " << kOptionGraphRunMode << " not set, treat as inference." << std::endl;
        return SceneCheckResult::INFERENCE;
    }
    const char* modeStr = value.GetString();
    if (modeStr == nullptr) {
        return SceneCheckResult::INFERENCE;
    }
    if (static_cast<int32_t>(std::strtol(modeStr, nullptr, kDecimalBase)) == kGraphRunModeTrain) {
        return SceneCheckResult::TRAIN;
    }
    return SceneCheckResult::INFERENCE;
}

// 守卫 G2：平台白名单。老规则拿全名 soc_version 比对，白名单里却混了短名 "Ascend910_93"，
// 故它在 910_93 上从未生效；这里统一用 short_soc_version，并纳入 950。
bool IsSupportedPlatform(int64_t& l2Size)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        ge::SUCCESS) {
        std::cout << kPassName << ": skip, get platform info failed." << std::endl;
        EmitEvent("guard_rejected", "get_platform_info_failed");
        return false;
    }

    const std::string curSoc = platformInfo.str_info.short_soc_version;
    static const std::set<std::string> kSupportSoc = {"Ascend910B", "Ascend910_93", "Ascend950"};
    if (kSupportSoc.count(curSoc) == 0U) {
        std::cout << kPassName << ": skip, platform " << curSoc << " is not supported." << std::endl;
        EmitEvent("guard_rejected", "platform_not_supported");
        return false;
    }

    l2Size = static_cast<int64_t>(platformInfo.soc_info.l2_size);
    return true;
}

// 守卫 G4/G5：x1、x2 必须被本节点独占消费，否则原地写回会踩踏别人的数据。
bool IsInplaceSafe(const GNode& node)
{
    bool isContinuousOutput = false;
    (void)node.GetAttr(AscendString(kAttrContinuousOutput), isContinuousOutput);

    for (int32_t inputIdx = 0; inputIdx < kInputRefNums; ++inputIdx) {
        const std::pair<GNodePtr, int32_t> peer = node.GetInDataNodesAndPortIndexs(inputIdx);
        const GNodePtr producer = peer.first;
        if (producer == nullptr) {
            std::cout << kPassName << ": skip, input " << inputIdx << " has no producer." << std::endl;
            EmitEvent("guard_rejected", "producer_is_null");
            return false;
        }

        if (producer->GetOutDataNodesAndPortIndexs(peer.second).size() > 1U) {
            std::cout << kPassName << ": skip, input " << inputIdx << " is shared by other consumers." << std::endl;
            EmitEvent("guard_rejected", "input_shared_by_other_consumers");
            return false;
        }

        if (producer->GetOutputsSize() > 1U && isContinuousOutput) {
            std::cout << kPassName << ": skip, producer of input " << inputIdx << " has continuous multi-outputs."
                      << std::endl;
            EmitEvent("guard_rejected", "producer_continuous_multi_outputs");
            return false;
        }
    }
    return true;
}

// 守卫 G6：原地收益与 L2 容量相关。太大装不下，太小又不值得。
bool IsShapeSupport(const GNode& node, int64_t l2Size)
{
    TensorDesc x1Desc;
    if (node.GetInputDesc(kInputIdxX1, x1Desc) != GRAPH_SUCCESS) {
        std::cout << kPassName << ": skip, get x1 input desc failed." << std::endl;
        EmitEvent("guard_rejected", "get_x1_desc_failed");
        return false;
    }
    const Shape x1Shape = x1Desc.GetShape();

    if (IsDynamicShape(x1Shape)) {
        const size_t dimNum = x1Shape.GetDimNum();
        if (dimNum == 0U) {
            std::cout << kPassName << ": skip, dynamic shape with zero dim." << std::endl;
            EmitEvent("guard_rejected", "dynamic_shape_zero_dim");
            return false;
        }
        if (x1Shape.GetDim(dimNum - 1U) != kReduceAxisValue) {
            std::cout << kPassName << ": skip, dynamic shape last dim is not " << kReduceAxisValue << "." << std::endl;
            EmitEvent("guard_rejected", "dynamic_shape_reduce_axis_mismatch");
            return false;
        }
        return true;
    }

    if (l2Size <= 0L) {
        std::cout << kPassName << ": skip, invalid l2_size " << l2Size << "." << std::endl;
        EmitEvent("guard_rejected", "invalid_l2_size");
        return false;
    }

    const int64_t x1Size = x1Shape.GetShapeSize() * static_cast<int64_t>(GetSizeByDataType(x1Desc.GetDataType()));
    if (x1Size > l2Size * kL2UpperFactor) {
        std::cout << kPassName << ": skip, x1 size " << x1Size << " far exceeds l2 " << l2Size << "." << std::endl;
        EmitEvent("guard_rejected", "x1_size_exceeds_l2");
        return false;
    }
    if (x1Size * kMainPartsNums < l2Size / kL2LowerFactor) {
        std::cout << kPassName << ": skip, x1 size " << x1Size << " far below l2 " << l2Size << "." << std::endl;
        EmitEvent("guard_rejected", "x1_size_below_l2");
        return false;
    }
    return true;
}

// 守卫 G7：x1/x2/gamma 必须同 dtype，混合类型下原地语义不成立。
bool IsSameInputDataType(const GNode& node)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc gammaDesc;
    if (node.GetInputDesc(kInputIdxX1, x1Desc) != GRAPH_SUCCESS ||
        node.GetInputDesc(kInputIdxX2, x2Desc) != GRAPH_SUCCESS ||
        node.GetInputDesc(kInputIdxGamma, gammaDesc) != GRAPH_SUCCESS) {
        std::cout << kPassName << ": skip, get input desc for dtype check failed." << std::endl;
        EmitEvent("guard_rejected", "get_input_desc_failed");
        return false;
    }

    const DataType x1Dtype = x1Desc.GetDataType();
    if (x1Dtype != x2Desc.GetDataType() || x1Dtype != gammaDesc.GetDataType()) {
        std::cout << kPassName << ": skip, x1/x2/gamma have different dtypes." << std::endl;
        EmitEvent("guard_rejected", "input_dtype_mismatch");
        return false;
    }
    return true;
}

// 逐节点守卫链。全局守卫（场景、平台）在 Run 入口只判一次。
bool MeetGuards(const GNode& node, int64_t l2Size)
{
    const size_t inputNum = node.GetInputsSize();
    if (inputNum != kInputNumWithoutBias && inputNum != kInputNumWithBias) {
        std::cout << kPassName << ": skip, unexpected input num " << inputNum << "." << std::endl;
        EmitEvent("guard_rejected", "unexpected_input_num");
        return false;
    }
    if (node.GetOutputsSize() != kOutputNum) {
        std::cout << kPassName << ": skip, unexpected output num " << node.GetOutputsSize() << "." << std::endl;
        EmitEvent("guard_rejected", "unexpected_output_num");
        return false;
    }
    if (!IsInplaceSafe(node)) {
        return false;
    }
    if (!IsShapeSupport(node, l2Size)) {
        return false;
    }
    if (!IsSameInputDataType(node)) {
        return false;
    }

    std::cout << kPassName << ": all guards passed, input num " << inputNum << "." << std::endl;
    return true;
}

// 建新节点走 OperatorFactory，避免 include proto 头 —— 其 OP_END_FACTORY_REG 展开出
// 内部链接的静态注册对象，第二个 TU 包含会重复注册同一 op type。
bool CreateInplaceNode(Graph& graph, const GNode& oldNode, GNode& newNode)
{
    AscendString oldName;
    if (oldNode.GetName(oldName) != GRAPH_SUCCESS || oldName.GetString() == nullptr) {
        EmitEvent("replacement_failed", "get_old_node_name_failed");
        return false;
    }
    const std::string newName = std::string(oldName.GetString()) + kNewNodeNameSuffix;

    Operator op = OperatorFactory::CreateOperator(newName.c_str(), kInplaceAddLayerNormType);
    newNode = graph.AddNodeByOp(op);

    AscendString newType;
    if (newNode.GetType(newType) != GRAPH_SUCCESS || newType != AscendString(kInplaceAddLayerNormType)) {
        std::cout << kPassName << ": create " << kInplaceAddLayerNormType << " node FAILED." << std::endl;
        EmitEvent("replacement_failed", "create_inplace_node_failed");
        return false;
    }

    // attr 从被替换节点原样读出后透传；读不到时保留算子 IR 的默认值。
    // GNode::SetAttr 的形参是非 const 左值引用，必须先落到具名变量。
    float32_t epsilon = 0.0F;
    if (oldNode.GetAttr(AscendString(kAttrEpsilon), epsilon) == GRAPH_SUCCESS) {
        (void)newNode.SetAttr(AscendString(kAttrEpsilon), epsilon);
    }
    bool additionalOutput = false;
    if (oldNode.GetAttr(AscendString(kAttrAdditionalOutput), additionalOutput) == GRAPH_SUCCESS) {
        (void)newNode.SetAttr(AscendString(kAttrAdditionalOutput), additionalOutput);
    }
    return true;
}

// 输入逐位接线并拷贝 TensorDesc。bias 缺省（4 输入）时第 5 个端口保持未接。
bool RewireInputs(Graph& graph, const GNode& oldNode, GNode& newNode, size_t inputNum)
{
    for (size_t i = 0U; i < inputNum; ++i) {
        const int32_t idx = static_cast<int32_t>(i);
        const std::pair<GNodePtr, int32_t> peer = oldNode.GetInDataNodesAndPortIndexs(idx);
        if (peer.first == nullptr) {
            continue;
        }
        if (graph.AddDataEdge(*peer.first, peer.second, newNode, idx) != GRAPH_SUCCESS) {
            std::cout << kPassName << ": add input edge " << i << " FAILED." << std::endl;
            EmitEvent("replacement_failed", "add_input_edge_failed");
            return false;
        }
        TensorDesc desc;
        if (oldNode.GetInputDesc(idx, desc) == GRAPH_SUCCESS) {
            (void)newNode.UpdateInputDesc(idx, desc);
        }
    }
    return true;
}

// 输出逐位改接并拷贝 TensorDesc。替换前后 shape/dtype 完全相同，直接拷贝，无需 InferShape。
bool RewireOutputs(Graph& graph, GNode& oldNode, GNode& newNode)
{
    for (size_t j = 0U; j < kOutputNum; ++j) {
        const int32_t idx = static_cast<int32_t>(j);
        TensorDesc desc;
        if (oldNode.GetOutputDesc(idx, desc) == GRAPH_SUCCESS) {
            (void)newNode.UpdateOutputDesc(idx, desc);
        }

        // 该输出的所有下游都要改接，漏一个就断图
        const std::vector<std::pair<GNodePtr, int32_t>> consumers = oldNode.GetOutDataNodesAndPortIndexs(idx);
        for (const std::pair<GNodePtr, int32_t>& consumer : consumers) {
            if (consumer.first == nullptr) {
                continue;
            }
            if (graph.RemoveEdge(oldNode, idx, *consumer.first, consumer.second) != GRAPH_SUCCESS) {
                std::cout << kPassName << ": remove output edge " << j << " FAILED." << std::endl;
                EmitEvent("replacement_failed", "remove_output_edge_failed");
                return false;
            }
            if (graph.AddDataEdge(newNode, idx, *consumer.first, consumer.second) != GRAPH_SUCCESS) {
                std::cout << kPassName << ": add output edge " << j << " FAILED." << std::endl;
                EmitEvent("replacement_failed", "add_output_edge_failed");
                return false;
            }
        }
    }
    return true;
}

// 控制边搬运。老规则由 FusionTurbo::MultiInOne 代劳，这里逐边改图必须显式补上，
// 否则 RemoveNode 会连同控制依赖一起丢掉 —— 图不断连，坏的是执行序。
bool RewireControlEdges(Graph& graph, const GNode& oldNode, GNode& newNode)
{
    for (const GNodePtr& src : oldNode.GetInControlNodes()) {
        if (src == nullptr) {
            continue;
        }
        if (graph.AddControlEdge(*src, newNode) != GRAPH_SUCCESS) {
            std::cout << kPassName << ": add in-control edge FAILED." << std::endl;
            EmitEvent("replacement_failed", "add_in_control_edge_failed");
            return false;
        }
    }
    for (const GNodePtr& dst : oldNode.GetOutControlNodes()) {
        if (dst == nullptr) {
            continue;
        }
        if (graph.AddControlEdge(newNode, *dst) != GRAPH_SUCCESS) {
            std::cout << kPassName << ": add out-control edge FAILED." << std::endl;
            EmitEvent("replacement_failed", "add_out_control_edge_failed");
            return false;
        }
    }
    return true;
}

bool RemoveOldNode(Graph& graph, GNode& oldNode, size_t inputNum)
{
    for (size_t i = 0U; i < inputNum; ++i) {
        const int32_t idx = static_cast<int32_t>(i);
        const std::pair<GNodePtr, int32_t> peer = oldNode.GetInDataNodesAndPortIndexs(idx);
        if (peer.first == nullptr) {
            continue;
        }
        if (graph.RemoveEdge(*peer.first, peer.second, oldNode, idx) != GRAPH_SUCCESS) {
            std::cout << kPassName << ": remove input edge " << i << " FAILED." << std::endl;
            EmitEvent("replacement_failed", "remove_input_edge_failed");
            return false;
        }
    }
    if (graph.RemoveNode(oldNode) != GRAPH_SUCCESS) {
        std::cout << kPassName << ": remove old node FAILED." << std::endl;
        EmitEvent("replacement_failed", "remove_old_node_failed");
        return false;
    }
    return true;
}

// 单节点替换：建点 -> 接输入 -> 改接输出 -> 搬控制边 -> 断旧边删旧点
bool ReplaceOneNode(Graph& graph, GNode& oldNode)
{
    std::cout << "Define replacement for " << kPassName << std::endl;
    const size_t inputNum = oldNode.GetInputsSize();

    GNode newNode;
    if (!CreateInplaceNode(graph, oldNode, newNode)) {
        return false;
    }
    if (!RewireInputs(graph, oldNode, newNode, inputNum)) {
        return false;
    }
    if (!RewireOutputs(graph, oldNode, newNode)) {
        return false;
    }
    if (!RewireControlEdges(graph, oldNode, newNode)) {
        return false;
    }
    if (!RemoveOldNode(graph, oldNode, inputNum)) {
        return false;
    }

    std::cout << kPassName << ": replaced, with_bias=" << (inputNum == kInputNumWithBias) << "." << std::endl;
    return true;
}
} // namespace

Status ZInplaceAddLayerNormFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    std::cout << "Define pass entry for " << kPassName << std::endl;
    EmitEvent("pass_begin");

    if (graph == nullptr) {
        EmitEvent("skip", "graph_is_null");
        EmitEvent("pass_end");
        return GRAPH_NOT_CHANGED;
    }

    // 全局守卫：与具体节点无关，只判一次
    const SceneCheckResult scene = CheckScene(passContext);
    if (scene == SceneCheckResult::API_UNAVAILABLE) {
        // 判不出训练场景则整体让位。老规则在更早的 FE 内置批次已跑过，
        // 此处不动图即由它兜底；其白名单外的平台（如 950）则不融合。
        std::cout << kPassName << ": skip, GetOptionValue is unavailable below CANN 9.0.0, "
                  << "stay silent and fall back to the built-in FE rule." << std::endl;
        EmitEvent("skip", "option_api_unavailable_below_9_0_0");
        EmitEvent("pass_end");
        return GRAPH_NOT_CHANGED;
    }
    if (scene == SceneCheckResult::TRAIN) {
        std::cout << kPassName << ": skip, train mode is not supported." << std::endl;
        EmitEvent("guard_rejected", "train_mode_not_supported");
        EmitEvent("pass_end");
        return GRAPH_NOT_CHANGED;
    }

    int64_t l2Size = 0L;
    if (!IsSupportedPlatform(l2Size)) {
        EmitEvent("pass_end");
        return GRAPH_NOT_CHANGED;
    }

    // 扫图取候选。AddLayerNorm 由 FE 内置规则生成，注册阶段的约束见文末。
    std::vector<GNode> candidates;
    for (auto& node : graph->GetDirectNode()) {
        AscendString nodeType;
        if (node.GetType(nodeType) != GRAPH_SUCCESS) {
            continue;
        }
        if (nodeType != AscendString(kAddLayerNormType)) {
            continue;
        }
        EmitEvent("candidate");
        candidates.emplace_back(node);
    }
    if (candidates.empty()) {
        std::cout << kPassName << ": no " << kAddLayerNormType << " node found." << std::endl;
        EmitEvent("pass_end");
        return GRAPH_NOT_CHANGED;
    }

    // 替换失败时整图回退，避免留下半改的图
    Graph originGraph = *graph;
    bool changed = false;
    for (auto& node : candidates) {
        EmitEvent("matched");
        if (!MeetGuards(node, l2Size)) {
            continue;
        }
        EmitEvent("guard_passed");

        if (!ReplaceOneNode(*graph, node)) {
            std::cout << kPassName << ": replacement FAILED, rollback whole graph." << std::endl;
            passContext.SetErrorMessage(AscendString("ZInplaceAddLayerNormFusionPass replacement failed."));
            *graph = originGraph;
            EmitEvent("pass_end");
            return FAILED;
        }
        EmitEvent("applied");
        changed = true;
    }

    EmitEvent("pass_end");
    return changed ? SUCCESS : GRAPH_NOT_CHANGED;
}

// 阶段必须晚于 FE 内置 AddLayerNormFusionPass，否则 AddLayerNorm 尚未生成，匹配静默落空。
// 低于 9.0.0 的头文件编译时整条规则不注册：守卫 G1 依赖的 GetOptionValue 在 8.5.0 上
// 无对外替代，判不出训练场景就不做原地改写，与运行期 API_UNAVAILABLE 分支同一取向。
#if defined(GE_COMPILER_VERSION_NUM) && (GE_COMPILER_VERSION_NUM >= 90000000)
REG_FUSION_PASS(ZInplaceAddLayerNormFusionPass).Stage(CustomPassStage::kAfterBuiltinFusionPass);
#endif
} // namespace ops
