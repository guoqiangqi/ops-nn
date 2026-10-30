/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fusion_pass/quant_bias_optimize_switch_fusion_pass.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <string>

#include "acl/acl_rt.h"
#include "error_util.h"
#include "register/register_custom_pass.h"
#include "version/ge-compiler_version.h"

namespace ops {
namespace {
constexpr const char* const kLogTag = "QuantBiasOptimizeSwitch";
constexpr const char* kQuantBiasOptimize = "ge.experiment.quant_bias_optimize";
constexpr const char* const kQuantBiasOptimizationOpType = "QuantBiasOptimization";
constexpr const char* const kQuantBiasOptimizeSwitch = "quant_bias_optimize_switch";
const int32_t kMinGeCompilerVersion = 90000000;

enum class SwitchStatus {
    ON,
    OFF,
    UNKNOWN,
};

std::string ToLower(const char* value)
{
    std::string result(value == nullptr ? "" : value);
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return result;
}

// 对齐 GE Configuration 的 kSwitchMap 语义：仅 "1"/"true" 视为开启、"0"/"false" 视为关闭，
// 其余值视为非法（GE 侧打 WARNING 后回退默认值=开启），由调用方按默认开启处理
bool ParseSwitchValue(const char* value, bool& isValid)
{
    const std::string lowered = ToLower(value);
    if (lowered == "1" || lowered == "true") {
        isValid = true;
        return true;
    }
    if (lowered == "0" || lowered == "false") {
        isValid = true;
        return false;
    }
    isValid = false;
    return false;
}

// 接口不可用（编译期低于 9.0.0 或运行时高编低跑）或 option 未设置时返回 UNKNOWN，
// 按老 Configuration 默认值语义处理为开关开启（不修改任何节点）
SwitchStatus GetSwitchStatus(ge::CustomPassContext& passContext)
{
#if defined(GE_COMPILER_VERSION_NUM) && (GE_COMPILER_VERSION_NUM >= 90000000)
    // 高编低跑依赖构建后的公共符号弱化，调用前仍须确认运行时支持
    int32_t runtimeVersion = 0;
    char geCompilerName[] = "ge_compiler";
    if (aclsysGetVersionNum(geCompilerName, &runtimeVersion) != ACL_SUCCESS || runtimeVersion < kMinGeCompilerVersion) {
        OPS_LOG_D(kLogTag, "GetOptionValue is unavailable below CANN 9.0.0, treat switch as on.");
        return SwitchStatus::UNKNOWN;
    }
    ge::AscendString optionValue;
    if (passContext.GetOptionValue(ge::AscendString(kQuantBiasOptimize), optionValue) != ge::GRAPH_SUCCESS) {
        OPS_LOG_D(kLogTag, "Option %s is not set, treat switch as on.", kQuantBiasOptimize);
        return SwitchStatus::UNKNOWN;
    }
    const char* valueStr = optionValue.GetString();
    if (valueStr == nullptr) {
        OPS_LOG_D(kLogTag, "Option %s value is null, treat switch as on.", kQuantBiasOptimize);
        return SwitchStatus::UNKNOWN;
    }
    bool isValid = false;
    const bool switchOn = ParseSwitchValue(valueStr, isValid);
    if (!isValid) {
        OPS_LOG_W(kLogTag, "Option %s value [%s] is invalid, treat switch as on.", kQuantBiasOptimize, valueStr);
        return SwitchStatus::UNKNOWN;
    }
    return switchOn ? SwitchStatus::ON : SwitchStatus::OFF;
#else
    (void)passContext;
    OPS_LOG_D(kLogTag, "GetOptionValue is unavailable below CANN 9.0.0, treat switch as on.");
    return SwitchStatus::UNKNOWN;
#endif
}
} // namespace

ge::Status ZQuantBiasOptimizeSwitchFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext)
{
    if (graph == nullptr) {
        OPS_LOG_E(kLogTag, "Graph is null.");
        return ge::FAILED;
    }
    if (GetSwitchStatus(passContext) != SwitchStatus::OFF) {
        return ge::SUCCESS;
    }
    bool changed = false;
    for (const auto& node : graph->GetDirectNode()) {
        ge::AscendString nodeType;
        if (node.GetType(nodeType) != ge::GRAPH_SUCCESS || nodeType.GetString() == nullptr ||
            std::string(nodeType.GetString()) != kQuantBiasOptimizationOpType) {
            continue;
        }
        bool switchOff = false;
        if (node.SetAttr(ge::AscendString(kQuantBiasOptimizeSwitch), switchOff) != ge::GRAPH_SUCCESS) {
            OPS_LOG_E(kLogTag, "Set attr %s failed for node[%s].", kQuantBiasOptimizeSwitch, nodeType.GetString());
            return ge::FAILED;
        }
        OPS_LOG_D(kLogTag, "Set attr %s off for QuantBiasOptimization node successfully.", kQuantBiasOptimizeSwitch);
        changed = true;
    }
    return ge::SUCCESS;
}

ge::Status RunQuantBiasOptimizeSwitch(ge::GraphPtr& graph, ge::CustomPassContext& passContext)
{
    ZQuantBiasOptimizeSwitchFusionPass pass;
    return pass.Run(graph, passContext);
}
__attribute__((used))
const ge::PassReceiver g_quantBiasOptimizeSwitch = ge::PassRegistrationData("ZQuantBiasOptimizeSwitchFusionPass")
                                                       .CustomPassFn(RunQuantBiasOptimizeSwitch)
                                                       .Stage(ge::CustomPassStage::kAfterInferShape);
} // namespace ops
