/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_QUANT_PROCESS_FUSION_PASS_H
#define CONV3D_QUANT_PROCESS_FUSION_PASS_H

#include <set>
#include <string>
#include <vector>

#include "../../conv/common/op_graph/fusion_pass/conv_fusion_base_pass.h"
// 功能基类（同事 PR #12341：common/inc|src/op_graph/fusion_pass/bias_optimize_quant_rollback_base.*），
// 本 pass 仅多继承并调用其 API，不在 pass 内实现基类功能。
#include "../../../../common/inc/op_graph/fusion_pass/bias_optimize_quant_rollback_base.h"
#include "platform/soc_spec.h"

namespace Ops {
namespace NN {
namespace Conv {

const std::string FUSION_NAME = "Conv3DQuantProcessFusionPass";
const ge::AscendString PAD = "Pad";

class __attribute__((visibility("default"))) Conv3DQuantProcessFusionPass
    : public ConvFusionBasePass,                       // conv 域基类：图/节点访问与工具能力
      public ops::BiasOptimizeQuantRollbackBase {           // 迁移功能基类：OptimizeMainProc/功能函数/虚定制点
public:
    // 重写 Run：锚点匹配等价旧双 pattern（Quant→Conv3D→Dequant / Quant→Pad→Conv3D→Dequant），
    // 主干复用功能基类 OptimizeMainProc（原 Fusion()）。
    ge::Status Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext) override;

protected:
    void InitMember() override;
    // Run 由本类 override，基类 Run 流程未启用，本接口仅为满足基类纯虚。
    bool MeetRequirements(const ge::GNode& convNode) override;
    std::set<ge::AscendString> GetNodeTypes() const override;
    void PrintGraphStructure() const override;

    // SOC 白名单门控下视为恒支持（UT/离线环境 GELib 未初始化时能力检测必失败，沿 DWConv2D 先例）
    bool CheckOpSupported(const ge::GNode& node) const override;

    // ---- BiasOptimizeQuantRollbackBase 定制点（原 override 关系保留）----
    ge::Status GetCoValue(const ge::GNodePtr& cubeNode, int64_t& co) override;            // filter "N" 轴，不乘 groups
    ge::Status SetDataTypeOfNodes(const ge::GNodePtr& cubeNode) override;              // 含 Pad dtype 刷新
    ge::GNodePtr GetCubeNodeInputNode(const ge::GNodePtr& cubeNode) const override;    // 依据 padNode_ 返回 Pad 或 cube

private:
    // 等价旧 DefinePatterns 双 pattern 的拓扑检查（仅支持 Pad，与旧 conv3d 一致）
    bool CheckQuantChain(const ge::GNode& cubeNode);
    // conv3d 特有：Pad 输入/输出 dtype 刷 FP16（dtype 写入走 UpdateInputDesc/UpdateOutputDesc）
    ge::Status SetPadNodeDataType(ge::GNode& padNode) const;

    ge::GNodePtr quantNode_ = nullptr;
    ge::GNodePtr dequantNode_ = nullptr;
    ge::GNodePtr padNode_ = nullptr;  // 替代旧 pattern PATTERN_PAD
};

} // namespace Conv
} // namespace NN
} // namespace Ops
#endif // CONV3D_QUANT_PROCESS_FUSION_PASS_H