/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV2D_QUANT_PROCESS_BASE_STUB_H
#define CONV2D_QUANT_PROCESS_BASE_STUB_H

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ge/ge_api_error_codes.h"
#include "graph/gnode.h"
#include "graph/graph.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace BiasOptQuantRollbackStub {

// 临时替身：从 canndev BiasOptimizeQuantRollbackBase 按 conv2d 走到的路径摘取，供本 pass 单独验证。
// 公共 base 由其他人负责迁移，联调时删除本文件并切换公共实现（见 task12 design.md §4 联调契约）。
// 老 base 的 conv2d 覆写钩子在此显式参数化：
//   GetCoValue            -> QuantRollbackPattern::co（由本 pass 计算后传入）
//   GetCubeNodeInputNode  -> QuantRollbackPattern::nodeAfterQuant（越过 Pad 的 quant 后继）
//   SetDataTypeOfNodes     -> SetDtypeFn 回调（本 pass 提供，含 Pad dtype 修正）

enum class QuantProcessMode { BIAS_OPTIMIZE = 0, QUANT_ROLLBACK, QUANT_UNDEFINED };

enum class HostOpMode {
    WEIGHT_ROLL_BACK_MODE = 0,
    BIAS_ROLL_BACK_MODE = 1,
    BIAS_OPTIMIZATION_MODE = 2,
    MODE_BOTTOM = 6
};

struct QuantRollbackPattern {
    ge::GNodePtr cubeNode = nullptr;
    ge::GNodePtr dequantNode = nullptr;
    ge::GNodePtr quantNode = nullptr;
    ge::GNodePtr weightConstNode = nullptr;
    ge::GNodePtr ascendWeightQuantNode = nullptr;
    int64_t co = 1;                        // GetCoValue 结果（造零 bias 的元素数）
    ge::GNodePtr nodeAfterQuant = nullptr; // 越 Pad 后的 quant 直接后继（摘 quant 边目标）
};

struct FusionResult {
    std::vector<ge::GNode> nodesAfterFuse;   // 融合后保留在图中的新节点（ReportFuse 用）
    std::vector<ge::GNodePtr> nodesToRemove; // 待删除节点（ReportFuse 之后由调用方 RemoveNode）
};

using SetDtypeFn = std::function<ge::Status(ge::Graph&, ge::GNode&)>;

// 能力原语（老 fe::CheckOpSupported 的等价判定，见 design.md §5.3）
bool IsCubeNodeSupported(const ge::GNode& cubeNode);
bool IsCubeSupportDtype(const ge::GNode& cubeNode, const ge::DataType& dtype);

// Conv2D groups attr 透传至 AscendWeightQuant
ge::Status SetGroupInfoForAscendWeightQuantNodes(const ge::GNode& cubeNode);

// BIAS_OPTIMIZE 分支：offset 移植 + 无 bias 造零 + 插 QuantBiasOptimization host op
ge::Status BiasOptimize(ge::Graph& graph, QuantRollbackPattern& pattern, FusionResult& result);

// QUANT_ROLLBACK 分支：插 WeightRollBack/BiasRollBack host op + 摘 quant/dequant 边 + dtype 回调
ge::Status QuantRollback(ge::Graph& graph, QuantRollbackPattern& pattern, const SetDtypeFn& setDtype,
                         FusionResult& result);

} // namespace BiasOptQuantRollbackStub
} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV2D_QUANT_PROCESS_BASE_STUB_H
