/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad_tiling_arch35.h
 * \brief fused_linear_cross_entropy_loss_grad A5（arch35）host tiling 声明。
 *
 * A5 tiling 实现全部物理隔离于 op_host/arch35/（DESIGN.md §2.2 三类改动边界）；
 * 由共享根 tiling 入口的运行期 soc 分发桩调用（D-1 方案，DESIGN.md §3.4）。
 * 共享消费 kernel 侧 plain struct（flceg_tiling_data.h）与 TPL 声明（flceg_tiling_key.h），
 * host 侧 GET_TPL_TILING_KEY 按 T_IDX → T_IN → MODE 声明顺序编码（KEY = mode×4 + inDtype×2 + idxDtype）。
 */

#ifndef FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_ARCH35_H
#define FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_ARCH35_H

#include "exe_graph/runtime/tiling_context.h"
// 本文件位于 op_host/arch35/：经 ../../ 回到算子根目录再进入 op_kernel/arch35/
#include "../../op_kernel/arch35/flceg_tiling_data.h"
#include "../../op_kernel/arch35/flceg_tiling_key.h"

// A5 arch35 tiling 入口：由根注册入口 FusedLinearCrossEntropyLossGradTilingFunc 内的
// 运行期 soc 分发桩调用（非 #ifdef；弱符号声明见根 tiling.cpp）。
// 注意：与根 tiling.cpp 的弱符号声明一致，必须位于 namespace optiling 内（符号一致性，
// 否则弱引用解析为空、分发桩静默回退 A2/3 路径——见 probe/POC_CONCLUSIONS.md P-2 证据）。
namespace optiling {
ge::graphStatus FusedLinearCrossEntropyLossGradTilingArch35(gert::TilingContext *context);
}  // namespace optiling

#endif  // FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_ARCH35_H
