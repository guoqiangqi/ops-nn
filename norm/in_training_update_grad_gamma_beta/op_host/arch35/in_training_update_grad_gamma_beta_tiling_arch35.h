/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * op/op_host/arch35/in_training_update_grad_gamma_beta_tiling_arch35.h
 * =============================================================================
 * ROLE: Header for the host-side Tiling callback of INTrainingUpdateGradGammaBeta
 *       on the arch35 (Ascend 950) platform.  Declares:
 *         - optiling::INTrainingUpdateGradGammaBetaCompileInfo
 *           (TilingParse 载体；本算子无 host 侧编译期信息需要回填——无值依赖输入、
 *            无属性——故为空结构体，仅保留 TilingParse 注册位以对齐范式注册三件套
 *            形态，host tiling 流程 8)
 *         - optiling::INTrainingUpdateGradGammaBetaTilingFunc(gert::TilingContext*)
 *           (the real Tiling function, per the host tiling 流程 of this package)
 *
 * Registration (in the .cpp, host tiling 流程 8):
 *   IMPL_OP_OPTILING(INTrainingUpdateGradGammaBeta)
 *       .Tiling(INTrainingUpdateGradGammaBetaTilingFunc)
 *       .TilingParse<INTrainingUpdateGradGammaBetaCompileInfo>(
 *           TilingParseForINTrainingUpdateGradGammaBeta);
 *   (no .TilingInputsDataDependency — axis=0 + keepdims 为算子内部固定语义，
 *    无 axes/属性值依赖输入，host tiling 流程 2.1)
 *
 * Operator name variants:
 *   - PascalCase:   INTrainingUpdateGradGammaBeta   (registered op type)
 *   - design IR:    INTrainingUpdateGradGammaBeta   (function/struct prefix per host tiling 流程)
 *   - snake_case:   in_training_update_grad_gamma_beta
 *   - UPPER_SNAKE:  IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
 * =============================================================================
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_ARCH35_H
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_ARCH35_H

#include "exe_graph/runtime/tiling_context.h" // gert::TilingContext
#include "graph/types.h"                      // ge::graphStatus

namespace optiling {

/**
 * INTrainingUpdateGradGammaBetaCompileInfo — TilingParse 载体（空结构体）。
 * 本算子无值依赖输入、无属性：TilingParse 无编译期信息需要回填，
 * TilingParseForINTrainingUpdateGradGammaBeta 直接返回 GRAPH_SUCCESS
 * （host tiling 流程 8；平台信息 coreNum/ubSize 由 TilingFunc 运行期经
 *  context->GetPlatformInfo() + PlatformAscendC 查询，host tiling 流程 3.1）。
 */
struct INTrainingUpdateGradGammaBetaCompileInfo {};

/**
 * INTrainingUpdateGradGammaBetaTilingFunc — the real host tiling callback.
 *
 * Pipeline (host tiling 流程 9, 顺序不可换):
 * 注：注释中的 N.N 编号为各文件内部分段/流程编号（对应代码分段注释与函数名），不指向任何仓外文档。
 *   GetPlatformInfo (5 参数非 0 校验) → ValidateInputs (null → dtype → format →
 *   rank → shape 一致性 → 负维；违约 GRAPH_FAILED 不进任何 tilingKey) →
 *   空 tensor 短路 (EMPTY_A > EMPTY_R, key=2) → 合轴四步 (去1 → 合轴 → 补
 *   leading A → 补 R 增广) → ComputeAUbFactor / ComputeRUbFactor /
 *   ExpandAIfRFullyLoaded → ComputeFusedALoopSplit + ComputeRLoopCnt →
 *   ShouldUseGroup 二分 (group: key=1 + SetScheduleMode(1) / base: key=0) →
 *   填 TilingData → SetBlockDim(max(usedCoreNum,1)) → SetWorkspaceSize。
 *
 * Returns ge::GRAPH_SUCCESS on success (including the empty short-circuit),
 * ge::GRAPH_FAILED on any 契约校验 / 平台 / 预算 guard failure.
 */
ge::graphStatus INTrainingUpdateGradGammaBetaTilingFunc(gert::TilingContext* context);

} // namespace optiling

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_ARCH35_H
