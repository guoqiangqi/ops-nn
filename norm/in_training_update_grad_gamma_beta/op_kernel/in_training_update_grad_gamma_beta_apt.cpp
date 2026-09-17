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
 * op/op_kernel/in_training_update_grad_gamma_beta_apt.cpp
 * =============================================================================
 * Role: Ascend C kernel entry point (APT entry) for INTrainingUpdateGradGammaBeta
 *       on arch35 (Ascend 950) — Reduction 范式 Tuple Reduce 变体
 *       (N_REDUCES = 2: 0 = res_gamma→pd_gamma, 1 = res_beta→pd_beta).
 *
 * 实现口径: kernel 共享流程 1 入口代码（template<bool isGroup,
 * bool isEmptyTensor> 三路 if constexpr 编译期分发）+ kernel 入口骨架
 * + reduction 范式入口规则 1 约束：
 * 注：注释中的 N.N 编号为各文件内部分段/流程编号（对应代码分段注释与函数名），不指向任何仓外文档。
 *   - REGISTER_NONE_TILING + 各分支 GET_TILING_DATA_WITH_STRUCT（双 struct：
 *     Base/Group 用 INTrainingUpdateGradGammaBetaTilingData，Empty 用
 *     INTrainingUpdateGradGammaBetaEmptyTilingData）；
 *   - AscendC::TPipe pipe 统一在入口申请，以指针传入各模板；
 *   - 入口模板参数与 TilingKey 字段一一对应、顺序一致（isGroup/isEmptyTensor
 *     双 bool，arch35/in_training_update_grad_gamma_beta_struct.h TPL 声明）；
 *   - __global__ 模板参数仅含 TilingKey 各字段，禁止加 typename D_T（dtype 走
 *     DTYPE_RES_GAMMA 编译期实例化，fp32 唯一恒 float）；
 *   - 入参顺序 = 算子原型定义顺序（res_gamma, res_beta, pd_gamma, pd_beta）
 *     + 末尾固定 workspace + tiling；kernel 符号名 in_training_update_grad_gamma_beta
 *     与 OpDef opFile.value 一致。
 * =============================================================================
 */

#include "arch35/in_training_update_grad_gamma_beta_base.h"
#include "arch35/in_training_update_grad_gamma_beta_group.h"
#include "arch35/in_training_update_grad_gamma_beta_empty.h"

template <bool isGroup, bool isEmptyTensor>
__global__ __aicore__ void in_training_update_grad_gamma_beta(GM_ADDR res_gamma, GM_ADDR res_beta, GM_ADDR pd_gamma,
                                                              GM_ADDR pd_beta, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_NONE_TILING;
    AscendC::TPipe pipe;             // 统一在入口申请 TPipe，以指针传入各模板
    constexpr int32_t N_REDUCES = 2; // 0 = res_gamma→pd_gamma，1 = res_beta→pd_beta

    if constexpr (isEmptyTensor) { // tilingKey=2：EMPTY_A / EMPTY_R 共用，kernel 内按 usedCoreNum 区分
        GET_TILING_DATA_WITH_STRUCT(INTrainingUpdateGradGammaBetaEmptyTilingData, tilingData, tiling);
        NsINTrainingUpdateGradGammaBeta::INTrainingUpdateGradGammaBetaEmptyKernel<DTYPE_RES_GAMMA> op;
        op.Init(pd_gamma, pd_beta, &tilingData, &pipe);
        for (int processIdx = 0; processIdx < N_REDUCES; processIdx++) {
            op.Process(processIdx); // 跨过程 WAR：全局首轮跳 WaitFlag、全局末轮跳 SetFlag（9.2）
        }
    } else if constexpr (isGroup) { // tilingKey=1：A×R 2D 分核，Phase 1 → SyncAll → Phase 2
        GET_TILING_DATA_WITH_STRUCT(INTrainingUpdateGradGammaBetaTilingData, tilingData, tiling);
        NsINTrainingUpdateGradGammaBeta::INTrainingUpdateGradGammaBetaGroupKernel<DTYPE_RES_GAMMA> op;
        op.InitGroup(res_gamma, res_beta, pd_gamma, pd_beta, workspace, &tilingData, &pipe);
        for (int processIdx = 0; processIdx < N_REDUCES; processIdx++) {
            op.ProcessGroup(processIdx);
            AscendC::SyncAll(); // 兜住 workspace WAR 与 UB 侧跨过程 WAR（base/empty 不加 SyncAll，9.2）
        }
    } else { // tilingKey=0：A 方向分核，核间无依赖
        GET_TILING_DATA_WITH_STRUCT(INTrainingUpdateGradGammaBetaTilingData, tilingData, tiling);
        NsINTrainingUpdateGradGammaBeta::INTrainingUpdateGradGammaBetaBaseKernel<DTYPE_RES_GAMMA> op;
        op.Init(res_gamma, res_beta, pd_gamma, pd_beta, &tilingData, &pipe);
        for (int processIdx = 0; processIdx < N_REDUCES; processIdx++) {
            op.Process(processIdx); // 跨过程 WAR：全局首轮/末轮跳 flag 规则见 kernel 共享流程 9.2
        }
    }
}
