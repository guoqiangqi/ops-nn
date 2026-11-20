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
 * \file flceg_stage_gemm.h
 * \brief 段3：双反向 GEMM——dgrad = U·weight（K=V）、wgrad = U^T·input（K=BT）。
 *
 * GEMM 段走标准 AscendC::Matmul 高阶 API（DAV_3510 KFC 路径，DESIGN.md §3.1 最终路线）。
 * 【P-1 定稿：KFC client-server 编程模型】3510 的 AscendC::Matmul 在 MIX 编译下按分区路由：
 *   - vec 分区（SPLIT_CORE_VEC）：AscendC::Matmul 别名 = MatmulClient——用户代码在 AIV 驱动
 *     GEMM 调用（SetTensorA/SetSingleShape/IterateAll 均经 client 转发至配对 AIC）；
 *   - cube 分区（SPLIT_CORE_CUBE）：别名 = MatmulServiceAux——REGIST_MATMUL_OBJ 宏在 AIC 分区
 *     启动 KfcServer 服务循环并 return（用户代码不再于 AIC 执行）。
 * 实测证据（probe/POC_CONCLUSIONS.md P-1）：直连 matmul::MatmulImpl + if ASCEND_IS_AIC 用户态
 * GEMM 的形态下 AIC 分区正常而 AIV 分区不执行（心跳探针无落盘）；切换 KFC 模型后 AIV 驱动全链。
 *
 * 确定性（spec determinism）：两 GEMM 仅按 M/N 切多核、K 维不跨核切分（host 侧网格保证）；
 * 单核内 K 循环固定序 FP32 L0C 累加；IterateAll 的 enAtomic 一律传 0（禁原子归约）；
 * 输出前仅一次 FP32→FP16/BF16 舍入（fixpipe 内完成）。
 * wgrad 转置表达：SetTensorA(uGm, isTransposeA=true) 直接表达逻辑 U^T [V,BT]
 * （物理 U [BT,V] = [K,M] 布局），零额外转置搬运；isTrans 与 MatmulType 模板参数严格一致。
 * 任务映射：dgradBlockCnt + wgradBlockCnt 并集在 AIV 全局核号间轮转分块（P-1 实测定稿）。
 */

#ifndef FLCEG_STAGE_GEMM_H
#define FLCEG_STAGE_GEMM_H

#include "kernel_operator.h"
#include "flceg_tiling_data.h"
#include "adv_api/matmul/matmul_intf.h"

using namespace AscendC;

namespace flceg {

template <typename TIn>
class FlcegGemmStage {
public:
    __aicore__ inline FlcegGemmStage() {}
    // 绑定 GM 张量（Matmul 对象由 REGIST_MATMUL_OBJ 统一 Init，此处不调用 mm.Init）
    __aicore__ inline void Init(const FlcegTilingData *__restrict tilingData, GM_ADDR userWorkspace,
        GM_ADDR input, GM_ADDR weight, GM_ADDR inputGradOut, GM_ADDR weightGradOut);
    // 段3：U 全量物化后（AIV 全核屏障放行）由 AIV client 驱动双反向 GEMM
    __aicore__ inline void ProcessDualGemm();

    // ── Matmul 对象（public：REGIST_MATMUL_OBJ 需取址注册；类型经别名按分区路由）──
    // dgrad：M=BT, N=H, K=V；A=U（transA=false），B=weight（transB=false），C=input dtype
    using uTypeDgrad = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, false>;
    using weightType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, false>;
    // wgrad：M=V, N=H, K=BT；A=U^T（transA=true：物理 U [BT,V]=[K,M] 布局），B=input（transB=false）
    using uTypeWgrad = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, true>;
    using inputType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, false>;
    using outType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn>;
    using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn>;
    // fwd（memSave prologue，迭代二启用）：M=stripeRows, N=V, K=H；A=input，B=weight（transB=true），
    // C=FP32（logits 重算累加面；P-1 C=FP32 支持面编译证据）
    using fwdWeightType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, true>;
    using logitsType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;

    Matmul<uTypeDgrad, weightType, outType, biasType> dgradMm_;
    Matmul<uTypeWgrad, inputType, outType, biasType> wgradMm_;
    Matmul<inputType, fwdWeightType, logitsType, biasType> fwdMm_;  // 迭代二启用（编译面闭合）

private:
    const FlcegTilingData *__restrict tilingData_ = nullptr;
    GlobalTensor<TIn> uGm_;          // GM workspace U [BT, V]
    GlobalTensor<TIn> inputGm_;      // [BT, H]
    GlobalTensor<TIn> weightGm_;     // [V, H]
    GlobalTensor<TIn> dgradGm_;      // inputGradOut [BT, H]
    GlobalTensor<TIn> wgradGm_;      // weightGradOut [V, H]

    uint32_t blockIdx_ = 0;
    uint32_t blockDim_ = 0;
    uint32_t bt_ = 0;
    uint32_t v_ = 0;
    uint32_t h_ = 0;
    uint32_t dgradBlockCnt_ = 0;
    uint32_t wgradBlockCnt_ = 0;
};

template <typename TIn>
__aicore__ inline void FlcegGemmStage<TIn>::Init(const FlcegTilingData *__restrict tilingData, GM_ADDR userWorkspace,
    GM_ADDR input, GM_ADDR weight, GM_ADDR inputGradOut, GM_ADDR weightGradOut)
{
    tilingData_ = tilingData;
    bt_ = static_cast<uint32_t>(tilingData->bt);
    v_ = static_cast<uint32_t>(tilingData->v);
    h_ = static_cast<uint32_t>(tilingData->h);
    dgradBlockCnt_ = tilingData->dgradBlockCnt;
    wgradBlockCnt_ = tilingData->wgradBlockCnt;
    blockIdx_ = GetBlockIdx();  // AIV 全局核号（MIX 下 = block_idx * ration + sub_idx）
    blockDim_ = tilingData->blockDim;

    uGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(userWorkspace));
    inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(input));
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(weight));
    dgradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(inputGradOut));
    wgradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(weightGradOut));
    // 注意：mm 对象不在此 Init——REGIST_MATMUL_OBJ 在 kernel 入口统一注册初始化
    // （AIC 分区进 KfcServer 服务循环；AIV 分区建立 client）
}

template <typename TIn>
__aicore__ inline void FlcegGemmStage<TIn>::ProcessDualGemm()
{
    SetAtomicNone();
    const uint32_t totalCnt = dgradBlockCnt_ + wgradBlockCnt_;
    if (totalCnt == 0) {
        return;
    }
    // 统一任务映射：并集轮转分块（AIV 全局核号 i 处理 task i, i+blockDim, ...；P-1 实测定稿）
    const uint32_t dgradMCnt = tilingData_->dgradMIdxCnt;
    const uint32_t dgradNCnt = tilingData_->dgradNIdxCnt;
    const uint32_t dgradScM = static_cast<uint32_t>(tilingData_->dgradT.singleCoreM);
    const uint32_t dgradScN = static_cast<uint32_t>(tilingData_->dgradT.singleCoreN);
    const int32_t dgradK = tilingData_->dgradT.Ka;

    const uint32_t wgradMCnt = tilingData_->wgradMIdxCnt;
    const uint32_t wgradNCnt = tilingData_->wgradNIdxCnt;
    const uint32_t wgradScM = static_cast<uint32_t>(tilingData_->wgradT.singleCoreM);
    const uint32_t wgradScN = static_cast<uint32_t>(tilingData_->wgradT.singleCoreN);
    const int32_t wgradK = tilingData_->wgradT.Ka;

    for (uint32_t t = blockIdx_; t < totalCnt; t += blockDim_) {
        if (t < dgradBlockCnt_) {
            // ── dgrad：inputGrad[M,N] = U[M,K=V]·weight[K=V,N] ──
            const uint32_t mIdx = t / dgradNCnt;
            const uint32_t nIdx = t % dgradNCnt;
            const uint32_t curM = (mIdx == dgradMCnt - 1) ? static_cast<uint32_t>(tilingData_->dgradTailM) : dgradScM;
            const uint32_t curN = (nIdx == dgradNCnt - 1) ? static_cast<uint32_t>(tilingData_->dgradTailN) : dgradScN;
            dgradMm_.SetOrgShape(static_cast<int32_t>(bt_), static_cast<int32_t>(h_), dgradK);
            dgradMm_.SetSingleShape(static_cast<int32_t>(curM), static_cast<int32_t>(curN), dgradK);
            dgradMm_.SetTensorA(uGm_[static_cast<int64_t>(mIdx) * dgradScM * v_], false);
            dgradMm_.SetTensorB(weightGm_[static_cast<int64_t>(nIdx) * dgradScN], false);
            dgradMm_.IterateAll(
                dgradGm_[static_cast<int64_t>(mIdx) * dgradScM * h_ + static_cast<int64_t>(nIdx) * dgradScN], 0);
        } else {
            // ── wgrad：weightGrad[M=V,N] = U^T[M,K=BT]·input[K=BT,N]（isTransposeA 直表转置，免物化）──
            const uint32_t w = t - dgradBlockCnt_;
            const uint32_t mIdx = w / wgradNCnt;
            const uint32_t nIdx = w % wgradNCnt;
            const uint32_t curM = (mIdx == wgradMCnt - 1) ? static_cast<uint32_t>(tilingData_->wgradTailM) : wgradScM;
            const uint32_t curN = (nIdx == wgradNCnt - 1) ? static_cast<uint32_t>(tilingData_->wgradTailN) : wgradScN;
            wgradMm_.SetOrgShape(static_cast<int32_t>(v_), static_cast<int32_t>(h_), wgradK);
            wgradMm_.SetSingleShape(static_cast<int32_t>(curM), static_cast<int32_t>(curN), wgradK);
            wgradMm_.SetTensorA(uGm_[static_cast<int64_t>(mIdx) * wgradScM], true);
            wgradMm_.SetTensorB(inputGm_[static_cast<int64_t>(nIdx) * wgradScN], false);
            wgradMm_.IterateAll(
                wgradGm_[static_cast<int64_t>(mIdx) * wgradScM * h_ + static_cast<int64_t>(nIdx) * wgradScN], 0);
        }
    }
    dgradMm_.End();
    wgradMm_.End();
    PipeBarrier<PIPE_ALL>();
}

}  // namespace flceg

#endif  // FLCEG_STAGE_GEMM_H
