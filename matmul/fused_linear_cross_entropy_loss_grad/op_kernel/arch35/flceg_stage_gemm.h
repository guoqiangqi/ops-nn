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
 * \brief GEMM 段：fwdGemm（省显存 prologue，迭代二）+ 双反向 GEMM——dgrad = U·weight（K=V）、
 *        wgrad = U^T·input（K=BT）。
 *
 * GEMM 段走标准 AscendC::Matmul 高阶 API（DAV_3510 KFC 路径，DESIGN.md §3.1 最终路线）。
 * 【P-1 定稿：KFC client-server 编程模型】3510 的 AscendC::Matmul 在 MIX 编译下按分区路由：
 *   - vec 分区（SPLIT_CORE_VEC）：AscendC::Matmul 别名 = MatmulClient——用户代码在 AIV 驱动
 *     GEMM 调用（SetTensorA/SetSingleShape/IterateAll 均经 client 转发至配对 AIC）；
 *   - cube 分区（SPLIT_CORE_CUBE）：别名 = MatmulServiceAux——REGIST_MATMUL_OBJ 宏在 AIC 分区
 *     启动 KfcServer 服务循环并 return（用户代码不再于 AIC 执行）。
 * 实测证据（probe/POC_CONCLUSIONS.md P-1）：直连 matmul::MatmulImpl + if ASCEND_IS_AIC 用户态
 * GEMM 的形态下 AIC 分区正常而 AIV 分区不执行（心跳探针无落盘）；切换 KFC 模型后 AIV 驱动全链。
 * 【client 同步语义】IterateAll 默认 sync=true：client 阻塞至 AIC 完成 GEMM 且 fixpipe 写回
 * （matmul_server.h NotifyEvent<PIPE_FIX>），故 client 请求返回后其 C 面 GM 写入已就绪
 * （flat_quant_high.h 同款 AIV client 驱动 GEMM → 同核直读 GM workspace 先例）。
 *
 * 确定性（spec determinism）：全部 GEMM 仅按 M/N 切多核、K 维不跨核切分（host 侧网格保证）；
 * 单核内 K 循环固定序 FP32 L0C 累加；IterateAll 的 enAtomic 一律传 0（禁原子归约）；
 * 输出前仅一次 FP32→FP16/BF16 舍入（fixpipe 内完成）。
 * wgrad 转置表达：SetTensorA(uGm, isTransposeA=true) 直接表达逻辑 U^T [V,BT]
 * （物理 U [BT,V] = [K,M] 布局），零额外转置搬运；isTrans 与 MatmulType 模板参数严格一致。
 * fwdGemm（省显存段1）：SetTensorB(weight, isTransposeB=true) 表达 weight^T（物理 weight [V,H] 即
 * weight^T 的 [N,K] 物理形态）；M 按 stripe 行块切分（A=input 行连续）、N 按列块切分（transB 列切片
 * 语义：块基址 = weight + n0×H，物理行 [n0, n0+curN)）——穿刺简化项（transB N 切分）在主线闭合。
 * 任务映射：并集轮转分块，stride = blockDim × GetTaskRation()（AIV 全局核号 [0, aivStride)），
 * 消除 t ≥ blockDim 任务的重复执行（P-1 定稿轮转映射的 stride 修正）。
 */

#ifndef FLCEG_STAGE_GEMM_H
#define FLCEG_STAGE_GEMM_H

#include "kernel_operator.h"
#include "flceg_tiling_data.h"
#include "adv_api/matmul/matmul_intf.h"

using namespace AscendC;

// STYLE-1.7：命名空间对齐仓内 Kernel 固定约定 Ns{OpName}
namespace NsFusedLinearCrossEntropyLossGrad {

template <typename TIn>
class FlcegGemmStage {
public:
    __aicore__ inline FlcegGemmStage() {}
    // 绑定 GM 张量（Matmul 对象由 REGIST_MATMUL_OBJ 统一 Init，此处不调用 mm.Init）
    __aicore__ inline void Init(const FusedLinearCrossEntropyLossGradTilingData *__restrict tilingData,
        GM_ADDR userWorkspace, GM_ADDR input, GM_ADDR weight, GM_ADDR inputGradOut, GM_ADDR weightGradOut);
    // 段1（memSave）：AIV client 驱动 wave 内两 stripe 的 fwdGemm 块（logits FP32 直写槽 s%2）
    __aicore__ inline void ProcessFwdWave(uint32_t wave);
    // 段1 收尾：fwd Matmul 对象 End（全部 wave 完成后一次；per-object 消息，不终止 KfcServer）
    __aicore__ inline void EndFwd();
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
    // fwd（memSave prologue）：M=stripeRows, N=V, K=H；A=input，B=weight（transB=true），
    // C=FP32（logits 重算累加面；P-1 C=FP32 支持面 + probe_memsave NPU 验证）
    using fwdWeightType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, true>;
    using logitsType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;

    Matmul<uTypeDgrad, weightType, outType, biasType> dgradMm_;
    Matmul<uTypeWgrad, inputType, outType, biasType> wgradMm_;
    Matmul<inputType, fwdWeightType, logitsType, biasType> fwdMm_;

private:
    const FusedLinearCrossEntropyLossGradTilingData *__restrict tilingData_ = nullptr;
    GlobalTensor<TIn> uGm_;          // GM workspace U [BT, V]
    GlobalTensor<TIn> inputGm_;      // [BT, H]
    GlobalTensor<TIn> weightGm_;     // [V, H]
    GlobalTensor<TIn> dgradGm_;      // inputGradOut [BT, H]
    GlobalTensor<TIn> wgradGm_;      // weightGradOut [V, H]
    GlobalTensor<float> logitsGm_;   // memSave：fwdGemm logits 双缓冲槽（wsUSize 之后，2×[R,V] FP32）

    uint32_t blockIdx_ = 0;      // AIV 全局核号（MIX 下 = block_idx * ration + sub_idx）
    uint32_t blockDim_ = 0;
    uint32_t aivStride_ = 1;     // AIV 参与核总数（blockDim × GetTaskRation()；任务轮转 stride）
    uint32_t bt_ = 0;
    uint32_t v_ = 0;
    uint32_t h_ = 0;
    uint32_t stripeRows_ = 0;
    uint32_t stripeCnt_ = 0;
    uint32_t fwdMIdxCnt_ = 0;
    uint32_t fwdNIdxCnt_ = 0;
    uint32_t dgradBlockCnt_ = 0;
    uint32_t wgradBlockCnt_ = 0;
};

template <typename TIn>
__aicore__ inline void FlcegGemmStage<TIn>::Init(const FusedLinearCrossEntropyLossGradTilingData *__restrict tilingData,
    GM_ADDR userWorkspace, GM_ADDR input, GM_ADDR weight, GM_ADDR inputGradOut, GM_ADDR weightGradOut)
{
    tilingData_ = tilingData;
    bt_ = static_cast<uint32_t>(tilingData->bt);
    v_ = static_cast<uint32_t>(tilingData->v);
    h_ = static_cast<uint32_t>(tilingData->h);
    stripeRows_ = tilingData->stripeRows;
    stripeCnt_ = tilingData->stripeCnt;
    fwdMIdxCnt_ = tilingData->fwdMIdxCnt;
    fwdNIdxCnt_ = tilingData->fwdNIdxCnt;
    dgradBlockCnt_ = tilingData->dgradBlockCnt;
    wgradBlockCnt_ = tilingData->wgradBlockCnt;
    blockIdx_ = GetBlockIdx();  // AIV 全局核号（MIX 下 = block_idx * ration + sub_idx）
    blockDim_ = tilingData->blockDim;
    // 任务轮转 stride：AIV 全局核号 [0, blockDim×ration)；stride 取 AIV 总数消除 t≥blockDim 的
    // 重复执行（P-1 轮转映射对任意核号范围安全的定稿语义）
    const int64_t taskRation = GetTaskRation();
    // RED-1：乘积为 0 时短路取 1，消除 t += 0 死循环隐患（host 侧 HOST-3 已拦零值，此处为纵深防御）
    aivStride_ = blockDim_ * static_cast<uint32_t>(taskRation > 0 ? taskRation : 1);
    if (aivStride_ == 0) {
        aivStride_ = 1;
    }

    uGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(userWorkspace));
    inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(input));
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(weight));
    dgradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(inputGradOut));
    wgradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(weightGradOut));
    // memSave logits 双缓冲槽：布局 = [U | slot0 [R,V] FP32 | slot1 [R,V] FP32]（DESIGN §3.8）
    logitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(userWorkspace) +
        tilingData->wsUSize / static_cast<int64_t>(sizeof(float)));
    // 注意：mm 对象不在此 Init——REGIST_MATMUL_OBJ 在 kernel 入口统一注册初始化
    // （AIC 分区进 KfcServer 服务循环；AIV 分区建立 client）
}

template <typename TIn>
__aicore__ inline void FlcegGemmStage<TIn>::ProcessFwdWave(uint32_t wave)
{
    SetAtomicNone();
    const uint32_t s0 = wave * FLCEG_STRIPES_PER_WAVE;  // GEN-4.2：每 wave stripe 数
    const uint32_t s1 = s0 + 1;
    const bool hasS1 = s1 < stripeCnt_;
    // stripe 行数：尾 stripe 取 stripeTailRows（< R，SetSingleShape 尾块路径）
    const uint32_t rows0 = (s0 == stripeCnt_ - 1) ?
        static_cast<uint32_t>(bt_ - (stripeCnt_ - 1) * stripeRows_) : stripeRows_;
    const uint32_t rows1 = hasS1 ?
        ((s1 == stripeCnt_ - 1) ? static_cast<uint32_t>(bt_ - (stripeCnt_ - 1) * stripeRows_) : stripeRows_) : 0;
    const uint32_t scM = static_cast<uint32_t>(tilingData_->fwdT.singleCoreM);
    const uint32_t scN = static_cast<uint32_t>(tilingData_->fwdT.singleCoreN);
    const int32_t fwdK = tilingData_->fwdT.Ka;  // K=H 全长（K 维不切，固定序 FP32 L0C 累加）
    const uint32_t mCnt0 = (rows0 + scM - 1) / scM;
    const uint32_t mCnt1 = hasS1 ? (rows1 + scM - 1) / scM : 0;
    const uint32_t blocks0 = mCnt0 * fwdNIdxCnt_;
    const uint32_t totalBlocks = blocks0 + mCnt1 * fwdNIdxCnt_;

    // wave 内 fwd 块任务在全部 AIV 间轮转分块；每块 = (stripe, mIdx, nIdx)
    for (uint32_t t = blockIdx_; t < totalBlocks; t += aivStride_) {
        uint32_t stripe;
        uint32_t mIdx;
        uint32_t nIdx;
        if (t < blocks0) {
            stripe = s0;
            mIdx = t / fwdNIdxCnt_;
            nIdx = t % fwdNIdxCnt_;
        } else {
            // STYLE-1.6：s1 任务块内的线性偏移下标（曾用单字母 u，与中间矩阵 U 语义冲突）
            const uint32_t taskIdxInS1 = t - blocks0;
            stripe = s1;
            mIdx = taskIdxInS1 / fwdNIdxCnt_;
            nIdx = taskIdxInS1 % fwdNIdxCnt_;
        }
        const uint32_t rows = (stripe == s0) ? rows0 : rows1;
        const uint32_t rowInStripe = mIdx * scM;
        const uint32_t curM = (rowInStripe + scM <= rows) ? scM : (rows - rowInStripe);  // M 尾块
        const uint32_t colBase = nIdx * scN;
        const uint32_t curN = (colBase + scN <= v_) ? scN : (v_ - colBase);              // N 尾块（transB 列切分）
        const uint32_t slot = stripe & 1U;
        const int64_t slotBase = static_cast<int64_t>(slot) * stripeRows_ * v_;
        // A=input 行块（非转置：物理行连续，基址 = input + (s·R + m0)·H）
        // B=weight^T 列块（transB：物理行 [n0, n0+curN)，基址 = weight + n0·H）
        // C=logits 槽（[R,V] 行 stride=V）：基址 = slot + m0·V + n0
        fwdMm_.SetOrgShape(static_cast<int32_t>(rows), static_cast<int32_t>(v_), fwdK);
        fwdMm_.SetSingleShape(static_cast<int32_t>(curM), static_cast<int32_t>(curN), fwdK);
        fwdMm_.SetTensorA(inputGm_[(static_cast<int64_t>(stripe) * stripeRows_ + rowInStripe) * h_], false);
        fwdMm_.SetTensorB(weightGm_[static_cast<int64_t>(colBase) * h_], true);
        fwdMm_.IterateAll(
            logitsGm_[slotBase + static_cast<int64_t>(rowInStripe) * v_ + colBase], 0);
    }
}

template <typename TIn>
__aicore__ inline void FlcegGemmStage<TIn>::EndFwd()
{
    fwdMm_.End();
}

template <typename TIn>
__aicore__ inline void FlcegGemmStage<TIn>::ProcessDualGemm()
{
    SetAtomicNone();
    const uint32_t totalCnt = dgradBlockCnt_ + wgradBlockCnt_;
    if (totalCnt == 0) {
        return;
    }
    // 统一任务映射：并集轮转分块（AIV 全局核号 i 处理 task i, i+aivStride_, ...；
    // stride = AIV 总数（blockDim×ration），消除 t ≥ blockDim 的重复执行——P-1 定稿轮转映射）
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

    for (uint32_t t = blockIdx_; t < totalCnt; t += aivStride_) {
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
            // STYLE-1.6（二轮复检）：wgrad 任务块内的线性偏移下标（曾用单字母 w，与
            // 权重矩阵 weight/wgrad 前缀语义冲突；:174 taskIdxInS1 同款）
            const uint32_t taskIdxInWgrad = t - dgradBlockCnt_;
            const uint32_t mIdx = taskIdxInWgrad / wgradNCnt;
            const uint32_t nIdx = taskIdxInWgrad % wgradNCnt;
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
    // KERNEL-11：实际依赖仅为双反向 GEMM 写回（fixpipe/MTE3）完成的串行化，
    // 改用细粒度 PIPE_MTE3 屏障（禁 PIPE_ALL 全流水阻塞；P-1 client 同步语义已保证
    // IterateAll 返回即本核块完成，此处为写回排空的收尾屏障）
    PipeBarrier<PIPE_MTE3>();
}

}  // namespace NsFusedLinearCrossEntropyLossGrad

#endif  // FLCEG_STAGE_GEMM_H
