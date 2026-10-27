/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sync_batch_norm_gather_stats_n_empty.h
 * \brief 空进(N==0)非空出兜底 kernel：total_sum/total_square_sum/sample_count 为空、
 *        4 个 (C,) 输出非空时，输入无意义，按 GPU 公式直落填值（PyTorch v2.7.1
 *        batch_norm_reduce_statistics 全空场景的公式副作用）：batch_mean 填 0
 *        （avg=0）、batch_invstd 填 NaN（unbiased_invstd 由 0/(0-1) 发散）、
 *        running_mean/running_var 更新输出 = (1-momentum)·输入（m·avg=0、
 *        m·unbiasedVar=m·(-0)=±0 不改变衰减值），即空 batch 下 running 统计
 *        纯衰减。空模板等价 elementwise 计算（2 个固化值输出 + 2 个标量乘输出）。
 *
 *        实现风格对齐仓内真实算子 norm/euclidean_norm 空模板与本算子 n_full_load
 *        模板：TQue 双队列（VECIN 装载 + VECOUT 搬出，各 depth 2 双缓冲）；分核/
 *        分 UB 仿 ElewiseTiling 切分契约（尾块固定为最后一块，GM 偏移
 *        blockFormer*blockIdx + ubLoopIdx*ubFormer，末循环长度 ubTail 收尾；host 侧
 *        不直调模板 tiling，保持空模板对模板演进的稳定）。计算形态按算子粒度选型：
 *        单计算用 memory base 张量接口（Duplicate 填值 / fp32 Muls 标量乘，掩码与
 *        lane 语义由接口托管）；fp16/bf16 的"装载→升 fp32→标量乘→舍回→存储"多算子
 *        链合并为单个 asc_vf_call VF（寄存器域完成，fp32 中间量不占 UB）。
 *
 *        免显式同步：队列事件链覆盖每个 slot 的全部访问事件——
 *          in slot:  Alloc → MTE2 写入(DataCopyPad) → EnQue/DeQue(MTE2→V) → V 读
 *                    (Muls/VF) → Free(V→MTE2)
 *          out slot: Alloc → V 写(Duplicate/Muls/VF) → EnQue/DeQue(V→MTE3) →
 *                    MTE3 读(DataCopyPad) → Free(MTE3→V)
 *        running 标量乘经 V 中转（in slot 读入 → V 计算 → out slot 搬出）：VECIN
 *        队列 free 事件不追踪 MTE3，装载后直存 GM 存在跨迭代 slot 复用 WAR 竞态；
 *        经 V 中转后两队列事件链完备，无需 Mutex。
 *
 *        精度链路（fp16/bf16）同本算子 n_full_load 与 GPU accfloat 链路：VF 内
 *        UNPACK_B16 装载 → Cast 升 fp32（castTraitB162B32）→ Muls 标量乘 →
 *        单次舍入回 T（castTraitB32B16，CAST_RINT）→ PACK_B32 存储，b32 lane 纪律
 *        每 rep 处理 VL_BYTES/4 个元素、掩码取 float lane（同 n_full_load）；fp32
 *        直乘无中转。
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H
#define SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "sync_batch_norm_gather_stats_struct.h"

namespace SyncBatchNormGatherStats {
using namespace AscendC;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

// 寄存器宽度经 API 运行时获取，禁止写死
constexpr uint32_t VL_BYTES_EMPTY = platform::GetVRegSize();

// fp16/bf16 标量乘 VF：装载→升 fp32→(1-momentum) 乘→单次舍回 T→存储 多算子链
// 合并为单个 VF，寄存器域完成（fp32 中间量不占 UB）。指令序列同本算子 n_full_load
// 的 b16 load/store 纪律：b32 lane 语义每 rep 处理 VL_BYTES/4 个元素、掩码取
// float lane（UpdateMask 引用消耗，末段掩码自然收住）
template <typename T>
__simd_vf__ inline void ScaleB16VfImpl(__ubuf__ T* inPtr, __ubuf__ T* outPtr, float oneMinusMomentum,
                                       uint32_t totalElems, uint16_t repeatTime)
{
    constexpr uint32_t repPerVf = VL_BYTES_EMPTY / sizeof(float);
    RegTensor<T> b16Reg;
    RegTensor<float> f32Reg;
    MaskReg mask;
    uint32_t remaining = totalElems;

    for (uint16_t i = 0; i < repeatTime; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(repPerVf);
        mask = UpdateMask<float>(remaining);
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(b16Reg, inPtr + off);
        Cast<float, T, castTraitB162B32>(f32Reg, b16Reg, mask);
        Muls(f32Reg, f32Reg, oneMinusMomentum, mask);
        Cast<T, float, castTraitB32B16>(b16Reg, f32Reg, mask);
        StoreAlign<T, StoreDist::DIST_PACK_B32>(outPtr + off, b16Reg, mask);
    }
}

template <typename T>
class SyncBatchNormGatherStatsNEmpty {
public:
    __aicore__ inline SyncBatchNormGatherStatsNEmpty(const SyncBatchNormGatherStatsNEmptyTilingData* tilingData,
                                                     TPipe* pipeIn)
    {
        this->pipe = pipeIn;
        this->momentum = tilingData->momentum;
        this->blockFormer = tilingData->blockFormer;
        this->ubFormer = tilingData->ubFormer;
        this->ubLoopOfFormerBlock = tilingData->ubLoopOfFormerBlock;
        this->ubLoopOfTailBlock = tilingData->ubLoopOfTailBlock;
        this->ubTailOfFormerBlock = tilingData->ubTailOfFormerBlock;
        this->ubTailOfTailBlock = tilingData->ubTailOfTailBlock;
        this->elemNum = tilingData->elemNum;
    }

    __aicore__ inline void Init(GM_ADDR running_mean, GM_ADDR running_var, GM_ADDR batch_mean, GM_ADDR batch_invstd,
                                GM_ADDR running_mean_update, GM_ADDR running_var_update)
    {
        // GPU 公式标量因子：avg=0、unbiasedVar=-0 → running 更新输出 = (1-momentum)·输入
        this->oneMinusMomentum = 1.0f - momentum;
        runningMeanInGm.SetGlobalBuffer((__gm__ T*)running_mean);
        runningVarInGm.SetGlobalBuffer((__gm__ T*)running_var);
        batchMeanGm.SetGlobalBuffer((__gm__ T*)batch_mean);
        batchInvstdGm.SetGlobalBuffer((__gm__ T*)batch_invstd);
        runningMeanOutGm.SetGlobalBuffer((__gm__ T*)running_mean_update);
        runningVarOutGm.SetGlobalBuffer((__gm__ T*)running_var_update);
        // 双队列各 depth 2（同 euclidean_norm 空模板/本算子族模板双缓冲惯例）：
        // in slot 事件链 MTE2↔V、out slot 事件链 V↔MTE3，slot 全部访问事件被覆盖；
        // slot 容量取 ElewiseTiling 的 elemNum（每循环最大元素数）
        pipe->InitBuffer(copyInQue, DOUBLE_BUFFER, elemNum * sizeof(T));
        pipe->InitBuffer(outQue, DOUBLE_BUFFER, elemNum * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        // ElewiseTiling 契约（同 sigmoid）：末块为尾块，其余为 former 块
        const bool isTailBlock = (GetBlockIdx() == GetBlockNum() - 1);
        const int64_t ubLoopNum = isTailBlock ? ubLoopOfTailBlock : ubLoopOfFormerBlock;
        const int64_t tailExtent = isTailBlock ? ubTailOfTailBlock : ubTailOfFormerBlock;
        const int64_t blockOffset = blockFormer * GetBlockIdx();

        for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoopNum; ubLoopIdx++) {
            const int64_t curLen = (ubLoopIdx == ubLoopNum - 1) ? tailExtent : ubFormer;
            const int64_t offset = blockOffset + ubLoopIdx * ubFormer;
            // batch_mean 填 0：V 填 out slot → MTE3 搬出
            FillValueAndCopyOut(batchMeanGm, offset, curLen, static_cast<T>(0));
            // batch_invstd 填 NaN
            FillValueAndCopyOut(batchInvstdGm, offset, curLen, AscendC::NumericLimits<T>::QuietNaN());
            // running 更新输出 = (1-momentum)·输入（GPU 公式）：空 batch 纯衰减
            ScaleAndCopyOut(runningMeanInGm, runningMeanOutGm, offset, curLen);
            ScaleAndCopyOut(runningVarInGm, runningVarOutGm, offset, curLen);
        }
    }

private:
    // 固化值单事务：Alloc out slot → memory base Duplicate 填值 → EnQue/DeQue（V→MTE3
    // 交接）→ DataCopyPad 搬出 → Free（MTE3→V，slot 可复用）
    __aicore__ inline void FillValueAndCopyOut(GlobalTensor<T>& dstGm, int64_t offset, int64_t curLen, T value)
    {
        auto outLocal = outQue.AllocTensor<T>();
        Duplicate(outLocal, value, static_cast<int32_t>(curLen));
        outQue.EnQue(outLocal);

        auto outDeq = outQue.DeQue<T>();
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(dstGm[offset], outDeq, copyParams);
        outQue.FreeTensor(outDeq);
    }

    // 标量乘单事务：Alloc in slot → MTE2 装载 → EnQue/DeQue（MTE2→V 交接）→ memory
    // base 接口经 V 计算落 out slot → Free in slot（V→MTE2）→ out slot EnQue/DeQue
    // （V→MTE3）→ DataCopyPad 搬出 → Free。V 中转是必要的：VECIN free 事件不追踪
    // MTE3，直存 GM 的跨迭代 slot 复用有 MTE3→MTE2 WAR 竞态
    __aicore__ inline void ScaleAndCopyOut(GlobalTensor<T>& srcGm, GlobalTensor<T>& dstGm, int64_t offset,
                                           int64_t curLen)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        auto inLocal = copyInQue.AllocTensor<T>();
        DataCopyPad(inLocal, srcGm[offset], copyParams, padParams);
        copyInQue.EnQue(inLocal);
        auto inDeq = copyInQue.DeQue<T>();

        auto outLocal = outQue.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            // fp32 单计算：memory base 直乘
            Muls(outLocal, inDeq, oneMinusMomentum, static_cast<int32_t>(curLen));
        } else {
            // fp16/bf16 多算子链：单个 VF 寄存器域完成（装载→升 fp32→乘→舍回→存储）
            __ubuf__ T* inPtr = reinterpret_cast<__ubuf__ T*>(inDeq.GetPhyAddr());
            __ubuf__ T* outPtr = reinterpret_cast<__ubuf__ T*>(outLocal.GetPhyAddr());
            const uint32_t repPerVf = VL_BYTES_EMPTY / sizeof(float);
            const uint32_t totalElems = static_cast<uint32_t>(curLen);
            const uint16_t repeatTime = static_cast<uint16_t>((totalElems + repPerVf - 1) / repPerVf);
            asc_vf_call<ScaleB16VfImpl<T>>(inPtr, outPtr, oneMinusMomentum, totalElems, repeatTime);
        }
        copyInQue.FreeTensor(inDeq); // V 已读完 in slot，V→MTE2 事件交还复用

        outQue.EnQue(outLocal);
        auto outDeq = outQue.DeQue<T>();
        DataCopyPad(dstGm[offset], outDeq, copyParams);
        outQue.FreeTensor(outDeq);
    }

    TPipe* pipe;
    GlobalTensor<T> runningMeanInGm;
    GlobalTensor<T> runningVarInGm;
    GlobalTensor<T> batchMeanGm;
    GlobalTensor<T> batchInvstdGm;
    GlobalTensor<T> runningMeanOutGm;
    GlobalTensor<T> runningVarOutGm;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> copyInQue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQue;

    float momentum = 0.0f;
    float oneMinusMomentum = 0.0f;
    int64_t blockFormer = 0;
    int64_t ubFormer = 0;
    int64_t ubLoopOfFormerBlock = 0;
    int64_t ubLoopOfTailBlock = 0;
    int64_t ubTailOfFormerBlock = 0;
    int64_t ubTailOfTailBlock = 0;
    int64_t elemNum = 0;
};
} // namespace SyncBatchNormGatherStats

#endif // SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H
