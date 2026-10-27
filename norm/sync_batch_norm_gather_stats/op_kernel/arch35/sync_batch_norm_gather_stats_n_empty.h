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
 *        分 UB 走 opbase ElewiseTiling 契约（同 sigmoid 先例：尾块固定为最后一块，
 *        GM 偏移 blockFormer*blockIdx + ubLoopIdx*ubFormer，末循环长度 ubTail 收尾）。
 *        计算用 memory base 张量接口（Duplicate/Muls/Cast，掩码/lane 语义由接口托管）。
 *
 *        免显式同步：队列事件链覆盖每个 slot 的全部访问事件——
 *          in slot:  Alloc → MTE2 写入(DataCopyPad) → EnQue/DeQue(MTE2→V) → V 读
 *                    (memory base 接口) → Free(V→MTE2)
 *          out slot: Alloc → V 写(Duplicate/Muls/Cast) → EnQue/DeQue(V→MTE3) →
 *                    MTE3 读(DataCopyPad) → Free(MTE3→V)
 *        running 标量乘经 V 中转（in slot 读入 → V 计算 → out slot 搬出）：VECIN
 *        队列 free 事件不追踪 MTE3，装载后直存 GM 存在跨迭代 slot 复用 WAR 竞态；
 *        经 V 中转后两队列事件链完备，无需 Mutex。
 *
 *        精度链路（fp16/bf16）同本算子 n_full_load 与 GPU accfloat 链路：输入升
 *        fp32（Cast CAST_NONE）→ Muls 标量乘 → 单次舍入回 T（Cast CAST_RINT，同族
 *        castTraitB32B16）；fp32 直乘无中转。
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H
#define SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "sync_batch_norm_gather_stats_struct.h"

namespace SyncBatchNormGatherStats {
using namespace AscendC;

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
        if constexpr (!IsSameType<T, float>::value) {
            // fp16/bf16 标量乘走 fp32 域，另备 1 份 fp32 中转 buffer（同 n_full_load cast buffer 惯例）
            pipe->InitBuffer(scaleFp32Buf, elemNum * sizeof(float));
        }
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
            // fp32 直乘
            Muls(outLocal, inDeq, oneMinusMomentum, static_cast<int32_t>(curLen));
        } else {
            // fp16/bf16：fp32 域计算后单次舍入回 T（同 n_full_load/GPU accfloat 链路）
            LocalTensor<float> scaleFp32 = scaleFp32Buf.Get<float>();
            Cast(scaleFp32, inDeq, RoundMode::CAST_NONE, static_cast<int32_t>(curLen));
            Muls(scaleFp32, scaleFp32, oneMinusMomentum, static_cast<int32_t>(curLen));
            Cast(outLocal, scaleFp32, RoundMode::CAST_RINT, static_cast<int32_t>(curLen));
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
    TBuf<QuePosition::VECCALC> scaleFp32Buf;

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
