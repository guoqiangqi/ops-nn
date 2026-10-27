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
 *        4 个 (C,) 输出非空，输入无有效数据。输出填值：batch_mean 填 0、
 *        batch_invstd 填 NaN、running 更新输出 = (1-momentum)·输入（空 batch 下
 *        running 统计仅做动量衰减）。空模板等价 elementwise 计算，按 elementwise
 *        通用切分契约分核/分 UB（尾块为最后一块），TQue 双队列搬运；计算按算子
 *        粒度选型：单计算用 memory base 张量接口，fp16/bf16 多算子链合并为单个
 *        VF 在寄存器域完成（fp32 中间量不占 UB）。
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

// fp16/bf16 标量乘 VF：装载→升 fp32→(1-momentum) 乘→单次舍回 T→存储多算子链
// 合并为单个 VF 在寄存器域完成（fp32 中间量不占 UB）。b32 lane 语义每 rep 处理
// VL_BYTES/4 个元素、掩码取 float lane（UpdateMask 引用消耗，末段掩码自然收住）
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
    }

    __aicore__ inline void Init(GM_ADDR running_mean, GM_ADDR running_var, GM_ADDR batch_mean, GM_ADDR batch_invstd,
                                GM_ADDR running_mean_update, GM_ADDR running_var_update)
    {
        // 标量因子：running 更新输出 = (1-momentum)·输入
        this->oneMinusMomentum = 1.0f - momentum;
        runningMeanInGm.SetGlobalBuffer((__gm__ T*)running_mean);
        runningVarInGm.SetGlobalBuffer((__gm__ T*)running_var);
        batchMeanGm.SetGlobalBuffer((__gm__ T*)batch_mean);
        batchInvstdGm.SetGlobalBuffer((__gm__ T*)batch_invstd);
        runningMeanOutGm.SetGlobalBuffer((__gm__ T*)running_mean_update);
        runningVarOutGm.SetGlobalBuffer((__gm__ T*)running_var_update);
        // 双队列各 depth 2 双缓冲：in slot 事件链 MTE2↔V、out slot 事件链 V↔MTE3；
        // slot 容量 = 每循环最大元素数 ubFormer
        pipe->InitBuffer(copyInQue, DOUBLE_BUFFER, ubFormer * sizeof(T));
        pipe->InitBuffer(outQue, DOUBLE_BUFFER, ubFormer * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        // ElewiseTiling 契约：末块为尾块，其余为 former 块
        const bool isTailBlock = (GetBlockIdx() == GetBlockNum() - 1);
        const int64_t ubLoopNum = isTailBlock ? ubLoopOfTailBlock : ubLoopOfFormerBlock;
        const int64_t tailExtent = isTailBlock ? ubTailOfTailBlock : ubTailOfFormerBlock;
        const int64_t blockOffset = blockFormer * GetBlockIdx();

        for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoopNum; ubLoopIdx++) {
            const int64_t curLen = (ubLoopIdx == ubLoopNum - 1) ? tailExtent : ubFormer;
            const int64_t offset = blockOffset + ubLoopIdx * ubFormer;
            // batch_mean 填 0
            FillValueAndCopyOut(batchMeanGm, offset, curLen, static_cast<T>(0));
            // batch_invstd 填 NaN
            FillValueAndCopyOut(batchInvstdGm, offset, curLen, AscendC::NumericLimits<T>::QuietNaN());
            // running 更新输出 = (1-momentum)·输入
            ScaleAndCopyOut(runningMeanInGm, runningMeanOutGm, offset, curLen);
            ScaleAndCopyOut(runningVarInGm, runningVarOutGm, offset, curLen);
        }
    }

private:
    // 固化值填 out slot 后搬出至 GM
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

    // 标量乘：in slot 装载 → V 计算 → out slot 搬出。经 V 中转是必要的：VECIN 的
    // free 事件不追踪 MTE3，装载后直存 GM 存在跨迭代 slot 复用竞态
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
};
} // namespace SyncBatchNormGatherStats

#endif // SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H
