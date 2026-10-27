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
 *        4 个 (C,) 输出非空时，输入无意义，按仓内正向统计族空进约定填值：batch_mean 填 0、
 *        batch_invstd 填 NaN、running_mean/running_var 更新输出透传输入原值（空 batch 不更新
 *        running 统计）。把 4 个输出当一维 C 个 T 处理，host 多核切分+定每循环元素数。
 *        实现风格对齐仓内真实算子 norm/euclidean_norm 空模板与本算子 n_full_load 模板：
 *        TQue 双队列（VECIN 装载 + VECOUT 搬出，各 depth 2 双缓冲）+ asc_vf_call，
 *        固化值经寄存器 Duplicate + UpdateMask 掩码 StoreAlign 分段落盘，指令形态同族模板。
 *        免显式同步：队列事件链覆盖每个 slot 的全部访问事件——
 *          in slot:  Alloc → MTE2 写入(DataCopyPad) → EnQue/DeQue(MTE2→V) → V 读(asc_vf_call)
 *                    → Free(V→MTE2)
 *          out slot: Alloc → V 写(asc_vf_call StoreAlign) → EnQue/DeQue(V→MTE3) → MTE3 读
 *                    (DataCopyPad) → Free(MTE3→V)
 *        running 透传必须经 V 中转（in slot 读入寄存器再落 out slot）：VECIN 队列 free 事件
 *        不追踪 MTE3，若 MTE2 装载后直存 GM，跨迭代 slot 复用存在 MTE3→MTE2 的 WAR 竞态；
 *        经 V 中转后两队列事件链对 slot 的全部访问完备，无需 Mutex。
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

// 固化值填充 VF：寄存器掩码 Duplicate 固化值 + UpdateMask 掩码 StoreAlign 按 VL 分段落盘
// out slot（指令序列同 TBuf 版板验证形态：fp32/b16 均为本征 packed lane，每 rep 落
// VL_BYTES/sizeof(T) 个元素，尾部 mask 由 UpdateMask 引用消耗自然收住）
template <typename T>
__simd_vf__ inline void FillFixedValueVfImpl(__ubuf__ T* outPtr, T value, uint32_t totalElems, uint16_t repeatTime)
{
    constexpr uint32_t repPerVf = VL_BYTES_EMPTY / sizeof(T);
    RegTensor<T> vReg;
    MaskReg mask;
    uint32_t remaining = totalElems;

    for (uint16_t i = 0; i < repeatTime; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(repPerVf);
        mask = UpdateMask<T>(remaining);
        Duplicate(vReg, value, mask);
        StoreAlign<T, StoreDist::DIST_NORM>(outPtr + off, vReg, mask);
    }
}

// 透传 VF：in slot 全量 LoadAlign → 掩码 StoreAlign 落 out slot，纯数据搬运不做数值
// 转换，位模式（含 NaN 载荷）原样保留。lane 纪律同本算子 n_full_load 模板：fp32 走
// 本征 lane（DIST_NORM，每 rep VL_BYTES/4 个元素）；fp16/bf16 走 b32 lane 语义
// （DIST_UNPACK_B16 装载 / DIST_PACK_B32 存储，每 rep 同为 VL_BYTES/4 个元素、
// 掩码按 float lane 计数）——两类 dtype 每 rep 元素数统一为 VL_BYTES/4
template <typename T>
__simd_vf__ inline void CopyPassThroughVfImpl(__ubuf__ T* inPtr, __ubuf__ T* outPtr, uint32_t totalElems,
                                              uint16_t repeatTime)
{
    constexpr uint32_t repPerVf = VL_BYTES_EMPTY / sizeof(float);
    RegTensor<T> vReg;
    MaskReg mask;
    uint32_t remaining = totalElems;

    for (uint16_t i = 0; i < repeatTime; ++i) {
        const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(repPerVf);
        mask = UpdateMask<float>(remaining);
        if constexpr (IsSameType<T, float>::value) {
            LoadAlign<T, LoadDist::DIST_NORM>(vReg, inPtr + off);
            StoreAlign<T, StoreDist::DIST_NORM>(outPtr + off, vReg, mask);
        } else { // fp16、bf16
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(vReg, inPtr + off);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(outPtr + off, vReg, mask);
        }
    }
}

template <typename T>
class SyncBatchNormGatherStatsNEmpty {
public:
    __aicore__ inline SyncBatchNormGatherStatsNEmpty(const SyncBatchNormGatherStatsNEmptyTilingData* tilingData,
                                                     TPipe* pipeIn)
    {
        this->pipe = pipeIn;
        this->usedCoreNum = tilingData->usedCoreNum;
        this->cPerCore = tilingData->cPerCore;
        this->cPerTailCore = tilingData->cPerTailCore;
        this->tailCoreStartIndex = tilingData->tailCoreStartIndex;
        this->cPerLoop = tilingData->cPerLoop;
    }

    __aicore__ inline void Init(GM_ADDR running_mean, GM_ADDR running_var, GM_ADDR batch_mean, GM_ADDR batch_invstd,
                                GM_ADDR running_mean_update, GM_ADDR running_var_update)
    {
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum) {
            return;
        }
        this->cThisCore = (coreIdx < tailCoreStartIndex) ? cPerCore : cPerTailCore;
        this->cOffset = coreIdx * cPerCore;
        this->loopCount = (cThisCore + cPerLoop - 1) / cPerLoop;
        this->tailLen = cThisCore - (loopCount - 1) * cPerLoop;
        runningMeanInGm.SetGlobalBuffer((__gm__ T*)running_mean + cOffset, cThisCore);
        runningVarInGm.SetGlobalBuffer((__gm__ T*)running_var + cOffset, cThisCore);
        batchMeanGm.SetGlobalBuffer((__gm__ T*)batch_mean + cOffset, cThisCore);
        batchInvstdGm.SetGlobalBuffer((__gm__ T*)batch_invstd + cOffset, cThisCore);
        runningMeanOutGm.SetGlobalBuffer((__gm__ T*)running_mean_update + cOffset, cThisCore);
        runningVarOutGm.SetGlobalBuffer((__gm__ T*)running_var_update + cOffset, cThisCore);
        // 双队列各 depth 2（同 euclidean_norm 空模板/本算子族模板双缓冲惯例）：
        // in slot 事件链 MTE2↔V、out slot 事件链 V↔MTE3，slot 全部访问事件被覆盖
        pipe->InitBuffer(copyInQue, DOUBLE_BUFFER, cPerLoop * sizeof(T));
        pipe->InitBuffer(outQue, DOUBLE_BUFFER, cPerLoop * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum || cThisCore <= 0) {
            return;
        }

        for (int64_t i = 0; i < loopCount; i++) {
            const int64_t curLen = (i == loopCount - 1) ? tailLen : cPerLoop;
            // batch_mean 填 0：V 填 out slot → MTE3 搬出
            FillValueAndCopyOut(batchMeanGm, i * cPerLoop, curLen, static_cast<T>(0));
            // batch_invstd 填 NaN
            FillValueAndCopyOut(batchInvstdGm, i * cPerLoop, curLen, AscendC::NumericLimits<T>::QuietNaN());
            // running 更新输出透传输入原值：空 batch 不更新 running 统计
            PassThroughAndCopyOut(runningMeanInGm, runningMeanOutGm, i * cPerLoop, curLen);
            PassThroughAndCopyOut(runningVarInGm, runningVarOutGm, i * cPerLoop, curLen);
        }
    }

private:
    // 固化值单事务：Alloc out slot → asc_vf_call 填值 → EnQue/DeQue（V→MTE3 交接）→
    // DataCopyPad 搬出 → Free（MTE3→V，slot 可复用）
    __aicore__ inline void FillValueAndCopyOut(GlobalTensor<T>& dstGm, int64_t offset, int64_t curLen, T value)
    {
        auto outLocal = outQue.AllocTensor<T>();
        __ubuf__ T* outPtr = reinterpret_cast<__ubuf__ T*>(outLocal.GetPhyAddr());
        const uint32_t repPerVf = VL_BYTES_EMPTY / sizeof(T);
        const uint32_t totalElems = static_cast<uint32_t>(curLen);
        const uint16_t repeatTime = static_cast<uint16_t>((totalElems + repPerVf - 1) / repPerVf);

        asc_vf_call<FillFixedValueVfImpl<T>>(outPtr, value, totalElems, repeatTime);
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

    // 透传单事务：Alloc in slot → MTE2 装载 → EnQue/DeQue（MTE2→V 交接）→ asc_vf_call 经
    // V 中转落 out slot → Free in slot（V→MTE2）→ out slot EnQue/DeQue（V→MTE3）→
    // DataCopyPad 搬出 → Free。V 中转是必要的：VECIN free 事件不追踪 MTE3，直存 GM 的
    // 跨迭代 slot 复用有 MTE3→MTE2 WAR 竞态
    __aicore__ inline void PassThroughAndCopyOut(GlobalTensor<T>& srcGm, GlobalTensor<T>& dstGm, int64_t offset,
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
        __ubuf__ T* inPtr = reinterpret_cast<__ubuf__ T*>(inDeq.GetPhyAddr());

        auto outLocal = outQue.AllocTensor<T>();
        __ubuf__ T* outPtr = reinterpret_cast<__ubuf__ T*>(outLocal.GetPhyAddr());
        // b16 走 b32 lane 语义：每 rep 元素数统一为 VL_BYTES/4（同 CopyPassThroughVfImpl）
        const uint32_t repPerVf = VL_BYTES_EMPTY / sizeof(float);
        const uint32_t totalElems = static_cast<uint32_t>(curLen);
        const uint16_t repeatTime = static_cast<uint16_t>((totalElems + repPerVf - 1) / repPerVf);

        asc_vf_call<CopyPassThroughVfImpl<T>>(inPtr, outPtr, totalElems, repeatTime);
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

    int64_t usedCoreNum = 0;
    int64_t cPerCore = 0;
    int64_t cPerTailCore = 0;
    int64_t tailCoreStartIndex = 0;
    int64_t cPerLoop = 0;
    int64_t cThisCore = 0;
    int64_t cOffset = 0;
    int64_t loopCount = 0;
    int64_t tailLen = 0;
};
} // namespace SyncBatchNormGatherStats

#endif // SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H
