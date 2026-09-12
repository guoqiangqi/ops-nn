/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cla_gate_backward.h
 * \brief ClaGateBackward RegBase kernel for Ascend 950 (DAV3510 / arch35).
 *
 * 完全对齐《详设》第一节（核内切分：搬运算 xTND、计算算 TND）与第二节（buffer 设计）：
 *
 *   buffer 清单（TN 为核间切分后单核处理的 TN，tile 为一次计算 TN，batch = x*tile）：
 *     inQueZ（上 Zg / 下 Zl，不开 db）：        xTN * 2 * 2B
 *     inQueGradMerge（开 db）：                 xTND * 2db * 2B
 *     inQueO（上 Og / 下 Ol，开 db）：           xTND * 2 * 2db * 2B
 *     outQueGradO（上 dOg / 下 dOl，开 db）：    xTND * 2 * 2db * 2B
 *     outQueGradZ（上 dZg / 下 dZl，不开 db）：  xTN * 2 * 2B
 *     sigmoidBuf0 / sigmoidBuf1：               xTN * 4B
 *     gradMergeFp32：                           xTND * 4B
 *     globalAttnFp32 / localAttnFp32（G*O 复用）： TND * 4B
 *     globalReduceResBuf / localReduceResBuf：  xTN * 4B
 *     reduceTmpBuf：                            GetReduceSumMaxMinTmpSize(tile)
 *
 *   执行逻辑（详设第二节）：
 *     for 核内循环次数:
 *       搬入 G[xTND]、zg[xTN]、zl[xTN]、Og[xTND]、Ol[xTND]
 *       gradMergeFp32 = cast(inQueGradMerge)              # 整 batch
 *       sigmoidBuf0/1 = sigmoid(zg/zl)                    # 整 batch，算子内重算
 *       outQueGradO[0:s/2] = cast(gradMergeFp32 * brc(sigmoidBuf0))   # g 路
 *       outQueGradO[s/2:]  = cast(gradMergeFp32 * brc(sigmoidBuf1))   # l 路
 *       搬出 outQueGradO                                  # 提前搬出，与后续 reduce 计算重叠
 *       for i in x:
 *         globalAttnFp32 = cast(Og[i]); globalAttnFp32 *= gradMergeFp32[i]
 *         globalReduceResBuf[i] = ReduceSum(globalAttnFp32)            # 注意偏移
 *         localAttnFp32  = cast(Ol[i]); localAttnFp32  *= gradMergeFp32[i]
 *         localReduceResBuf[i]  = ReduceSum(localAttnFp32)
 *       outQueGradZ[0:s/2] = cast((1-sigmoidBuf0) * sigmoidBuf0 * globalReduceResBuf)
 *       outQueGradZ[s/2:]  = cast((1-sigmoidBuf1) * sigmoidBuf1 * localReduceResBuf)
 *       搬出 outQueGradZ（两个）
 *
 * 全程 FP32 域计算；D 维归约固定顺序（ReduceSum AR），保证确定性。
 */

#ifndef CLA_GATE_BACKWARD_ARCH35_H_
#define CLA_GATE_BACKWARD_ARCH35_H_

#include "kernel_operator.h"
#include "cla_gate_backward_tiling_data.h"

namespace ClaGateBackwardOps {
using namespace AscendC;

// double buffer 的开与不开由 pipe->InitBuffer 的 buffer 数决定（2=双缓冲，1=单缓冲）；
// TQue 模板的第二个参数是队列深度（可同时 EnQue 的元素个数），与 db 无关，这里统一取 1。
constexpr int64_t DB_BUFFER = 2;
constexpr int64_t SINGLE_BUFFER = 1;
// 一个向量寄存器宽度（arch35: 256B）。小 buffer（logits / sigmoid / reduce）必须放大到
// 至少一个 VL，否则底层整向量访问会越界 UB。
constexpr int64_t MIN_VEC_BYTES = 256;
// FP32 lane 数 = 256B / 4B。
constexpr int64_t VEC_LANES_FP32 = 64;

#ifdef __CCE_AICORE__
constexpr static Reg::CastTrait castTraitIn = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr static Reg::CastTrait castTraitOut = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
#endif

__aicore__ inline int64_t MaxI(int64_t a, int64_t b)
{
    return a > b ? a : b;
}
__aicore__ inline int64_t MinI(int64_t a, int64_t b)
{
    return a < b ? a : b;
}
__aicore__ inline int64_t AlignUpI(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

template <typename T>
class ClaGateBackwardKernel {
public:
    __aicore__ inline ClaGateBackwardKernel() = default;

    __aicore__ inline void Init(GM_ADDR gradMerged, GM_ADDR globalAttn, GM_ADDR localAttn, GM_ADDR globalGateLogits,
                                GM_ADDR localGateLogits, GM_ADDR gradGlobalAttnOut, GM_ADDR gradLocalAttnOut,
                                GM_ADDR gradGlobalGateLogitsOut, GM_ADDR gradLocalGateLogitsOut,
                                const ClaGateBackwardTilingData* tilingData, TPipe* pipe)
    {
        tilingData_ = tilingData;
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());
        headDim_ = tilingData_->headDim;
        tile_ = tilingData_->tile;
        batch_ = tilingData_->batch;

        const int64_t tndTotal = tilingData_->totalHeads * headDim_;
        const int64_t gateTotal = tilingData_->totalHeads;

        gradGm_.SetGlobalBuffer((__gm__ T*)gradMerged, tndTotal);
        globalAttnGm_.SetGlobalBuffer((__gm__ T*)globalAttn, tndTotal);
        localAttnGm_.SetGlobalBuffer((__gm__ T*)localAttn, tndTotal);
        globalLogitsGm_.SetGlobalBuffer((__gm__ T*)globalGateLogits, gateTotal);
        localLogitsGm_.SetGlobalBuffer((__gm__ T*)localGateLogits, gateTotal);
        gradGlobalAttnOutGm_.SetGlobalBuffer((__gm__ T*)gradGlobalAttnOut, tndTotal);
        gradLocalAttnOutGm_.SetGlobalBuffer((__gm__ T*)gradLocalAttnOut, tndTotal);
        gradGlobalGateLogitsOutGm_.SetGlobalBuffer((__gm__ T*)gradGlobalGateLogitsOut, gateTotal);
        gradLocalGateLogitsOutGm_.SetGlobalBuffer((__gm__ T*)gradLocalGateLogitsOut, gateTotal);

        // 队列每半段（上/下）元素数与字节数。
        tndHalfElems_ = batch_ * headDim_;                                          // xTND 半段元素
        const int64_t tndHalfBytes = AlignUpI(tndHalfElems_ * (int64_t)sizeof(T), 32);
        // RegBase 整向量访问：FP32 lane 数按 VL(=64) 上取整，buffer 至少一个向量寄存器宽度。
        const int64_t batchVecElems = AlignUpI(batch_, VEC_LANES_FP32);
        // logits 每半段：VL 对齐 + 尾部预留一个 VL（DIST_UNPACK_B16 整向量访问），
        // 保证第二路起点 32B 对齐且最后一次整向量读不越界。
        const int64_t zHalfBytes = AlignUpI(batchVecElems * (int64_t)sizeof(T), 32) + MIN_VEC_BYTES;
        zHalfElems_ = zHalfBytes / (int64_t)sizeof(T);
        // FP32 细算区 / 结果区：VL 对齐且至少一个 VL。
        const int64_t fp32BatchBytes = MaxI(batchVecElems * (int64_t)sizeof(float), MIN_VEC_BYTES);
        const int64_t tndFp32BatchBytes = AlignUpI(batch_ * headDim_ * (int64_t)sizeof(float), 32);
        const int64_t tndFp32TileBytes = AlignUpI(tile_ * headDim_ * (int64_t)sizeof(float), 32);

        // 搬入 / 搬出队列。db 开关由 InitBuffer 的 buffer 数控制，按详设：
        //   开 db：inQueGradMerge / inQueO / outQueGradO（DB_BUFFER=2）
        //   不开 db：inQueZ / outQueGradZ（SINGLE_BUFFER=1）
        pipe->InitBuffer(inQueGradMerge_, DB_BUFFER, tndHalfBytes);
        pipe->InitBuffer(inQueO_, DB_BUFFER, tndHalfBytes * 2);
        pipe->InitBuffer(inQueZ_, SINGLE_BUFFER, zHalfBytes * 2);
        pipe->InitBuffer(outQueGradO_, DB_BUFFER, tndHalfBytes * 2);
        pipe->InitBuffer(outQueGradZ_, SINGLE_BUFFER, zHalfBytes * 2);

        // 计算用 buffer。
        pipe->InitBuffer(gradMergeFp32_, tndFp32BatchBytes); // 整 batch cast 结果
        pipe->InitBuffer(globalAttnFp32_, tndFp32TileBytes);  // Og cast + G*Og
        pipe->InitBuffer(localAttnFp32_, tndFp32TileBytes);   // Ol cast + G*Ol
        pipe->InitBuffer(sigmoidGBuf_, fp32BatchBytes);      // s_g
        pipe->InitBuffer(sigmoidLBuf_, fp32BatchBytes);      // s_l
        pipe->InitBuffer(reduceGBuf_, fp32BatchBytes);       // Σ_d G*Og
        pipe->InitBuffer(reduceLBuf_, fp32BatchBytes);       // Σ_d G*Ol
        // ReduceSum(AR) 的 tmp 空间：global / local 两路归约各用独立一段，避免同时归约
        // 共用同一 tmp 踩踏。每半段至少 32B 且按 32B 对齐，保证第二半段起点对齐。
        reduceTmpHalfBytes_ = AlignUpI(MaxI(tilingData_->reduceTmpSize, 32), 32);
        pipe->InitBuffer(reduceTmpBuf_, reduceTmpHalfBytes_ * 2);
    }

    __aicore__ inline void Process()
    {
        const int64_t usedCoreNum = tilingData_->usedCoreNum;
        const int64_t baseCoreHeads = tilingData_->baseCoreHeads;
        const int64_t extraCoreCount = tilingData_->extraCoreCount;
        if (blockIdx_ >= usedCoreNum) {
            return;
        }
        const int64_t prefixExtra = MinI(blockIdx_, extraCoreCount);
        const int64_t coreStart = blockIdx_ * baseCoreHeads + prefixExtra;
        const int64_t coreHeads = baseCoreHeads + (blockIdx_ < extraCoreCount ? 1 : 0);
        if (coreHeads <= 0 || batch_ <= 0) {
            return;
        }
        const int64_t loopCount = (coreHeads + batch_ - 1) / batch_;

        // 详设第二节执行逻辑：核内循环，每轮 搬入 → 算 dO → 搬出 dO → reduce/算 dZ → 搬出 dZ。
        // double buffer 由 InitBuffer 的 buffer 数自动开启（TND 队列 2、logits 队列 1），
        // 不需要显式 preload；框架在相邻阶段/轮次之间自动重叠 MTE2/V/MTE3。
        // 按详设把 outQueGradO 的搬出提前到 reduce 循环之前，使 MTE3(dO) 与 V(reduce+dZ) 重叠。
        for (int64_t i = 0; i < loopCount; ++i) {
            const int64_t cur = MinI(batch_, coreHeads - i * batch_);
            const int64_t off = coreStart + i * batch_;
            CopyIn(off, cur);
            ComputeGradO(cur);
            CopyOutGradO(off, cur);
            ComputeGradZ(cur);
            CopyOutGradZ(off, cur);
        }
    }

private:
    // 详设第二节：一轮搬入 G[xTND]、zg[xTN]、zl[xTN]、Og[xTND]、Ol[xTND]。
    __aicore__ inline void CopyIn(int64_t headOffset, int64_t curHeads)
    {
        CopyInTnd(headOffset, curHeads);
        CopyInZ(headOffset, curHeads);
    }

    __aicore__ inline void CopyInTnd(int64_t headOffset, int64_t curHeads)
    {
        const int64_t tndOffset = headOffset * headDim_;
        const uint32_t tndBytes = static_cast<uint32_t>(curHeads * headDim_ * (int64_t)sizeof(T));
        DataCopyExtParams tndParams{1, tndBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        LocalTensor<T> gradLocal = inQueGradMerge_.AllocTensor<T>();
        LocalTensor<T> outInput = inQueO_.AllocTensor<T>();
        LocalTensor<T> globalAttnLocal = outInput;
        LocalTensor<T> localAttnLocal = outInput[tndHalfElems_];
        DataCopyPad(gradLocal, gradGm_[tndOffset], tndParams, padParams);
        DataCopyPad(globalAttnLocal, globalAttnGm_[tndOffset], tndParams, padParams);
        DataCopyPad(localAttnLocal, localAttnGm_[tndOffset], tndParams, padParams);
        inQueGradMerge_.EnQue(gradLocal);
        inQueO_.EnQue(outInput);
    }

    __aicore__ inline void CopyInZ(int64_t headOffset, int64_t curHeads)
    {
        const uint32_t zBytes = static_cast<uint32_t>(curHeads * (int64_t)sizeof(T));
        DataCopyExtParams zParams{1, zBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        LocalTensor<T> zInput = inQueZ_.AllocTensor<T>();
        LocalTensor<T> globalLogitsLocal = zInput;
        LocalTensor<T> localLogitsLocal = zInput[zHalfElems_];
        DataCopyPad(globalLogitsLocal, globalLogitsGm_[headOffset], zParams, padParams);
        DataCopyPad(localLogitsLocal, localLogitsGm_[headOffset], zParams, padParams);
        inQueZ_.EnQue(zInput);
    }

    // 详设第二节：算 dO 并【提前搬出】outQueGradO（在 reduce 循环之前）。
    // ① gradMergeFp32 = cast(G)；② 算子内重算 sigmoid；③ 广播乘得两路 dO 并 EnQue 供 MTE3 搬出。
    __aicore__ inline void ComputeGradO(int64_t curBatch)
    {
        LocalTensor<T> gradLocal = inQueGradMerge_.DeQue<T>();
        LocalTensor<T> zInput = inQueZ_.DeQue<T>();
        LocalTensor<T> globalLogitsLocal = zInput;
        LocalTensor<T> localLogitsLocal = zInput[zHalfElems_];

        LocalTensor<T> dOut = outQueGradO_.AllocTensor<T>();
        LocalTensor<T> gradGlobalAttnOutLocal = dOut;
        LocalTensor<T> gradLocalAttnOutLocal = dOut[tndHalfElems_];

        LocalTensor<float> gradFp32 = gradMergeFp32_.Get<float>();
        LocalTensor<float> sigmoidG = sigmoidGBuf_.Get<float>();
        LocalTensor<float> sigmoidL = sigmoidLBuf_.Get<float>();

        // ① gradMergeFp32 = cast(G)，整 batch 一次。
        Cast(gradFp32, gradLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(curBatch * headDim_));
        PipeBarrier<PIPE_V>();

        // ② 算子内重算 sigmoid：s_g / s_l，整 batch 一次。
        SigmoidImpl(sigmoidG, sigmoidL, globalLogitsLocal, localLogitsLocal, static_cast<uint32_t>(curBatch));
        PipeBarrier<PIPE_V>();

        // ③ d_O 支路：整 batch 广播乘并 cast 回输入 dtype。
        BroadcastMulCast(gradGlobalAttnOutLocal, gradFp32, sigmoidG, curBatch);
        BroadcastMulCast(gradLocalAttnOutLocal, gradFp32, sigmoidL, curBatch);
        PipeBarrier<PIPE_V>();

        // 搬出 outQueGradO：提前 EnQue，使 MTE3(dO) 与后续 reduce 的向量计算重叠。
        outQueGradO_.EnQue(dOut);

        inQueGradMerge_.FreeTensor(gradLocal);
        inQueZ_.FreeTensor(zInput);
    }

    // 详设第二节：④ for i in x 逐 tile cast O → 乘 G → 沿 D 归约；⑤ 组合 dZ 并 EnQue。
    __aicore__ inline void ComputeGradZ(int64_t curBatch)
    {
        LocalTensor<T> outInput = inQueO_.DeQue<T>();
        LocalTensor<T> globalAttnLocal = outInput;
        LocalTensor<T> localAttnLocal = outInput[tndHalfElems_];

        LocalTensor<T> dZOut = outQueGradZ_.AllocTensor<T>();
        LocalTensor<T> gradGlobalGateLogitsOutLocal = dZOut;
        LocalTensor<T> gradLocalGateLogitsOutLocal = dZOut[zHalfElems_];

        LocalTensor<float> gradFp32 = gradMergeFp32_.Get<float>();
        LocalTensor<float> globalAttnFp32 = globalAttnFp32_.Get<float>();
        LocalTensor<float> localAttnFp32 = localAttnFp32_.Get<float>();
        LocalTensor<float> sigmoidG = sigmoidGBuf_.Get<float>();
        LocalTensor<float> sigmoidL = sigmoidLBuf_.Get<float>();
        LocalTensor<float> reduceG = reduceGBuf_.Get<float>();
        LocalTensor<float> reduceL = reduceLBuf_.Get<float>();

        // ④ gate 支路：for i in x，逐 tile cast O → 乘 G → 沿 D 归约，结果写 reduceRes[i*tile]。
        // global / local 两路 ReduceSum 取 reduceTmpBuf_ 的上下两半，各自的 tmp 互不重叠。
        LocalTensor<uint8_t> workBufAll = reduceTmpBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> workBufG = workBufAll;
        LocalTensor<uint8_t> workBufL = workBufAll[reduceTmpHalfBytes_];
        const int64_t tileLoop = (curBatch + tile_ - 1) / tile_;
        for (int64_t i = 0; i < tileLoop; ++i) {
            const int64_t cnt = MinI(tile_, curBatch - i * tile_);
            const uint32_t cntElems = static_cast<uint32_t>(cnt * headDim_);
            const int64_t eOff = i * tile_ * headDim_;
            const int64_t rOff = i * tile_;
            uint32_t srcShape[2] = {static_cast<uint32_t>(cnt), static_cast<uint32_t>(headDim_)};

            Cast(globalAttnFp32, globalAttnLocal[eOff], RoundMode::CAST_NONE, cntElems);
            Cast(localAttnFp32, localAttnLocal[eOff], RoundMode::CAST_NONE, cntElems);
            PipeBarrier<PIPE_V>();

            Mul(globalAttnFp32, globalAttnFp32, gradFp32[eOff], cntElems);
            Mul(localAttnFp32, localAttnFp32, gradFp32[eOff], cntElems);
            PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(reduceG[rOff], globalAttnFp32, workBufG,
                                                                           srcShape, false);
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(reduceL[rOff], localAttnFp32, workBufL,
                                                                           srcShape, false);
            PipeBarrier<PIPE_V>();
        }

        // ⑤ d_z 支路：整 batch 组合 (1-s)*s*r 并 cast 回输入 dtype。
        WriteGateGrad(gradGlobalGateLogitsOutLocal, gradLocalGateLogitsOutLocal, sigmoidG, sigmoidL, reduceG, reduceL,
                      static_cast<uint32_t>(curBatch));
        PipeBarrier<PIPE_V>();
        outQueGradZ_.EnQue(dZOut);

        inQueO_.FreeTensor(outInput);
    }

    // 搬出 dO（由 Process 在 reduce 之前调用，与 reduce 重叠）。
    __aicore__ inline void CopyOutGradO(int64_t headOffset, int64_t curHeads)
    {
        LocalTensor<T> dOut = outQueGradO_.DeQue<T>();
        const int64_t tndOffset = headOffset * headDim_;
        const uint32_t tndBytes = static_cast<uint32_t>(curHeads * headDim_ * (int64_t)sizeof(T));
        DataCopyExtParams tndParams{1, tndBytes, 0, 0, 0};
        DataCopyPad(gradGlobalAttnOutGm_[tndOffset], dOut, tndParams);
        DataCopyPad(gradLocalAttnOutGm_[tndOffset], dOut[tndHalfElems_], tndParams);
        outQueGradO_.FreeTensor(dOut);
    }

    // 搬出 dZ。
    __aicore__ inline void CopyOutGradZ(int64_t headOffset, int64_t curHeads)
    {
        LocalTensor<T> dZOut = outQueGradZ_.DeQue<T>();
        const uint32_t zBytes = static_cast<uint32_t>(curHeads * (int64_t)sizeof(T));
        DataCopyExtParams zParams{1, zBytes, 0, 0, 0};
        DataCopyPad(gradGlobalGateLogitsOutGm_[headOffset], dZOut, zParams);
        DataCopyPad(gradLocalGateLogitsOutGm_[headOffset], dZOut[zHalfElems_], zParams);
        outQueGradZ_.FreeTensor(dZOut);
    }

    // SigmoidImpl：RegBase 实现 s = 1 / (1 + exp(-z))，FP32 域。z 为 T，解包为 FP32 lane。
    // s_g / s_l 分别写 sigmoidG / sigmoidL（各自 32B 对齐 base，避免非对齐第二路越界）。
    __aicore__ inline void SigmoidImpl(LocalTensor<float>& sigmoidG, LocalTensor<float>& sigmoidL,
                                       LocalTensor<T>& globalLogitsLocal, LocalTensor<T>& localLogitsLocal,
                                       uint32_t logitsCount)
    {
#ifdef __CCE_AICORE__
        constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
        const uint16_t vfLoopNum = CeilDivision(logitsCount, VL);
        __ubuf__ T* gAddr = (__ubuf__ T*)globalLogitsLocal.GetPhyAddr();
        __ubuf__ T* lAddr = (__ubuf__ T*)localLogitsLocal.GetPhyAddr();
        __ubuf__ float* sgAddr = (__ubuf__ float*)sigmoidG.GetPhyAddr();
        __ubuf__ float* slAddr = (__ubuf__ float*)sigmoidL.GetPhyAddr();

        __VEC_SCOPE__
        {
            Reg::RegTensor<T> vregIn;
            Reg::RegTensor<float> vregCast;
            Reg::RegTensor<float> vregNeg;
            Reg::RegTensor<float> vregExp;
            Reg::RegTensor<float> vregDenom;
            Reg::RegTensor<float> vregOne;
            Reg::RegTensor<float> vregOut;
            Reg::MaskReg preg;

            uint32_t remain = logitsCount;
            for (uint16_t i = 0; i < vfLoopNum; i++) {
                preg = Reg::UpdateMask<float>(remain);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(vregIn, gAddr + i * VL);
                Reg::Cast<float, T, castTraitIn>(vregCast, vregIn, preg);
                Reg::Muls(vregNeg, vregCast, static_cast<float>(-1), preg);
                Reg::Exp(vregExp, vregNeg, preg);
                Reg::Adds(vregDenom, vregExp, static_cast<float>(1), preg);
                Reg::Duplicate(vregOne, static_cast<float>(1), preg);
                Reg::Div(vregOut, vregOne, vregDenom, preg);
                Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM_B32>(sgAddr + i * VL, vregOut, preg);
            }

            remain = logitsCount;
            for (uint16_t i = 0; i < vfLoopNum; i++) {
                preg = Reg::UpdateMask<float>(remain);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(vregIn, lAddr + i * VL);
                Reg::Cast<float, T, castTraitIn>(vregCast, vregIn, preg);
                Reg::Muls(vregNeg, vregCast, static_cast<float>(-1), preg);
                Reg::Exp(vregExp, vregNeg, preg);
                Reg::Adds(vregDenom, vregExp, static_cast<float>(1), preg);
                Reg::Duplicate(vregOne, static_cast<float>(1), preg);
                Reg::Div(vregOut, vregOne, vregDenom, preg);
                Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM_B32>(slAddr + i * VL, vregOut, preg);
            }
        }
#endif
    }

    // BroadcastMulCast：dst[h, :] = cast(grad[h, :] * s[h])，s[h] 沿 D 广播。
    __aicore__ inline void BroadcastMulCast(LocalTensor<T>& dst, LocalTensor<float>& grad, LocalTensor<float>& sig,
                                            int64_t headCount)
    {
#ifdef __CCE_AICORE__
        constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
        const uint16_t H = static_cast<uint16_t>(headCount);
        const uint32_t D = static_cast<uint32_t>(headDim_);
        const uint16_t dLoop = CeilDivision(D, VL);

        __ubuf__ float* sAddr = (__ubuf__ float*)sig.GetPhyAddr();
        __ubuf__ float* gradAddr = (__ubuf__ float*)grad.GetPhyAddr();
        __ubuf__ T* dstAddr = (__ubuf__ T*)dst.GetPhyAddr();

        __VEC_SCOPE__
        {
            Reg::RegTensor<float> sReg;
            Reg::RegTensor<float> gReg;
            Reg::RegTensor<float> oReg;
            Reg::RegTensor<T> tReg;
            Reg::MaskReg preg;
            for (uint16_t h = 0; h < H; ++h) {
                const uint32_t rowBase = static_cast<uint32_t>(h) * D;
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sReg, sAddr + h);
                uint32_t rem = D;
                for (uint16_t vf = 0; vf < dLoop; ++vf) {
                    preg = Reg::UpdateMask<float>(rem);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(gReg, gradAddr + rowBase + vf * VL);
                    Reg::Mul(oReg, gReg, sReg, preg);
                    Reg::Cast<T, float, castTraitOut>(tReg, oReg, preg);
                    Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dstAddr + rowBase + vf * VL, tReg, preg);
                }
            }
        }
#endif
    }

    // WriteGateGrad：d_z = r ⊙ s ⊙ (1 - s)，寄存器内 FP32 算完直接 cast 回 T。
    __aicore__ inline void WriteGateGrad(LocalTensor<T>& gradGlobalGateLogitsOut, LocalTensor<T>& gradLocalGateLogitsOut,
                                         LocalTensor<float>& sigmoidG, LocalTensor<float>& sigmoidL,
                                         LocalTensor<float>& reduceG, LocalTensor<float>& reduceL,
                                         uint32_t logitsCount)
    {
#ifdef __CCE_AICORE__
        constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
        const uint16_t loopNum = CeilDivision(logitsCount, VL);
        __ubuf__ float* sgAddr = (__ubuf__ float*)sigmoidG.GetPhyAddr();
        __ubuf__ float* slAddr = (__ubuf__ float*)sigmoidL.GetPhyAddr();
        __ubuf__ float* rgAddr = (__ubuf__ float*)reduceG.GetPhyAddr();
        __ubuf__ float* rlAddr = (__ubuf__ float*)reduceL.GetPhyAddr();
        __ubuf__ T* dgAddr = (__ubuf__ T*)gradGlobalGateLogitsOut.GetPhyAddr();
        __ubuf__ T* dlAddr = (__ubuf__ T*)gradLocalGateLogitsOut.GetPhyAddr();

        __VEC_SCOPE__
        {
            Reg::RegTensor<float> sReg;
            Reg::RegTensor<float> rReg;
            Reg::RegTensor<float> tReg;
            Reg::RegTensor<T> outReg;
            Reg::MaskReg preg;

            // g 路：d_z_g = r_g ⊙ s_g ⊙ (1 - s_g)
            uint32_t rem = logitsCount;
            for (uint16_t i = 0; i < loopNum; ++i) {
                preg = Reg::UpdateMask<float>(rem);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(sReg, sgAddr + i * VL);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(rReg, rgAddr + i * VL);
                Reg::Adds(tReg, sReg, static_cast<float>(-1), preg); // s - 1
                Reg::Muls(tReg, tReg, static_cast<float>(-1), preg); // 1 - s
                Reg::Mul(tReg, tReg, sReg, preg);                    // (1 - s) * s
                Reg::Mul(tReg, tReg, rReg, preg);                    // d_z_g (FP32)
                Reg::Cast<T, float, castTraitOut>(outReg, tReg, preg);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dgAddr + i * VL, outReg, preg);
            }

            // l 路：d_z_l = r_l ⊙ s_l ⊙ (1 - s_l)
            rem = logitsCount;
            for (uint16_t i = 0; i < loopNum; ++i) {
                preg = Reg::UpdateMask<float>(rem);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(sReg, slAddr + i * VL);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(rReg, rlAddr + i * VL);
                Reg::Adds(tReg, sReg, static_cast<float>(-1), preg);
                Reg::Muls(tReg, tReg, static_cast<float>(-1), preg);
                Reg::Mul(tReg, tReg, sReg, preg);
                Reg::Mul(tReg, tReg, rReg, preg);
                Reg::Cast<T, float, castTraitOut>(outReg, tReg, preg);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dlAddr + i * VL, outReg, preg);
            }
        }
#endif
    }

private:
    const ClaGateBackwardTilingData* tilingData_ = nullptr;
    int64_t blockIdx_ = 0;
    int64_t headDim_ = 0;
    int64_t tile_ = 0;       // 一次计算的 TN 数
    int64_t batch_ = 0;      // 一次搬运的 TN 数 = x * tile
    int64_t tndHalfElems_ = 0; // TND 队列每半段元素数（上/下）
    int64_t zHalfElems_ = 0;   // logits 队列每半段元素数（上/下）
    int64_t reduceTmpHalfBytes_ = 0; // reduceTmpBuf_ 每半段字节数（global / local 各一段）

    GlobalTensor<T> gradGm_;
    GlobalTensor<T> globalAttnGm_;
    GlobalTensor<T> localAttnGm_;
    GlobalTensor<T> globalLogitsGm_;
    GlobalTensor<T> localLogitsGm_;
    GlobalTensor<T> gradGlobalAttnOutGm_;
    GlobalTensor<T> gradLocalAttnOutGm_;
    GlobalTensor<T> gradGlobalGateLogitsOutGm_;
    GlobalTensor<T> gradLocalGateLogitsOutGm_;

    // 搬入队列（TQue 深度统一为 1；db 由 InitBuffer 的 buffer 数控制）：
    //   G(上/下未用, db) / O(上 Og 下 Ol, db) / Z(上 Zg 下 Zl, no db)
    TQue<QuePosition::VECIN, 1> inQueGradMerge_;
    TQue<QuePosition::VECIN, 1> inQueO_;
    TQue<QuePosition::VECIN, 1> inQueZ_;
    // 搬出队列：dO(上 dOg 下 dOl, db) / dZ(上 dZg 下 dZl, no db)
    TQue<QuePosition::VECOUT, 1> outQueGradO_;
    TQue<QuePosition::VECOUT, 1> outQueGradZ_;

    // 计算 buffer
    TBuf<QuePosition::VECCALC> gradMergeFp32_;
    TBuf<QuePosition::VECCALC> globalAttnFp32_;
    TBuf<QuePosition::VECCALC> localAttnFp32_;
    TBuf<QuePosition::VECCALC> sigmoidGBuf_;
    TBuf<QuePosition::VECCALC> sigmoidLBuf_;
    TBuf<QuePosition::VECCALC> reduceGBuf_;
    TBuf<QuePosition::VECCALC> reduceLBuf_;
    TBuf<QuePosition::VECCALC> reduceTmpBuf_;
};
} // namespace ClaGateBackwardOps

#endif // CLA_GATE_BACKWARD_ARCH35_H_
