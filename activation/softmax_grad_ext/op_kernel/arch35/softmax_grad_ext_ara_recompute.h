/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file softmax_grad_ext_ara_recompute.h
 * \brief ara 重计算 kernel：参照 softmax_grad arch35 的 SoftmaxGradARARecompute 移植（A1~A10 适配）
 */

#ifndef SOFTMAX_GRAD_EXT_ARA_RECOMPUTE_H
#define SOFTMAX_GRAD_EXT_ARA_RECOMPUTE_H

#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "kernel_operator.h"
#include "softmax_grad_ext_base.h"

namespace SoftmaxGradExt {
using namespace AscendC;
using namespace AscendC::Reg;

using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskMergeMode;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;

template <typename T>
class SoftmaxGradExtARARecompute : public SoftmaxGradExtBase {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t BUFFER_DEPTH = 1;

    static constexpr uint16_t VECTOR_LENGTH = platform::GetVRegSize();
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
    static constexpr int64_t BLOCK_SIZE = platform::GetUbBlockSize();

public:
    __aicore__ inline SoftmaxGradExtARARecompute(){};

    __aicore__ inline SoftmaxGradExtARARecompute(const SoftmaxGradExtARARecomputeTilingData* tilingDataIn)
    {
        tilingData_ = tilingDataIn;
    }

    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, TPipe* pipeIn)
    {
        pipe_ = pipeIn;

        gradGm_.SetGlobalBuffer((__gm__ T*)grad);
        x1Gm_.SetGlobalBuffer((__gm__ T*)x1);
        x2Gm_.SetGlobalBuffer((__gm__ T*)x2);
        yGm_.SetGlobalBuffer((__gm__ T*)y);
        workspaceGm_.SetGlobalBuffer((__gm__ float*)workspace);

        int64_t xShapeLen = tilingData_->tileA0Len * tilingData_->binAddRFactor;
        pipe_->InitBuffer(gradQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pipe_->InitBuffer(x1Queue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pipe_->InitBuffer(x2Queue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pipe_->InitBuffer(yQueue_, BUFFER_NUM, xShapeLen * sizeof(float));

        pipe_->InitBuffer(cacheBuffer_, tilingData_->binAddCacheBufferCount * tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(tempBuffer_, tilingData_->tileA0Len * sizeof(float));

        if (tilingData_->rOuter > 1) {
            // 阶段2归并用：一次载入该tile全部rOuter行部分和
            pipe_->InitBuffer(partialQueue_, BUFFER_DEPTH,
                              tilingData_->rOuter * tilingData_->tileA0Len * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        if (tilingData_->rOuter > 1) {
            ProcessSplitR();
            return;
        }

        int64_t blockIdx = GetBlockIdx();
        int64_t beginIdx = blockIdx * tilingData_->tilesPerCore;
        int64_t endIdx = beginIdx + tilingData_->tilesPerCore;
        endIdx = endIdx > tilingData_->totalTiles ? tilingData_->totalTiles : endIdx;

        // pattern is [A1, R, A0]
        for (int64_t curIdx = beginIdx; curIdx < endIdx; curIdx++) {
            int64_t curA0Idx = curIdx % tilingData_->tileA0Outer;
            int64_t curA1Idx = curIdx / tilingData_->tileA0Outer;

            uint32_t curTileA0Len = curA0Idx == (tilingData_->tileA0Outer - 1) ? tilingData_->tileA0Tail :
                                                                                 tilingData_->tileA0Len;

            int64_t xOffset =
                // a1 offset
                curA1Idx * tilingData_->totalRLen * tilingData_->totalA0Len +
                // a0 offset
                curA0Idx * tilingData_->tileA0Len;

            uint16_t loopA0Num = ops::CeilDiv(curTileA0Len, VL_FP32);

            CalcReduceSum(curTileA0Len, xOffset, loopA0Num);

            for (int64_t idx = 0; idx < tilingData_->binAddRTotalLoop; idx++) {
                int64_t curTileRLen = idx == (tilingData_->binAddRTotalLoop - 1) ? tilingData_->binAddRTail :
                                                                                   tilingData_->binAddRFactor;

                int64_t offset = xOffset + idx * tilingData_->binAddRFactor * tilingData_->totalA0Len;
                CopyInX(offset, curTileRLen, curTileA0Len, true);
                CalcOutput(curTileRLen, curTileA0Len, loopA0Num);
                CopyOutY(offset, curTileRLen, curTileA0Len);
            }
        }
    }

private:
    // R轴切核两阶段核复用（tiling保证split时a1Inner=1）：
    // 阶段1：各核处理(task=tile*rIdx)任务，CalcReduceSum在R切片内做二分累加（tiling已把二分参数
    // 按rInner切片化，全部切片内相对偏移，本函数零改动复用），部分和经MTE3写GM workspace；
    // SyncAll后阶段2：读回该tile全部rOuter行部分和归并成xSum，原分块循环平移到切片内算输出。
    // SyncAll必须所有已启动核（blockDim=usedCoreNums）都到达，空任务区间核也走主干，不得提前return。
    __aicore__ inline void ProcessSplitR()
    {
        int64_t blockIdx = GetBlockIdx();
        int64_t totalTasks = tilingData_->totalTiles * tilingData_->rOuter;
        int64_t taskPerCore = ops::CeilDiv(totalTasks, tilingData_->usedCoreNums);
        int64_t begin = blockIdx * taskPerCore;
        int64_t end = begin + taskPerCore;
        end = end > totalTasks ? totalTasks : end;

        // 阶段1：R切片部分和落盘（CalcReduceSum原函数零改动）
        for (int64_t task = begin; task < end; task++) {
            int64_t tileIdx = task / tilingData_->rOuter;
            int64_t rIdx = task - tileIdx * tilingData_->rOuter;
            int64_t curA0Idx = tileIdx % tilingData_->tileA0Outer;
            int64_t curA1Idx = tileIdx / tilingData_->tileA0Outer;

            uint32_t curTileA0Len = curA0Idx == (tilingData_->tileA0Outer - 1) ? tilingData_->tileA0Tail :
                                                                                 tilingData_->tileA0Len;

            int64_t xOffset = curA1Idx * tilingData_->totalRLen * tilingData_->totalA0Len +
                              curA0Idx * tilingData_->tileA0Len + rIdx * tilingData_->rInner * tilingData_->totalA0Len;

            uint16_t loopA0Num = ops::CeilDiv(curTileA0Len, VL_FP32);

            CalcReduceSum(curTileA0Len, xOffset, loopA0Num);

            StoreXSumToWorkspace(task * tilingData_->tileA0Len);
        }

        // 跨核同步：内部含PipeBarrier<PIPE_ALL>，MTE3天然排空，阶段2读workspace可见
        AscendC::SyncAll();

        // 阶段2：读回部分和归并，切片内分块循环算输出（原分块循环平移，函数零改动）
        for (int64_t task = begin; task < end; task++) {
            int64_t tileIdx = task / tilingData_->rOuter;
            int64_t rIdx = task - tileIdx * tilingData_->rOuter;
            int64_t curA0Idx = tileIdx % tilingData_->tileA0Outer;
            int64_t curA1Idx = tileIdx / tilingData_->tileA0Outer;

            uint32_t curTileA0Len = curA0Idx == (tilingData_->tileA0Outer - 1) ? tilingData_->tileA0Tail :
                                                                                 tilingData_->tileA0Len;

            int64_t xOffset = curA1Idx * tilingData_->totalRLen * tilingData_->totalA0Len +
                              curA0Idx * tilingData_->tileA0Len + rIdx * tilingData_->rInner * tilingData_->totalA0Len;

            uint16_t loopA0Num = ops::CeilDiv(curTileA0Len, VL_FP32);

            LoadXSumFromWorkspace(tileIdx * tilingData_->rOuter * tilingData_->tileA0Len);

            for (int64_t idx = 0; idx < tilingData_->binAddRTotalLoop; idx++) {
                int64_t curTileRLen = idx == (tilingData_->binAddRTotalLoop - 1) ? tilingData_->binAddRTail :
                                                                                   tilingData_->binAddRFactor;

                int64_t offset = xOffset + idx * tilingData_->binAddRFactor * tilingData_->totalA0Len;
                CopyInX(offset, curTileRLen, curTileA0Len, true);
                CalcOutput(curTileRLen, curTileA0Len, loopA0Num);
                CopyOutY(offset, curTileRLen, curTileA0Len);
            }
        }
    }

    // 阶段1部分和经VECOUT队列MTE3写GM workspace（禁止标量/向量直写GM：各核独立DCache按cache
    // line回写，参照swiglu_group_grad WriteScalarFloat范式）
    __aicore__ inline void StoreXSumToWorkspace(int64_t wsFloatOffset)
    {
        LocalTensor<float> wsTensor = yQueue_.AllocTensor<float>();
        __ubuf__ float* src = (__ubuf__ float*)xSumTensor_.GetPhyAddr();
        __ubuf__ float* dst = (__ubuf__ float*)wsTensor.GetPhyAddr();

        uint32_t tileA0Len = tilingData_->tileA0Len;
        uint16_t loopA0Num = ops::CeilDiv(tileA0Len, VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> xSumReg;
            MaskReg pregMask;
            for (uint16_t k = 0; k < loopA0Num; k++) {
                // UpdateMask(N)=min(N,VL)语义，精确掩码搬运（tileA0Len为VL整数倍时为全1）
                uint32_t sreg = tileA0Len - k * VL_FP32;
                pregMask = UpdateMask<float>(sreg);
                LoadAlign<float, LoadDist::DIST_NORM>(xSumReg, src + k * VL_FP32);
                StoreAlign<float, StoreDist::DIST_NORM>(dst + k * VL_FP32, xSumReg, pregMask);
            }
        }

        yQueue_.EnQue(wsTensor);
        LocalTensor<float> out = yQueue_.DeQue<float>();
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = tilingData_->tileA0Len * sizeof(float);
        DataCopyPad(workspaceGm_[wsFloatOffset], out, copyParams);
        yQueue_.FreeTensor(out);
    }

    // 阶段2载入该tile全部rOuter行部分和并归并成xSum（ReduceSum dst用tempBuffer_并赋xSumTensor_，
    // 阶段2不再调用CalcReduceSum，tempBuffer_无占用冲突）
    __aicore__ inline void LoadXSumFromWorkspace(int64_t wsFloatOffset)
    {
        LocalTensor<float> partialTensor = partialQueue_.AllocTensor<float>();
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = tilingData_->rOuter * tilingData_->tileA0Len * sizeof(float);
        DataCopyPadExtParams<float> padParams;
        padParams.isPad = false;
        DataCopyPad(partialTensor, workspaceGm_[wsFloatOffset], copyParams, padParams);
        partialQueue_.EnQue(partialTensor);
        partialTensor = partialQueue_.DeQue<float>();

        xSumTensor_ = tempBuffer_.Get<float>();
        uint32_t srcShape[2] = {uint32_t(tilingData_->rOuter), uint32_t(tilingData_->tileA0Len)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(xSumTensor_, partialTensor, srcShape, false);
        partialQueue_.FreeTensor(partialTensor);
    }

    __aicore__ inline void CalcReduceSum(uint32_t curTileA0Len, int64_t xOffsetStart, uint16_t loopA0Num)
    {
        tempTensor_ = tempBuffer_.Get<float>();
        cacheTensor_ = cacheBuffer_.Get<float>();

        int64_t blockOffset = tilingData_->totalA0Len * tilingData_->binAddRFactor;

        for (int64_t basicBlockIdx = 0; basicBlockIdx < tilingData_->binAddBasicBlockLoop; basicBlockIdx++) {
            ProcessMainBlock(tilingData_->binAddRFactor, curTileA0Len, xOffsetStart + basicBlockIdx * blockOffset,
                             loopA0Num);
            if (basicBlockIdx < tilingData_->binAddMainFoldCount) {
                ProcessFoldBlock(tilingData_->binAddRFactor, curTileA0Len,
                                 xOffsetStart + (basicBlockIdx + tilingData_->binAddBasicBlockLoop) * blockOffset,
                                 loopA0Num);
            } else if (basicBlockIdx == tilingData_->binAddMainFoldCount && tilingData_->binAddRTail > 0 &&
                       tilingData_->binAddRTail != tilingData_->binAddRFactor) {
                ProcessFoldBlock(tilingData_->binAddRTail, curTileA0Len,
                                 xOffsetStart + (basicBlockIdx + tilingData_->binAddBasicBlockLoop) * blockOffset,
                                 loopA0Num);
            }
            ProcessSummation(basicBlockIdx, tilingData_->binAddRFactor);
        }

        if (tilingData_->binAddBasicBlockLoop == 0) {
            ProcessMainBlock(tilingData_->binAddRTail, curTileA0Len, xOffsetStart, loopA0Num);
            ProcessSummation(0, tilingData_->binAddRTail);
        }

        xSumTensor_ = cacheTensor_[tilingData_->binAddResultCacheID * tilingData_->tileA0Len];
    }

    // copy to main
    __aicore__ inline void ProcessMainBlock(const int64_t curTileRLen, const int64_t curTileA0Len,
                                            const int64_t gmOffset, uint16_t loopA0Num)
    {
        CopyInX(gmOffset, curTileRLen, curTileA0Len);

        LocalTensor<T> gradMain_ = gradQueue_.DeQue<T>();
        LocalTensor<T> x1Main_ = x1Queue_.DeQue<T>();
        yMain_ = yQueue_.AllocTensor<float>();

        uint16_t outerLoopTimes = static_cast<uint16_t>(curTileRLen);
        uint32_t outerLoopSrcStride = tilingData_->tileA0Len;

        __ubuf__ float* dst = (__ubuf__ float*)yMain_.GetPhyAddr();
        __ubuf__ T* grad = (__ubuf__ T*)gradMain_.GetPhyAddr();
        __ubuf__ T* x1 = (__ubuf__ T*)x1Main_.GetPhyAddr();

        __VEC_SCOPE__
        {
            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            RegTensor<float> gradReg;
            RegTensor<float> x1Reg;

            for (uint16_t j = 0; j < loopA0Num; ++j) {
                pregMask = UpdateMask<float>(sreg);
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    uint32_t xOffset = i * outerLoopSrcStride + j * VL_FP32;
                    LoadTensorForDtypeT(grad, gradReg, pregMask, xOffset);
                    LoadTensorForDtypeT(x1, x1Reg, pregMask, xOffset);
                    Mul(gradReg, gradReg, x1Reg, pregMask);
                    StoreAlign((__ubuf__ float*)dst + xOffset, gradReg, pregMask);
                }
            }
        }

        gradQueue_.FreeTensor(gradMain_);
        x1Queue_.FreeTensor(x1Main_);
    }

    // fold cast fp32 加到main
    __aicore__ inline void ProcessFoldBlock(const int64_t curTileRLen, const int64_t curTileA0Len,
                                            const int64_t gmOffset, uint16_t loopA0Num)
    {
        CopyInX(gmOffset, curTileRLen, curTileA0Len);

        LocalTensor<T> gradFold = gradQueue_.DeQue<T>();
        LocalTensor<T> x1Fold = x1Queue_.DeQue<T>();

        uint16_t outerLoopTimes = static_cast<uint16_t>(curTileRLen);
        uint32_t outerLoopSrcStride = tilingData_->tileA0Len;

        __ubuf__ float* dst = (__ubuf__ float*)yMain_.GetPhyAddr();
        __ubuf__ T* grad = (__ubuf__ T*)gradFold.GetPhyAddr();
        __ubuf__ T* x1 = (__ubuf__ T*)x1Fold.GetPhyAddr();

        __VEC_SCOPE__
        {
            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            RegTensor<float> gradReg;
            RegTensor<float> x1Reg;

            for (uint16_t j = 0; j < loopA0Num; ++j) {
                pregMask = UpdateMask<float>(sreg);
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    uint32_t xOffset = i * outerLoopSrcStride + j * VL_FP32;
                    LoadTensorForDtypeT(grad, gradReg, pregMask, i * outerLoopSrcStride + j * VL_FP32);
                    LoadTensorForDtypeT(x1, x1Reg, pregMask, i * outerLoopSrcStride + j * VL_FP32);
                    Mul(gradReg, gradReg, x1Reg, pregMask);
                    LoadAlign(x1Reg, (__ubuf__ float*)dst + xOffset);
                    Add(x1Reg, x1Reg, gradReg, pregMask);
                    StoreAlign((__ubuf__ float*)dst + xOffset, x1Reg, pregMask);
                }
            }
        }

        gradQueue_.FreeTensor(gradFold);
        x1Queue_.FreeTensor(x1Fold);
    }

    __aicore__ inline void ProcessSummation(const int64_t basicBlockIdx, int64_t binAddRLen)
    {
        int64_t cacheID = GetCacheID(basicBlockIdx);
        uint32_t srcShape[2] = {uint32_t(binAddRLen), uint32_t(tilingData_->tileA0Len)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(tempTensor_, yMain_, srcShape, false);
        yQueue_.FreeTensor(yMain_);
        UpdateCache(cacheTensor_, tempTensor_, cacheID, tilingData_->tileA0Len, tilingData_->tileA0Len);
    }

    __aicore__ inline void CopyInX(int64_t xGmOffset, int64_t curTileRLen, uint32_t curTileA0Len, bool withX2 = false)
    {
        DataCopyExtParams params;
        params.blockCount = curTileRLen;
        params.blockLen = curTileA0Len * sizeof(T);
        params.srcStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T);
        params.dstStride = (tilingData_->tileA0Len * sizeof(T) - params.blockLen) / BLOCK_SIZE;
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;

        LocalTensor<T> grad = gradQueue_.AllocTensor<T>();
        DataCopyPad(grad, gradGm_[xGmOffset], params, padParams);
        gradQueue_.EnQue(grad);

        LocalTensor<T> x1 = x1Queue_.AllocTensor<T>();
        DataCopyPad(x1, x1Gm_[xGmOffset], params, padParams);
        x1Queue_.EnQue(x1);

        if (withX2) {
            if (tilingData_->x2IsScalar == 1) {
                // x2为单点输入：搬1个元素，广播在CalcOutput内完成（ext ar系列既有模式）
                DataCopyExtParams x2CopyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(T)),
                                               static_cast<uint32_t>(0), static_cast<uint32_t>(0),
                                               static_cast<uint32_t>(0)};
                DataCopyPadExtParams<T> x2PadParams{true, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                                    static_cast<T>(0.0)};
                LocalTensor<T> x2 = x2Queue_.AllocTensor<T>();
                DataCopyPad<T>(x2, x2Gm_[0], x2CopyParams, x2PadParams);
                x2Queue_.EnQue(x2);
            } else {
                LocalTensor<T> x2 = x2Queue_.AllocTensor<T>();
                DataCopyPad(x2, x2Gm_[xGmOffset], params, padParams);
                x2Queue_.EnQue(x2);
            }
        }
    }

    __aicore__ inline void CalcOutput(int64_t curTileRLen, uint32_t curTileA0Len, uint16_t loopA0Num)
    {
        LocalTensor<T> grad = gradQueue_.DeQue<T>();
        __ubuf__ T* gradLocal = (__ubuf__ T*)grad.GetPhyAddr();
        LocalTensor<T> x1 = x1Queue_.DeQue<T>();
        __ubuf__ T* x1Local = (__ubuf__ T*)x1.GetPhyAddr();
        LocalTensor<T> x2 = x2Queue_.DeQue<T>();
        __ubuf__ T* x2Local = (__ubuf__ T*)x2.GetPhyAddr();

        LocalTensor<T> y = yQueue_.template AllocTensor<T>();
        __ubuf__ T* yLocal = (__ubuf__ T*)y.GetPhyAddr();

        __ubuf__ float* xSumLocal = (__ubuf__ float*)xSumTensor_.GetPhyAddr();

        if (tilingData_->x2IsScalar == 1) {
            // x2为单点输入：按本binAdd块整块广播
            Duplicate<T>(x2, x2, curTileRLen * static_cast<int64_t>(tilingData_->tileA0Len));
        }

        uint32_t tileA0Len = tilingData_->tileA0Len;
        uint16_t curTileRLenVl = static_cast<uint16_t>(curTileRLen);
        __VEC_SCOPE__
        {
            RegTensor<float> gradReg;
            RegTensor<float> x1Reg;
            RegTensor<float> x2Reg;
            RegTensor<float> sumReg;

            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xSumLocal + k * VL_FP32);
                for (uint16_t i = 0; i < curTileRLenVl; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT(gradLocal, gradReg, pregMask, xOffset);
                    LoadTensorForDtypeT(x1Local, x1Reg, pregMask, xOffset);
                    LoadTensorForDtypeT(x2Local, x2Reg, pregMask, xOffset);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                    Mul(gradReg, gradReg, x1Reg, pregMask);
                    FusedMulSubDst(gradReg, x1Reg, sumReg, pregMask);
                    Mul(gradReg, gradReg, x2Reg, pregMask);
#else
                    Mul(gradReg, gradReg, x1Reg, pregMask);
                    Neg(x1Reg, x1Reg, pregMask);
                    MulAddDst(gradReg, x1Reg, sumReg, pregMask);
                    Mul(gradReg, gradReg, x2Reg, pregMask);
#endif

                    // copy out
                    if constexpr (IsSameType<T, float>::value) {
                        StoreAlign(((__ubuf__ float*)yLocal) + xOffset, gradReg, pregMask);
                    } else { // fp16、bf16
                        RegTensor<T> xFp16;
                        Cast<T, float, castTraitFp32ToFp16>(xFp16, gradReg, pregMask);
                        StoreAlign<T, StoreDist::DIST_PACK_B32>(((__ubuf__ T*)yLocal) + xOffset, xFp16, pregMask);
                    }
                }
            }
        }

        yQueue_.EnQue(y);

        gradQueue_.FreeTensor<T>(grad);
        x1Queue_.FreeTensor<T>(x1);
        x2Queue_.FreeTensor<T>(x2);
    }

    __aicore__ inline void LoadTensorForDtypeT(__ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
    {
        if constexpr (IsSameType<T, float>::value) {
            LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
        } else { // fp16、bf16
            RegTensor<T> xFp16;
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src + offset));
            Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
        }
    }

    __aicore__ inline void CopyOutY(int64_t yGmOffset, int64_t curTileRLen, uint32_t curTileA0Len)
    {
        LocalTensor<T> y = yQueue_.DeQue<T>();
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = curTileRLen;
        copyOutParams.blockLen = curTileA0Len * sizeof(T);
        copyOutParams.srcStride = (tilingData_->tileA0Len - curTileA0Len) * sizeof(T) / BLOCK_SIZE;
        copyOutParams.dstStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T);
        DataCopyPad<T, PaddingMode::Normal>(yGm_[yGmOffset], y, copyOutParams);
        yQueue_.FreeTensor(y);
    }

private:
    const SoftmaxGradExtARARecomputeTilingData* tilingData_;

    TPipe* pipe_;

    TQue<QuePosition::VECIN, BUFFER_DEPTH> gradQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> x1Queue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> x2Queue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> yQueue_;
    // R轴切核时阶段2载入部分和用（rOuter>1才InitBuffer）
    TQue<QuePosition::VECIN, BUFFER_DEPTH> partialQueue_;

    GlobalTensor<T> yGm_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> x1Gm_;
    GlobalTensor<T> x2Gm_;
    // R轴切核部分和GM workspace（[tileIdx][rIdx][tileA0Len]布局的float）
    GlobalTensor<float> workspaceGm_;

    // bin add
    TBuf<TPosition::VECCALC> cacheBuffer_;
    TBuf<TPosition::VECCALC> tempBuffer_;

    LocalTensor<float> tempTensor_;
    LocalTensor<float> cacheTensor_;

    LocalTensor<float> xSumTensor_;

    LocalTensor<float> yMain_;
};
} // namespace SoftmaxGradExt

#endif
