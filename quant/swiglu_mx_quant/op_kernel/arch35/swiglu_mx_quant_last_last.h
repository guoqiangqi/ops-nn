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
 * \file swiglu_mx_quant_last_last.h
 * \brief Regbase implementation for SwiGLU + MX quantization (Simplified version)
 * 
 * Fixed parameters:
 * - T = bfloat16_t (input dtype)
 * - T_IDX = int32_t (group_index dtype)
 * - isGroupIndex = true (required for MoE)
 * - swigluMode = 0 (standard SwiGLU)
 * - activateLeft = false (right-half activation)
 * - scaleAlg = 0 (OCP algorithm)
 * - roundMode = rint (FP8 fixed)
 * - Output: FP8_E5M2 or FP8_E4M3FN (only 2 options)
 */

#ifndef SWIGLU_MX_QUANT_LAST_LAST_H
#define SWIGLU_MX_QUANT_LAST_LAST_H

#include "swiglu_mx_quant_common.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"
#include "kernel_tiling/kernel_tiling.h"
#include "swiglu_mx_quant_tiling_data.h"

namespace SwigluMxQuant {
using namespace AscendC;

template <typename U>
class SwigluMxQuantLastLast {
public:
    using T = bfloat16_t;
    using T_IDX = int32_t;

    __aicore__ inline SwigluMxQuantLastLast(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR group_index, GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace,
        const SwigluMxQuantTilingData *__restrict tilingData, AscendC::TPipe *pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitGroupIndex();
    __aicore__ inline void Compute(int64_t dim0Size, int64_t dim1Size, int64_t dim1AlignSize, bool isTailDim1);
    __aicore__ inline void ComputeF8(__local_mem__ T *swigluUbAddr, __local_mem__ uint16_t *maxExpUbAddr,
        __local_mem__ uint16_t *halfScaleLocalAddr, int64_t dim0Size, int64_t dim1Size, int64_t dim1AlignSize);
    __aicore__ inline void ComputeScale(__local_mem__ uint16_t *maxExpAddr, __local_mem__ uint16_t *mxScaleLocalAddr,
        __local_mem__ uint16_t *halfScaleLocalAddr, int64_t dim0OnceSize, int64_t dim1OnceSize, int64_t alignDim1Size);
    __aicore__ inline void ComputeVfMaxExpVf(__local_mem__ T *srcAddr, __local_mem__ uint16_t *maxExpAddr,
        int64_t dim0OnceSize, int64_t dim1OnceSize, int64_t alignDim1Size);
    __aicore__ inline void ComputeVfSwigluV1(__local_mem__ T *x1UbAddr, __local_mem__ T *x2UbAddr,
        __local_mem__ T *swigluUbAddr, int64_t dim0OnceSize, int64_t dim1OnceSize, int64_t dim1AlignSize,
        bool isTailDim1);
    __aicore__ inline void CopyIn(int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t dim0OnceSize, int64_t dim1OnceSize);
    __aicore__ inline void CopyOut(int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t dim0OnceSize, int64_t dim1OnceSize,
        int64_t dim1OnceSizeAlgin);

private:
    // ==================== Global Tensor ====================
    GlobalTensor<T> xGm_;              // 输入数据 x: shape=[dim0, dim1], dtype=BF16
    GlobalTensor<T_IDX> groupIndexGm_; // MoE分组索引: shape=[groupIndexNum], dtype=INT32, 每个元素表示对应专家的行数
    GlobalTensor<uint8_t> yGm_;        // 输出量化结果: shape=[dim0, dim1/2], dtype=FP8
    GlobalTensor<uint8_t> scaleGm_;    // 输出mxscale: shape=[dim0, dim1/2/32], dtype=E8M0 (每32个数一个scale)

    const SwigluMxQuantTilingData *tiling_;
    AscendC::TPipe *pipe_;

    // ==================== UB Buffer (TQue/TBuf) ====================
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQuex_;       // 输入队列: 存放x数据 (左半+右半)
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQuey_;     // 输出队列: 存放FP8量化结果
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueScale_; // 输出队列: 存放E8M0 scale

    TBuf<QuePosition::VECCALC> reduceSumBuffer_;      // 用于group_index累加求和
    TBuf<QuePosition::VECCALC> swigluBuffer_;         // SwiGLU中间结果: Swish(right) × left
    TBuf<QuePosition::VECCALC> maxExpBuffer_;         // 每32个数的最大指数 (用于计算scale)
    TBuf<QuePosition::VECCALC> maxhalfScaleBuffer_;   // halfScale (用于量化乘法: swiglu × halfScale)

    int32_t blockIdx_ = 0;

    // ==================== 数据维度参数 ====================
    // 注意命名对应: Tiling用Dim1表示行, Kernel用Dim0表示行 (存在命名混乱)
    int64_t realCoreNum_ = 0;      // 实际使用的核数 (可能小于配置核数, 由数据量决定)
    int64_t dim0Size_ = 0;         // 行总数 = batch × seq (来自 tiling_->inputDim1)
    int64_t dim1Size_ = 0;         // 列总数 = hiddenDim × 2 (来自 tiling_->inputDim2, SwiGLU输入双倍)
    
    // ==================== UB切分参数 ====================
    int64_t factorDim0Size_ = 0;   // UB一次处理的行数 (来自 tiling_->maxBasicNumUbDim1, 受UB容量限制)
    int64_t factorDim1Size_ = 0;   // UB一次处理的列块数 (来自 tiling_->maxBasicNumUbDim2, 每块256列)
    
    // ==================== MoE多核分配参数 ====================
    // 核分配策略: 前tailBlock_个核多处理1行, 后面核处理基础行数
    int64_t blockFactor_ = 0;      // 每核基础分配行数 = 总行数 / realCoreNum_
    int64_t tailBlock_ = 0;        // 多分配1行的核数 (前核数量) = 总行数 % realCoreNum_
    
    // 前核(B=Front/Bigger)参数: blockIdx < tailBlock_ 的核
    int64_t loopTimesBDim0_ = 0;   // 前核的行循环次数 = ceil((blockFactor+1) / factorDim0Size_)
    int64_t tailBDim0_ = 0;        // 前核行循环的尾块大小
    // 后核(T=Tail)参数: blockIdx >= tailBlock_ 的核
    int64_t loopTimesTDim0_ = 0;   // 后核的行循环次数 = ceil(blockFactor / factorDim0Size_)
    int64_t tailTDim0_ = 0;        // 后核行循环的尾块大小
    
    // 列循环参数 (所有核相同)
    int64_t loopTimesDim1_ = 0;    // 列循环次数 = ceil(列总数 / (factorDim1Size × 256))
    int64_t tailDim1_ = 0;         // 列循环的尾块大小
    
    int64_t groupIndexNum_ = 0;    // group_index数组长度 (专家数量)
    int64_t halfInput_ = 0;        // SwiGLU半宽 = dim1Size_ / 2 (即hiddenDim)

    // ==================== 当前核运行参数 (Process中计算) ====================
    int64_t blockOffset_ = 0;      // 当前核的行偏移起点 (在总数据中的位置)
    int64_t blockFactorNum_ = 0;   // 当前核处理的行数 (前核=blockFactor+1, 后核=blockFactor)
    int64_t loopTimesDim0_ = 0;    // 当前核的行循环次数
    int64_t tailDim0_ = 0;         // 当前核行循环的尾块大小
    
    // ==================== 量化参数 ====================
    uint16_t f8Emax_ = 0;          // FP8的emax值: E5M2=15 (0x0780), E4M3=8 (0x0400)
    int64_t outputScaleRowBytes_ = 0;  // 每行scale输出字节数 = ceil(hiddenDim/32) × 2
    
    // ==================== 硬件参数 ====================
    uint32_t vfLenT_ = Ops::Base::GetVRegSize() / sizeof(T);      // 向量寄存器可容纳的BF16数量 (通常128)
    uint32_t oneBlockUb_ = Ops::Base::GetUbBlockSize();           // UB块大小 (通常64 bytes)
    uint32_t oneBlockNum_ = oneBlockUb_ / sizeof(T);              // 一个UB块的BF16数量 (通常32)
    uint32_t vfLenFp32_ = Ops::Base::GetVRegSize() / sizeof(float); // 向量寄存器可容纳的FP32数量 (通常64)
};

template <typename T_IDX>
__aicore__ inline void ReduceAllVfMoE(LocalTensor<T_IDX> &reduceSumUb, LocalTensor<T_IDX> &groupIndexUb,
    int64_t groupIndexNum_)
{
    uint32_t vfTidx = Ops::Base::GetVRegSize() / sizeof(T_IDX);
    uint16_t times = groupIndexNum_ / vfTidx;
    uint32_t tailNum = groupIndexNum_ % vfTidx;
    uint16_t tailTimes = tailNum != 0 ? 1 : 0;
    auto dstAddr = (__ubuf__ T_IDX *)reduceSumUb.GetPhyAddr();
    auto srcAddr = (__ubuf__ T_IDX *)groupIndexUb.GetPhyAddr();
    auto srcAddr1 = (__ubuf__ T_IDX *)groupIndexUb[times * vfTidx].GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T_IDX> addReg;
        AscendC::MicroAPI::RegTensor<T_IDX> reduceSumReg;
        AscendC::MicroAPI::RegTensor<T_IDX> reduceSumTReg;
        AscendC::MicroAPI::RegTensor<T_IDX> srcReg;
        AscendC::MicroAPI::Duplicate(addReg, 0);
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::CreateMask<T_IDX, MicroAPI::MaskPattern::ALL>();
        for (uint16_t i = 0; i < times; i++) {
            AscendC::MicroAPI::AddrReg srcIdxOffset = AscendC::MicroAPI::CreateAddrReg<T_IDX>(i, vfTidx);
            AscendC::MicroAPI::DataCopy(srcReg, srcAddr, srcIdxOffset);
            AscendC::MicroAPI::Add(addReg, addReg, srcReg, mask);
        }
        AscendC::MicroAPI::ReduceSum(reduceSumReg, addReg, mask);
        for (uint16_t j = 0; j < tailTimes; j++) {
            AscendC::MicroAPI::MaskReg maskT = AscendC::MicroAPI::UpdateMask<T_IDX>(tailNum);
            AscendC::MicroAPI::DataCopy(srcReg, srcAddr1);
            AscendC::MicroAPI::ReduceSum(reduceSumTReg, srcReg, maskT);
            AscendC::MicroAPI::Add(reduceSumReg, reduceSumTReg, reduceSumReg, maskT);
        }
        AscendC::MicroAPI::MaskReg maskOne = AscendC::MicroAPI::CreateMask<T_IDX, MicroAPI::MaskPattern::VL1>();
        AscendC::MicroAPI::DataCopy(dstAddr, reduceSumReg, maskOne);
    }
}

template <typename U>
__aicore__ inline void ComputeDataF8MoE(__ubuf__ bfloat16_t *srcAddr, __ubuf__ uint16_t *halfScaleLocalAddr,
    __ubuf__ int8_t *outLocalAddr, int64_t dim0OnceSize, int64_t dim1OnceSize, int64_t dim1AlignSize)
{
    uint32_t totalCountInUB = dim0OnceSize * dim1AlignSize;
    uint16_t loopNum = CeilDivision(totalCountInUB, QUANT_ONCE_NUM);
    int64_t elementAfterReduce = SCALE_ONCE_NUM;
    int64_t onceXNum = QUANT_ONCE_NUM;
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
        AscendC::MicroAPI::RegTensor<float> floatScaleForMul;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;
        AscendC::MicroAPI::RegTensor<float> vdExp0FP32Zero;
        AscendC::MicroAPI::RegTensor<float> vdExp0FP32One;
        AscendC::MicroAPI::RegTensor<float> vdExp1FP32Zero;
        AscendC::MicroAPI::RegTensor<float> vdExp1FP32One;
        AscendC::MicroAPI::RegTensor<U> vdExp0FP8Zero;
        AscendC::MicroAPI::RegTensor<U> vdExp0FP8One;
        AscendC::MicroAPI::RegTensor<U> vdExp1FP8Zero;
        AscendC::MicroAPI::RegTensor<U> vdExp1FP8One;
        AscendC::MicroAPI::MaskReg maskAll =
            AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::MaskReg maskAllB8 =
            AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();
        for (uint16_t i = 0; i < loopNum; i++) {
            AscendC::MicroAPI::DataCopy<
                bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, onceXNum);
            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, halfScaleLocalAddr, elementAfterReduce);
            AscendC::MicroAPI::Mul(vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
            AscendC::MicroAPI::Mul(vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
            AscendC::MicroAPI::Cast<float, bfloat16_t, CAST_ZERO>(vdExp0FP32Zero, vdExp0, maskAll);
            AscendC::MicroAPI::Cast<float, bfloat16_t, CAST_ONE>(vdExp0FP32One, vdExp0, maskAll);
            AscendC::MicroAPI::Cast<float, bfloat16_t, CAST_ZERO>(vdExp1FP32Zero, vdExp1, maskAll);
            AscendC::MicroAPI::Cast<float, bfloat16_t, CAST_ONE>(vdExp1FP32One, vdExp1, maskAll);
            AscendC::MicroAPI::Cast<U, float, CAST_32_TO_80>(vdExp0FP8Zero, vdExp0FP32Zero, maskAll);
            AscendC::MicroAPI::Cast<U, float, CAST_32_TO_82>(vdExp0FP8One, vdExp0FP32One, maskAll);
            AscendC::MicroAPI::Cast<U, float, CAST_32_TO_81>(vdExp1FP8Zero, vdExp1FP32Zero, maskAll);
            AscendC::MicroAPI::Cast<U, float, CAST_32_TO_83>(vdExp1FP8One, vdExp1FP32One, maskAll);
        
            AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8One, maskAllB8);
            AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp1FP8Zero, maskAllB8);
            AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp1FP8One, maskAllB8);
            AscendC::MicroAPI::DataCopy<
            int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
            outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP8Zero, onceXNum, maskAllB8);
        }
    }
}

template <typename U>
__aicore__ inline void SwigluMxQuantLastLast<U>::InitGroupIndex()
{
    groupIndexNum_ = tiling_->groupIndexNum;
    LocalTensor<T_IDX> reduceSumUb = reduceSumBuffer_.Get<T_IDX>();
    LocalTensor<T_IDX> groupIndexUb = inQuex_.AllocTensor<T_IDX>();
    DataCopyExtParams copyInParam = { 1, 0, 0, 0, 0 };
    DataCopyPadExtParams<T_IDX> copyPadParams = { false, 0, 0, 0 };
    copyInParam.blockLen = groupIndexNum_ * sizeof(T_IDX);
    DataCopyPad(groupIndexUb, groupIndexGm_[0], copyInParam, copyPadParams);
    inQuex_.EnQue(groupIndexUb);
    groupIndexUb = inQuex_.DeQue<T_IDX>();
    ReduceAllVfMoE<T_IDX>(reduceSumUb, groupIndexUb, groupIndexNum_);
    inQuex_.FreeTensor(groupIndexUb);
    event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventVS);
    WaitFlag<HardEvent::V_S>(eventVS);
    int64_t allNum = static_cast<int64_t>(reduceSumUb.GetValue(0));
    blockFactor_ = allNum / realCoreNum_;
    tailBlock_ = allNum % realCoreNum_;
    int64_t bBlockNum = blockFactor_ + 1;
    int64_t tBlockNum = blockFactor_;
    if (allNum < realCoreNum_) {
        realCoreNum_ = allNum;
        blockFactor_ = 1;
        tailBlock_ = 0;
    }
    if (tailBlock_ == 0) {
        bBlockNum = blockFactor_;
        tBlockNum = blockFactor_;
    }
    loopTimesBDim0_ = (bBlockNum + factorDim0Size_ - 1) / factorDim0Size_;
    tailBDim0_ = bBlockNum - (loopTimesBDim0_ - 1) * factorDim0Size_;
    loopTimesTDim0_ = (tBlockNum + factorDim0Size_ - 1) / factorDim0Size_;
    tailTDim0_ = tBlockNum - (loopTimesTDim0_ - 1) * factorDim0Size_;
}

template <typename U>
__aicore__ inline void SwigluMxQuantLastLast<U>::Init(GM_ADDR x, GM_ADDR group_index, GM_ADDR y,
    GM_ADDR mxscale, GM_ADDR workspace, const SwigluMxQuantTilingData *__restrict tilingData, AscendC::TPipe *pipe)
{
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    tiling_ = tilingData;
    pipe_ = pipe;
    blockIdx_ = GetBlockIdx();
    xGm_.SetGlobalBuffer((__gm__ T *)x);
    yGm_.SetGlobalBuffer((__gm__ uint8_t *)y);
    scaleGm_.SetGlobalBuffer((__gm__ uint8_t *)mxscale);
    groupIndexGm_.SetGlobalBuffer((__gm__ T_IDX *)group_index);

    dim0Size_ = tiling_->inputDim1;
    dim1Size_ = tiling_->inputDim2;
    halfInput_ = dim1Size_ / CONST_2;
    realCoreNum_ = tiling_->usedCoreNum;
    factorDim0Size_ = tiling_->maxBasicNumUbDim1;
    factorDim1Size_ = tiling_->maxBasicNumUbDim2;

    int32_t factorSize = factorDim0Size_ * factorDim1Size_;
    pipe_->InitBuffer(inQuex_, CONST_2, factorSize * X_ONCE_NUM * sizeof(T));
    pipe_->InitBuffer(outQuey_, CONST_2, (factorSize * QUANT_ONCE_NUM) * sizeof(uint8_t));
    int32_t scaleUbSize = factorSize * SCALE_ONCE_NUM;
    scaleUbSize = ((scaleUbSize + CONST_64 - 1) / CONST_64) * CONST_64;
    pipe_->InitBuffer(outQueScale_, CONST_2, scaleUbSize);

    pipe_->InitBuffer(swigluBuffer_, factorSize * QUANT_ONCE_NUM * sizeof(T));
    int32_t maxExpUbSize = factorSize * SCALE_ONCE_NUM * sizeof(uint16_t);
    maxExpUbSize = ((maxExpUbSize + oneBlockUb_ - 1) / oneBlockUb_) * oneBlockUb_;
    pipe_->InitBuffer(maxExpBuffer_, maxExpUbSize);
    pipe_->InitBuffer(maxhalfScaleBuffer_, maxExpUbSize);
    pipe_->InitBuffer(reduceSumBuffer_, oneBlockUb_);

    InitGroupIndex();

    loopTimesDim1_ = tiling_->ubLoopPerRow;
    tailDim1_ = tiling_->ubTailPerRow;
    if (blockIdx_ < tailBlock_) {
        blockFactorNum_ = blockFactor_ + 1;
        blockOffset_ = blockIdx_ * blockFactorNum_;
        loopTimesDim0_ = loopTimesBDim0_;
        tailDim0_ = tailBDim0_;
    } else {
        blockFactorNum_ = blockFactor_;
        blockOffset_ = tailBlock_ * (blockFactor_ + 1) + (blockIdx_ - tailBlock_) * blockFactorNum_;
        loopTimesDim0_ = loopTimesTDim0_;
        tailDim0_ = tailTDim0_;
    }
    outputScaleRowBytes_ = (halfInput_ + CONST_32 - 1) / CONST_32;
    if (outputScaleRowBytes_ % CONST_2 != 0) {
        outputScaleRowBytes_ = outputScaleRowBytes_ + 1;
    }
    if constexpr (IsSame<U, fp8_e4m3fn_t>::value) {
        f8Emax_ = FP8_E4M3_MAX_EXP;
    }
    if constexpr (IsSame<U, fp8_e5m2_t>::value) {
        f8Emax_ = FP8_E5M2_MAX_EXP;
    }
}

template <typename U>
__aicore__ inline void SwigluMxQuantLastLast<U>::Process()
{
    if (blockIdx_ >= realCoreNum_) {  // Fixed bug: changed > to >=
        return;
    }
    int64_t dim1Size = factorDim1Size_ * QUANT_ONCE_NUM;
    int64_t scaleNum = (tailDim1_ + CONST_32 - 1) / CONST_32;
    int64_t dim1AlignSize = scaleNum * CONST_32;
    if (scaleNum % CONST_2 != 0) {
        dim1AlignSize = dim1AlignSize + CONST_32;
    }
    for (int64_t dim0LoopIdx = 0; dim0LoopIdx < loopTimesDim0_; dim0LoopIdx++) {
        int64_t dim0Size = dim0LoopIdx == loopTimesDim0_ - 1 ? tailDim0_ : factorDim0Size_;
        for (int64_t dim1LoopIdx = 0; dim1LoopIdx < loopTimesDim1_; dim1LoopIdx++) {
            int64_t dim1SizeNow = dim1LoopIdx == loopTimesDim1_ - 1 ? tailDim1_ : dim1Size;
            bool isTailDim1 = dim1LoopIdx == loopTimesDim1_ - 1 ? true : false;
            int64_t dim1AlignSizeNow = dim1LoopIdx == loopTimesDim1_ - 1 ? dim1AlignSize : dim1Size;
            CopyIn(dim0LoopIdx, dim1LoopIdx, dim0Size, dim1SizeNow);
            Compute(dim0Size, dim1SizeNow, dim1AlignSizeNow, isTailDim1);
            CopyOut(dim0LoopIdx, dim1LoopIdx, dim0Size, dim1SizeNow, dim1AlignSizeNow);
        }
    }
}

template <typename U>
__aicore__ inline void SwigluMxQuantLastLast<U>::ComputeF8(__local_mem__ T *swigluUbAddr,
    __local_mem__ uint16_t *maxExpUbAddr, __local_mem__ uint16_t *halfScaleLocalAddr,
        int64_t dim0OnceSize, int64_t dim1OnceSize, int64_t dim1AlignSize)
{
    ComputeVfMaxExpVf(swigluUbAddr, maxExpUbAddr, dim0OnceSize, dim1OnceSize, dim1AlignSize);
    LocalTensor<uint16_t> mxScaleLocal = outQueScale_.AllocTensor<uint16_t>();
    auto mxScaleLocalAddr = (__ubuf__ uint16_t *)mxScaleLocal.GetPhyAddr();
    ComputeScale(maxExpUbAddr, mxScaleLocalAddr, halfScaleLocalAddr, dim0OnceSize, dim1OnceSize, dim1AlignSize);
    outQueScale_.EnQue(mxScaleLocal);
}

template <typename U>
__aicore__ inline void SwigluMxQuantLastLast<U>::Compute(int64_t dim0OnceSize,
    int64_t dim1OnceSize, int64_t dim1AlignSize, bool isTailDim1)
{
    LocalTensor<T> xlocal = inQuex_.DeQue<T>();
    auto x2UbAddr = (__ubuf__ T *)xlocal.GetPhyAddr();  // Left half (gate)
    auto x1UbAddr = (__ubuf__ T *)xlocal[factorDim0Size_ * factorDim1Size_ * QUANT_ONCE_NUM].GetPhyAddr();  // Right half (activation)
    LocalTensor<T> swigluUb = swigluBuffer_.Get<T>();
    auto swigluUbAddr = (__ubuf__ T *)swigluUb.GetPhyAddr();
    ComputeVfSwigluV1(x1UbAddr, x2UbAddr, swigluUbAddr, dim0OnceSize, dim1OnceSize, dim1AlignSize, isTailDim1);
    inQuex_.FreeTensor(xlocal);
    LocalTensor<uint16_t> maxExpUb = maxExpBuffer_.Get<uint16_t>();
    auto maxExpUbAddr = (__ubuf__ uint16_t *)maxExpUb.GetPhyAddr();
    LocalTensor<uint16_t> halfScaleLocal = maxhalfScaleBuffer_.Get<uint16_t>();
    auto halfScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t *>(halfScaleLocal.GetPhyAddr());
    ComputeF8(swigluUbAddr, maxExpUbAddr, halfScaleLocalAddr, dim0OnceSize, dim1OnceSize, dim1AlignSize);
    LocalTensor<int8_t> outLocal = outQuey_.AllocTensor<int8_t>();
    auto outLocalAddr = (__ubuf__ int8_t *)outLocal.GetPhyAddr();
    ComputeDataF8MoE<U>(swigluUbAddr, halfScaleLocalAddr, outLocalAddr,
        dim0OnceSize, dim1OnceSize, dim1AlignSize);
    outQuey_.EnQue(outLocal);
}

/**
 * @brief 计算MX FP8量化所需的两种缩放因子（mxScale和halfScale）
 *
 * @param maxExpAddr         输入：每个数据块(32元素)的最大指数值地址（uint16_t）
 * @param mxScaleLocalAddr   输出：E8M0格式scale地址（供输出到GM，推理时反量化使用）
 * @param halfScaleLocalAddr 输出：BF16格式scale地址（供核内量化乘法使用）
 * @param dim0OnceSize       一次处理的行数
 * @param dim1OnceSize       一次处理的列数（原始大小）
 * @param alignDim1Size      对齐后的列数
 *
 * @功能说明:
 *   本函数是MX FP8量化流程的第二步，根据ComputeVfMaxExpVf输出的最大指数值，
 *   计算量化所需的缩放因子。MX规范要求每32个元素共享一个scale，scale为2^(emax-maxExp)。
 *   本函数输出两种格式的scale以满足不同需求：
 *   - mxScale(E8M0): 紧凑存储格式，仅存储指数值，用于输出和推理
 *   - halfScale(BF16): 实际数值格式，用于核内量化乘法运算
 *
 * @核心算法:
 *   量化公式: scale = 2^(emax - maxExp)
 *   其中:
 *     - emax = FP8最大指数值 (E5M2=15, E4M3=8)
 *     - maxExp = 数据块内32元素的最大指数（来自ComputeVfMaxExpVf）
 *
 * @计算步骤:
 *   1. 加载maxExp: 从UB读取每个数据块的最大指数
 *   2. NaN/零值检测: 检查maxExp是否为BF16最大值(NaN/Inf)或零值
 *   3. 指数饱和截断: 当maxExp > emax时，截断到emax防止量化溢出
 *   4. sharedExp计算: sharedExp = maxExp - emax（负值表示需要放大）
 *   5. mxScale构造: scaleValue = sharedExp >> 7（右移7位构造E8M0格式）
 *   6. 特殊值填充: NaN数据填充FP8最大指数，零值数据scale置零
 *   7. mxScale输出: E8M0格式写入输出队列，供CopyOut输出到GM
 *   8. halfScale计算: halfScale = BF16_EXP_BIAS - sharedExp（转为BF16格式）
 *   9. halfScale输出: BF16格式写入UB，供后续量化乘法使用
 *
 * @关键技术点:
 *   - E8M0格式: 纯指数格式(8bit)，无尾数位，表示2^x，紧凑存储
 *   - 右移7位: BF16指数位位于Bit8-14，右移7位后得到E8M0格式的指数值
 *   - BF16_EXP_BIAS(0x7F00): BF16指数偏置值，用于构造halfScale的BF16表示
 *   - 非对齐写入: 使用POST_MODE_UPDATE自动更新指针，提高效率
 *   - 两路scale输出: mxScale用于存储，halfScale用于计算，分离关注点
 *
 * @特殊情况处理:
 *   1. NaN/Inf数据 (maxExp == 0x7F80):
 *      - mxScale → MAX_EXP_FOR_FP8 (0x00FF，标记异常)
 *      - halfScale → NAN_CUSTOMIZATION (0x7F81，自定义NaN编码)
 *   2. 全零数据 (maxExp == 0):
 *      - mxScale → 0
 *      - halfScale → 0
 *   3. 指数溢出 (maxExp > emax):
 *      - 截断到emax，防止量化后超出FP8表示范围
 *   4. 特殊指数边界 (sharedExp == BF16_EXP_BIAS):
 *      - halfScale → 替换为SPECIAL_EXP_THRESHOLD (0x0040)，防止精度边界问题
 *
 * @数据流:
 *   输入: maxExp (每32元素块的最大指数，来自ComputeVfMaxExpVf)
 *   输出: mxScale (E8M0格式) → 输出到GM
 *   输出: halfScale (BF16格式) → 供ComputeDataF8MoE量化乘法使用
 */
template <typename U>
__aicore__ inline void SwigluMxQuantLastLast<U>::ComputeScale(
    __local_mem__ uint16_t *maxExpAddr, __local_mem__ uint16_t *mxScaleLocalAddr,
    __local_mem__ uint16_t *halfScaleLocalAddr, int64_t dim0OnceSize, int64_t dim1OnceSize, int64_t alignDim1Size)
{
    // ==================== 参数初始化 ====================
    uint32_t totalScaleInUB = dim0OnceSize * (alignDim1Size / CONST_32);  // scale总数 = 总元素数/32
    uint16_t loopNumScale = CeilDivision(totalScaleInUB, QUANT_ONCE_NUM_FP4);  // 循环次数 = ceil(scale总数/128)
    uint16_t maxExpBf16 = MAX_EXP_FOR_BF16;  // BF16 NaN/Inf检测阈值 = 0x7F80
    uint16_t fEmax = f8Emax_;  // FP8最大指数值 (E5M2=15/0x0780, E4M3=8/0x0400)
    int64_t onceNum = QUANT_ONCE_NUM_FP4;  // 单次处理128个scale (FP4对应数量)
    int64_t onceNumMxScale = CONST_64;  // mxScale写入数量 = 64 (打包写入)
    uint16_t bf16ExpBias = BF16_EXP_BIAS;  // BF16指数偏置 = 0x7F00 (127<<7)
    uint16_t maxExpFp8 = MAX_EXP_FOR_FP8;  // FP8 NaN编码值 = 0x00FF
    uint16_t nanCustomZation = NAN_CUSTOMIZATION;  // 自定义NaN值 = 0x7F81
    uint16_t specailExpThreshold = SPECIAL_EXP_THRESHOLD;  // 特殊指数阈值 = 0x0040

    __VEC_SCOPE__
    {
        // ==================== 寄存器声明与初始化 ====================
        AscendC::MicroAPI::RegTensor<uint16_t> expMask;  // NaN/Inf检测掩码寄存器
        AscendC::MicroAPI::Duplicate(expMask, maxExpBf16);  // 初始化为0x7F80
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;  // 存放从UB加载的maxExp值
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;  // BF16寄存器（备用）
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;  // BF16寄存器（备用）
        AscendC::MicroAPI::MaskReg cmpResult;  // NaN检测结果掩码 (maxExp != 0x7F80)
        AscendC::MicroAPI::MaskReg zeroMask;  // 零值检测结果掩码 (maxExp != 0)
        AscendC::MicroAPI::MaskReg cmpResultSub;  // 比较结果掩码（备用）
        AscendC::MicroAPI::MaskReg preMaskScale;  // 操作掩码（控制有效元素）
        AscendC::MicroAPI::RegTensor<uint16_t> maxExpValue;  // FP8 emax值寄存器
        AscendC::MicroAPI::Duplicate(maxExpValue, fEmax);  // 初始化为f8Emax_
        AscendC::MicroAPI::RegTensor<uint16_t> sharedExp;  // 共享指数 = maxExp - emax
        AscendC::MicroAPI::RegTensor<uint16_t> scaleValue;  // E8M0格式scale值
        AscendC::MicroAPI::RegTensor<uint16_t> scaleBias;  // BF16指数偏置寄存器
        AscendC::MicroAPI::Duplicate(scaleBias, bf16ExpBias);  // 初始化为0x7F00
        AscendC::MicroAPI::RegTensor<uint16_t> halfScale;  // BF16格式halfScale值
        AscendC::MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;  // FP8 NaN编码寄存器
        AscendC::MicroAPI::Duplicate(fp8NanRegTensor, maxExpFp8);  // 初始化为0x00FF
        AscendC::MicroAPI::RegTensor<uint16_t> zeroRegTensor;  // 零值寄存器
        AscendC::MicroAPI::Duplicate(zeroRegTensor, 0);  // 初始化为0
        AscendC::MicroAPI::RegTensor<uint16_t> nanRegTensor;  // 自定义NaN寄存器
        AscendC::MicroAPI::Duplicate(nanRegTensor, nanCustomZation);  // 初始化为0x7F81
        AscendC::MicroAPI::MaskReg invalidDataMask;  // 指数溢出掩码 (maxExp <= emax)
        AscendC::MicroAPI::MaskReg specialDataMask;  // 特殊指数掩码 (sharedExp == scaleBias)
        AscendC::MicroAPI::RegTensor<uint16_t> specialExpRegTensor;  // 特殊指数阈值寄存器
        AscendC::MicroAPI::Duplicate(specialExpRegTensor, specailExpThreshold);  // 初始化为0x0040

        // ==================== 循环处理：每轮处理128个scale ====================
        for (uint16_t i = 0; i < loopNumScale; i++) {
            // Step 1: 更新操作掩码，处理尾块时屏蔽无效元素
            preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(totalScaleInUB);

            // Step 2: 加载maxExp - 从UB读取128个最大指数值，POST_MODE_UPDATE自动更新指针
            AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(vdMaxExp,
                maxExpAddr, onceNum);

            // Step 3: NaN/Inf检测 - 判断maxExp是否为BF16最大值(0x7F80)，用于后续特殊值处理
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);

            // Step 4: 零值检测 - 判断maxExp是否为0，用于后续零值scale处理
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);

            // Step 5: 指数溢出检测 - 判断maxExp是否小于等于emax，用于饱和截断
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

            // Step 6: 饱和截断 - 当maxExp > emax时，使用emax替换vdMaxExp，防止量化溢出
            AscendC::MicroAPI::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

            // Step 7: 计算sharedExp - sharedExp = maxExp - emax（负值表示需要放大）
            AscendC::MicroAPI::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);

            // Step 8: 构造E8M0 scale - 右移7位得到E8M0格式的指数值
            // BF16指数位于Bit8-14，右移7位后得到8bit纯指数格式
            AscendC::MicroAPI::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);

            // Step 9: NaN特殊值填充 - 当maxExp为NaN时，scaleValue填充FP8 NaN编码(0x00FF)
            AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);

            // Step 10: 零值特殊值填充 - 当maxExp为0时，scaleValue填充0
            AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            // Step 11: 写出mxScale - E8M0格式写入输出队列，DIST_PACK_B16打包写入64个值
            AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(mxScaleLocalAddr, scaleValue, onceNumMxScale, preMaskScale);

            // Step 12: 特殊指数检测 - 判断sharedExp是否等于BF16_EXP_BIAS，用于精度边界处理
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);

            // Step 13: 计算halfScale - halfScale = BF16_EXP_BIAS - sharedExp（转为BF16格式）
            // 结果直接是BF16格式的scale值，可用于量化乘法
            AscendC::MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMaskScale);

            // Step 14: NaN特殊值填充 - 当maxExp为NaN时，halfScale填充自定义NaN(0x7F81)
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);

            // Step 15: 零值特殊值填充 - 当maxExp为0时，halfScale填充0
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);

            // Step 16: 特殊指数边界处理 - 当sharedExp等于BF16_EXP_BIAS时，替换为SPECIAL_EXP_THRESHOLD
            // 防止halfScale为0导致的精度边界问题
            AscendC::MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            // Step 17: 写出halfScale - BF16格式写入UB，供后续ComputeDataF8MoE量化乘法使用
            AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(halfScaleLocalAddr,
                halfScale, onceNum, preMaskScale);
        }
    }
}

/**
 * @brief 计算每32个BF16元素的最大指数值（MX FP8量化第一步）
 *
 * @param srcAddr       输入：SwiGLU计算结果的UB地址（BF16格式）
 * @param maxExpAddr    输出：最大指数值的UB地址（uint16_t，每32个BF16对应1个maxExp）
 * @param dim0OnceSize  一次处理的行数
 * @param dim1OnceSize  一次处理的列数（原始大小）
 * @param alignDim1Size 对齐后的列数
 *
 * @功能说明:
 *   本函数是MX FP8量化流程的第一步，按照MX规范每32个元素共享一个scale，
 *   因此需要提取每个32元素块的最大指数值作为后续scale计算的输入。
 *
 * @算法流程:
 *   1. 交错加载：使用DIST_DINTLV_B16模式将256个BF16交替加载到vdExp0/vdExp1
 *   2. 提取指数：BF16格式 |Sign(1)|Exp(8)|Mant(7)|，通过And操作提取Bit8-14
 *   3. 组内比较：逐元素比较vdExpExtract0和vdExpExtract1，得到当前最大指数
 *   4. 块内归约：ReduceMaxWithDataBlock在每个32元素块内归约，256个->8个maxExp
 *   5. 非对齐写入：将8个maxExp写入输出缓冲区，自动处理地址对齐问题
 *
 * @关键技术点:
 *   - 交错加载(DIST_DINTLV_B16)：提高加载效率，充分利用向量寄存器带宽
 *   - 指数掩码0x7F80：BF16指数位位于Bit8-14，需要精确提取
 *   - ReduceMaxWithDataBlock：MX规范核心操作，按数据块(32元素)归约而非全向量归约
 *   - 非对齐写入：scale数据可能不对齐，需要UnalignReg记录偏移并最终刷新缓冲
 *
 * @数据流:
 *   输入: 256个BF16 SwiGLU结果
 *   输出: 8个maxExp (uint16_t)，每个代表32个元素的最大指数
 */
template <typename U>
__aicore__ inline void SwigluMxQuantLastLast<U>::ComputeVfMaxExpVf(__local_mem__ T *srcAddr,
    __local_mem__ uint16_t *maxExpAddr, int64_t dim0OnceSize, int64_t dim1OnceSize, int64_t alignDim1Size)
{
    // ==================== 参数初始化 ====================
    uint32_t totalCountInUB = dim0OnceSize * alignDim1Size;  // UB中总元素数
    uint16_t loopNum = CeilDivision(totalCountInUB, QUANT_ONCE_NUM);  // 循环次数 = ceil(总数/256)
    uint16_t maxExpbf16 = MAX_EXP_FOR_BF16;  // BF16指数掩码 = 0x7F80 (提取Bit8-14)
    int64_t onceNum = QUANT_ONCE_NUM;  // 单次处理256个BF16元素
    int64_t scaleNum = SCALE_ONCE_NUM;  // 每次输出8个scale (256÷32=8，MX规范：每32元素共享1个scale)

    __VEC_SCOPE__
    {
        // ==================== 寄存器声明 ====================
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;  // 向量寄存器：存放BF16数据（偶数索引元素）
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;  // 向量寄存器：存放BF16数据（奇数索引元素）
        AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract0;  // vdExp0的指数位提取结果
        AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract1;  // vdExp1的指数位提取结果
        AscendC::MicroAPI::RegTensor<uint16_t> expMaskBF16;  // 指数掩码寄存器
        AscendC::MicroAPI::Duplicate(expMaskBF16, maxExpbf16);  // 初始化为0x7F80
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;  // 存放每组的最大指数（ReduceMax后）
        AscendC::MicroAPI::MaskReg scaleMask1;  // 操作掩码（用于向量操作的有效元素控制）
        AscendC::MicroAPI::MaskReg scaleMask2;  // 操作掩码（备用）
        AscendC::MicroAPI::UnalignReg u1;  // 非对齐地址寄存器（用于非对齐写入时的偏移记录）

        // ==================== 循环处理：每轮处理256个BF16 ====================
        for (uint16_t i = 0; i < loopNum; i++) {
            // 更新掩码：处理尾块时屏蔽无效元素，确保只处理剩余有效元素
            scaleMask1 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB);
            scaleMask2 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB);

            // Step 1: 交错加载256个BF16到两个寄存器
            // DIST_DINTLV_B16: 反交错模式，数据交替分发到vdExp0/vdExp1
            // POST_MODE_UPDATE: 加载后自动更新srcAddr指针，指向下一批数据
            AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, onceNum);

            // Step 2: 提取指数位 - BF16格式: |Sign(1)|Exp(8)|Mantissa(7)|
            // 通过And操作提取纯指数位(Bit8-14)，强转为uint16_t视图进行位操作
            AscendC::MicroAPI::And(vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t> &)vdExp0, expMaskBF16,
                scaleMask1);
            AscendC::MicroAPI::And(vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t> &)vdExp1, expMaskBF16,
                scaleMask1);

            // Step 3: 组内求最大 - 逐元素比较两个寄存器的指数值
            AscendC::MicroAPI::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);

            // Step 4: 跨元素块ReduceMax - MX FP8核心操作
            // 在每个数据块(32元素)内归约求最大指数，256元素 -> 8个maxExp
            AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);

            // Step 5: 非对齐写入 - 将8个maxExp写入输出地址
            // u1记录写入偏移，scaleNum=8指定写入元素数
            AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(maxExpAddr,
                vdMaxExp, u1, scaleNum);
        }

        // 循环结束后刷新非对齐写缓冲，确保所有数据已写入内存
        AscendC::MicroAPI::DataCopyUnAlignPost(maxExpAddr, u1, 0);
    }
}

template <typename U>
__aicore__ inline void SwigluMxQuantLastLast<U>::ComputeVfSwigluV1(__local_mem__ T *x1UbAddr,
    __local_mem__ T *x2UbAddr, __local_mem__ T *swigluUbAddr, int64_t dim0OnceSize, int64_t dim1OnceSize,
    int64_t dim1AlignSize, bool isTailDim1)
{
    // ==================== SwiGLU公式 (activateLeft=false) ====================
    // 由于activateLeft=false, 右半部分被激活:
    //   x1 = 右半部分 (待激活), x2 = 左半部分 (gate, 不激活)
    //   Swish(x1) = x1 / (1 + exp(-x1)) = x1 * sigmoid(x1)
    //   output    = Swish(x1) * x2
    // 
    // 计算步骤:
    //   1. negReg   = -x1
    //   2. expReg   = exp(-x1)
    //   3. addsReg  = 1 + exp(-x1)
    //   4. sigmoid  = x1 / (1 + exp(-x1))
    //   5. output   = sigmoid * x2
    //
    // 精度说明: 全程使用FP32计算 (BF16专数只有7位, Exp/Div精度敏感操作需要高精度)
    // =============================================================================

    // ==================== 循环切分计算 ====================
    // 向量寄存器容量: vfLenFp32_ = 64 (一次处理64个FP32)
    
    uint16_t dim0VfTimes = dim0OnceSize;                   // 行循环次数 = 本次处理的行数
    uint16_t dim1VfTimes = dim1OnceSize / vfLenFp32_;      // 列主循环次数 (每次64个)
    uint32_t dim1Tail = dim1OnceSize % vfLenFp32_;         // 列尾块元素数 (不足64的剩余)
    
    // 尾块和Padding参数
    uint16_t dim1TailTimes = 0;    // 尾块循环次数 (0或1)
    uint16_t dim1Tail2 = 0;        // Padding循环次数 (0或1, 当padNum>64时为1)
    uint32_t mask1Num = 0;         // 尾块mask数量 = dim1Tail
    uint32_t mask2Num = 0;         // 尾块输出mask数量
    uint32_t mask3Num = 0;         // Padding mask数量
    
    uint32_t alignDim1In = dim1OnceSize;    // 输入对齐宽度
    uint32_t alignDim1Out = dim1AlignSize;  // 输出对齐宽度 (≥dim1OnceSize, scale计算需要32对齐)
    
    // 尾块地址 (指向剩余元素的起始位置)
    auto x1UbAddr1 = x1UbAddr;
    auto x2UbAddr1 = x2UbAddr;
    auto swigluUbAddr1 = swigluUbAddr;
    auto swigluUbAddr2 = swigluUbAddr;      // Padding地址
    T numZero = 0;
    
    // ==================== 尾块预处理 (仅isTailDim1=true时执行) ====================
    if (isTailDim1 && dim1Tail > 0) {
        mask1Num = dim1Tail;                   // 尾块实际元素数
        dim1TailTimes = 1;                     // 尾块循环1次
        
        // 输入地址对齐 (UB访问需要32个BF16对齐)
        alignDim1In = ((dim1OnceSize + oneBlockNum_ - 1) / oneBlockNum_) * oneBlockNum_;
        
        // 计算需要填充的零的数量 (scale计算需要32对齐)
        // 例: dim1OnceSize=200 → alignDim1Out=224 → padNum=224-192=32
        uint32_t padNum = alignDim1Out - dim1VfTimes * vfLenFp32_;
        
        if (padNum <= vfLenFp32_) {
            // Padding数量≤64, 尾块输出时带上padding
            mask2Num = padNum;
        } else {
            // Padding数量>64, 需要单独的padding循环
            dim1Tail2 = 1;
            mask2Num = vfLenFp32_;
            mask3Num = padNum - vfLenFp32_;
        }
        
        // 尾块地址偏移 (跳过主循环处理的元素)
        int32_t offsetAlgin = dim1VfTimes * vfLenFp32_;  // 主循环处理的总元素数
        x1UbAddr1 = x1UbAddr + offsetAlgin;              // 尾块x1起始地址
        x2UbAddr1 = x2UbAddr + offsetAlgin;              // 尾块x2起始地址
        swigluUbAddr1 = swigluUbAddr + offsetAlgin;      // 尾块输出地址
        swigluUbAddr2 = swigluUbAddr + offsetAlgin + dim1TailTimes * vfLenFp32_;  // Padding地址
    }
    
    // SwiGLU计算的常量
    float scalarOne = 1.0f;
    float negScalarOne = -1.0f;
    
    // ==================== __VEC_SCOPE__: 向量计算作用域 ====================
    // 使用向量寄存器进行批量计算, 每条指令一次处理多个元素 (如64个FP32)
    // =======================================================================
    __VEC_SCOPE__
    {
        // ==================== 向量寄存器声明 ====================
        AscendC::MicroAPI::RegTensor<T> vregX1;       // x1向量寄存器 (BF16)
        AscendC::MicroAPI::RegTensor<T> vregX2;       // x2向量寄存器 (BF16, gate)
        AscendC::MicroAPI::RegTensor<float> vregX1F;  // x1的FP32版本 (精度提升后)
        AscendC::MicroAPI::RegTensor<float> vregX2F;  // x2的FP32版本
        AscendC::MicroAPI::RegTensor<float> negReg;   // -x1
        AscendC::MicroAPI::RegTensor<float> expReg;   // exp(-x1)
        AscendC::MicroAPI::RegTensor<float> addsReg;  // 1 + exp(-x1)
        AscendC::MicroAPI::RegTensor<float> sigmoidReg; // x1 / (1 + exp(-x1)) = Swish(x1)
        AscendC::MicroAPI::RegTensor<float> outFReg;  // Swish(x1) * x2 (FP32结果)
        AscendC::MicroAPI::RegTensor<T> outTReg;      // 最终输出 (BF16)
        
        // ==================== Mask寄存器 (控制哪些元素参与计算) ====================
        // Mask机制: 向量寄存器有64个位置, mask控制哪些位置激活
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();   // 全部64个激活
        AscendC::MicroAPI::MaskReg mask1 = AscendC::MicroAPI::UpdateMask<float>(mask1Num);  // 只激活前mask1Num个 (尾块)
        AscendC::MicroAPI::MaskReg mask2 = AscendC::MicroAPI::UpdateMask<float>(mask2Num);  // 尾块输出mask
        AscendC::MicroAPI::MaskReg mask3 = AscendC::MicroAPI::UpdateMask<T>(mask3Num);      // Padding mask
        
        // ==================== 循环1: 行循环 ====================
        // 遍历本次要处理的每一行数据
        // 例: dim0OnceSize=4 → dim0VfTimes=4 → 循环4次, 每次处理1行
        for (uint16_t dim0vfLoopIdx = 0; dim0vfLoopIdx < dim0VfTimes; dim0vfLoopIdx++) {
            
            // ==================== 循环2: 列主循环 ====================
            // 遍历每行的列块, 每次处理64个FP32 (一个向量寄存器的完整容量)
            // 例: dim1OnceSize=256 → dim1VfTimes=256/64=4 → 循环4次
            //     每次处理: 列0-63, 列64-127, 列128-191, 列192-255
            for (uint16_t dim1vfLoopIdx = 0; dim1vfLoopIdx < dim1VfTimes; dim1vfLoopIdx++) {
                // 地址计算: offset = dim0vfLoopIdx × alignDim1In + dim1vfLoopIdx × 64
                AscendC::MicroAPI::AddrReg srcIdxOffset =
                    AscendC::MicroAPI::CreateAddrReg<T>(dim0vfLoopIdx, alignDim1In, dim1vfLoopIdx, 64);
                
                // Step 1-2: 加载x1(右半)和x2(左半)到向量寄存器
                AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vregX1, x1UbAddr, srcIdxOffset);
                AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vregX2, x2UbAddr, srcIdxOffset);
                
                // Step 3: BF16 → FP32 (精度提升, Exp/Div操作需要高精度)
                AscendC::MicroAPI::Cast<float, T, CAST_BF16_FP16_TO_FP32>(vregX1F, vregX1, mask);
                AscendC::MicroAPI::Cast<float, T, CAST_BF16_FP16_TO_FP32>(vregX2F, vregX2, mask);
                
                // Step 4: negReg = -x1
                AscendC::MicroAPI::Muls(negReg, vregX1F, negScalarOne, mask);
                
                // Step 5: expReg = exp(-x1)
                AscendC::MicroAPI::Exp(expReg, negReg, mask);
                
                // Step 6: addsReg = 1 + exp(-x1)
                AscendC::MicroAPI::Adds(addsReg, expReg, scalarOne, mask);
                
                // Step 7: sigmoidReg = x1 / (1 + exp(-x1)) = Swish(x1)
                AscendC::MicroAPI::Div(sigmoidReg, vregX1F, addsReg, mask);
                
                // Step 8: outFReg = Swish(x1) * x2 (门控乘法)
                AscendC::MicroAPI::Mul(outFReg, sigmoidReg, vregX2F, mask);
                
                // Step 9: FP32 → BF16 (精度回降, 输出格式要求)
                AscendC::MicroAPI::Cast<T, float, CAST_FP32_TO_FP16_BF16>(outTReg, outFReg, mask);
                
                // Step 10: 存储SwiGLU结果到UB
                AscendC::MicroAPI::AddrReg outOffset =
                    AscendC::MicroAPI::CreateAddrReg<T>(dim0vfLoopIdx, alignDim1Out, dim1vfLoopIdx, 64);
                DataCopy<T, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(swigluUbAddr, outTReg, outOffset, mask);
            }
            
            // 尾块地址准备 (用于后续循环3和循环4)
            AscendC::MicroAPI::AddrReg srcIdxOffset1 = AscendC::MicroAPI::CreateAddrReg<T>(dim0vfLoopIdx, alignDim1In);
            AscendC::MicroAPI::AddrReg outOffset1 = AscendC::MicroAPI::CreateAddrReg<T>(dim0vfLoopIdx, alignDim1Out);
            
            // ==================== 循环3: 列尾块循环 ====================
            // 处理列数不是64整数倍时的剩余元素
            // 条件: isTailDim1 && dim1Tail > 0
            // 例: dim1OnceSize=200 → 主循环处理192个 → 尾块有8个剩余
            //     dim1TailTimes=1 → 循环1次
            //     mask1激活前8个位置, 只计算8个元素
            for (uint16_t aa = 0; aa < dim1TailTimes; aa++) {
                // 加载尾块数据 (从主循环结束位置开始)
                AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vregX1, x1UbAddr1, srcIdxOffset1);
                AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vregX2, x2UbAddr1, srcIdxOffset1);
                
                // SwiGLU计算 (使用mask1, 只处理实际剩余元素)
                AscendC::MicroAPI::Cast<float, T, CAST_BF16_FP16_TO_FP32>(vregX1F, vregX1, mask1);
                AscendC::MicroAPI::Cast<float, T, CAST_BF16_FP16_TO_FP32>(vregX2F, vregX2, mask1);
                AscendC::MicroAPI::Muls(negReg, vregX1F, negScalarOne, mask1);
                AscendC::MicroAPI::Exp(expReg, negReg, mask1);
                AscendC::MicroAPI::Adds(addsReg, expReg, scalarOne, mask1);
                AscendC::MicroAPI::Div(sigmoidReg, vregX1F, addsReg, mask1);
                AscendC::MicroAPI::Mul(outFReg, sigmoidReg, vregX2F, mask1);
                AscendC::MicroAPI::Cast<T, float, CAST_FP32_TO_FP16_BF16>(outTReg, outFReg, mask1);
                
                // 存储尾块结果 (使用mask2, 包含padding区域)
                DataCopy<T, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(swigluUbAddr1, outTReg, outOffset1, mask2);
            }
            
            // ==================== 循环4: Padding填充循环 ====================
            // 填充0到对齐区域, 满足scale计算需要的32对齐
            // 条件: padNum > vfLenFp32_ (64)
            // 例: dim1OnceSize=200 → alignDim1Out=224 → padNum=32 (≤64, 不执行此循环)
            // 例: dim1OnceSize=150 → alignDim1Out=192 → padNum=192-128=64 (刚好等于64, 不执行)
            // 只有当padNum>64时才需要单独填充
            for (uint16_t cc = 0; cc < dim1Tail2; cc++) {
                // 用0填充padding区域
                Duplicate<T>(vregX1, numZero);
                DataCopy<T>(swigluUbAddr2, vregX1, outOffset1, mask3);
            }
        }
    }
}

template <typename U>
__aicore__ inline void SwigluMxQuantLastLast<U>::CopyIn(int64_t dim0LoopIdx,
    int64_t dim1LoopIdx, int64_t dim0OnceSize, int64_t dim1OnceSize)
{
    LocalTensor<T> xlocal = inQuex_.AllocTensor<T>();
    DataCopyExtParams copyInParam = { 0, 0, 0, 0, 0 };
    DataCopyPadExtParams<T> copyPadParams = { false, 0, 0, 0 };
    copyInParam.blockCount = dim0OnceSize;
    copyInParam.blockLen = dim1OnceSize * sizeof(T);
    int64_t offset = (blockOffset_ + dim0LoopIdx * factorDim0Size_) * dim1Size_ + dim1LoopIdx * factorDim1Size_ * QUANT_ONCE_NUM;
    copyInParam.srcStride = (dim1Size_ - dim1OnceSize) * sizeof(T);
    DataCopyPad(xlocal, xGm_[offset], copyInParam, copyPadParams);
    DataCopyPad(xlocal[factorDim0Size_ * factorDim1Size_ * QUANT_ONCE_NUM], xGm_[offset + halfInput_], copyInParam,
        copyPadParams);
    inQuex_.EnQue(xlocal);
}

template <typename U>
__aicore__ inline void SwigluMxQuantLastLast<U>::CopyOut(int64_t dim0LoopIdx,
    int64_t dim1LoopIdx, int64_t dim0OnceSize, int64_t dim1OnceSize, int64_t dim1OnceSizeAlgin)
{
    LocalTensor<uint8_t> mxScaleLocal = outQueScale_.DeQue<uint8_t>();
    LocalTensor<uint8_t> outLocal = outQuey_.DeQue<uint8_t>();
    DataCopyExtParams copyOutParamData = { 0, 0, 0, 0, 0 };
    copyOutParamData.blockCount = dim0OnceSize;
    int64_t offset = 0;
    copyOutParamData.blockLen = dim1OnceSize;
    copyOutParamData.srcStride = (dim1OnceSizeAlgin - copyOutParamData.blockLen) / oneBlockUb_;
    copyOutParamData.dstStride = halfInput_ - copyOutParamData.blockLen;
    offset = (blockOffset_ + dim0LoopIdx * factorDim0Size_) * halfInput_ + dim1LoopIdx * factorDim1Size_ * QUANT_ONCE_NUM;
    DataCopyPad(yGm_[offset], outLocal, copyOutParamData);

    DataCopyExtParams copyOutParamScale = { 0, 0, 0, 0, 0 };
    uint32_t usedFactorDim1 = dim1OnceSizeAlgin / oneBlockUb_;
    copyOutParamScale.blockCount = dim0OnceSize;
    copyOutParamScale.blockLen = usedFactorDim1;
    copyOutParamScale.srcStride = 0;
    copyOutParamScale.dstStride = outputScaleRowBytes_ - copyOutParamScale.blockLen;
    int64_t offsetScale =
        (blockOffset_ + dim0LoopIdx * factorDim0Size_) * outputScaleRowBytes_ + dim1LoopIdx * factorDim1Size_ * SCALE_ONCE_NUM;
    DataCopyPad<uint8_t, PaddingMode::Compact>(scaleGm_[offsetScale], mxScaleLocal, copyOutParamScale);
    outQuey_.FreeTensor(outLocal);
    outQueScale_.FreeTensor(mxScaleLocal);
}

} // namespace SwigluMxQuant
#endif // SWIGLU_MX_QUANT_LAST_LAST_H