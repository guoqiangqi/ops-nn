/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file conv_rot_quant.h
 * \brief Unified kernel implementation for ConvRotQuant operator (AIC + AIV 1C2V mode)
 */
#ifndef CONV_ROT_QUANT_H
#define CONV_ROT_QUANT_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "kernel_tiling/kernel_tiling.h"

namespace ConvRotQuantOpt {
using namespace AscendC;
using namespace matmul;

// 常量定义
// constexpr int64_t BASE_M = 128;
// constexpr uint32_t VEC_BASE_M = 64;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t MAX_VALUE_NUM = 8;

// 同步模式标志（用于AIC到AIV的通知）
constexpr uint32_t SYNC_MODE = 0x2;
constexpr uint32_t SYNC_C2V_0 = 0x1;

// 量化相关常量
constexpr float DYNAMIC_QUANT_INT8_SYM_SCALE = 127.0;
constexpr float DYNAMIC_QUANT_INT4_SYM_SCALE = 7.0;
constexpr static int32_t DIMENSION_2 = 2;
constexpr static int32_t CONST_SCALE_ELEMENTS = 8;
constexpr static int32_t SCALE_BUFFER_SIZE = 192;
constexpr static int32_t ALIGN_FACTOR_32 = 32;
constexpr static int32_t UB_RESERVED_SIZE = 1024;
constexpr static int32_t STRIDE_8 = 8;
constexpr static int32_t BLOCK_SIZE_64 = 64;

// Matmul类型定义
using aType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using bType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using cType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using MatmulImplType = matmul::MatmulImpl<aType, bType, cType>;

struct InitParams {
    GM_ADDR x;
    GM_ADDR rot;
    GM_ADDR y;
    GM_ADDR scale;
    GM_ADDR workspace;
    TPipe *pipe;
    ConvRotQuantTilingData *tilingData;
};

template <typename xDtype, typename yDtype>
class ConvRotQuant {
public:
    __aicore__ inline ConvRotQuant(MatmulImplType &mm) : mm_(mm) {}

    __aicore__ inline void Init(const InitParams &params);
    __aicore__ inline void Process();

private:
    // AIC核相关方法
    __aicore__ inline void AicProcess();
    __aicore__ inline void CubeProcessRows(int32_t mStart, int32_t mSize);

    // AIV核相关方法
    __aicore__ inline void AivProcess();
    __aicore__ inline void Compute_V0(uint32_t ubRows, uint32_t ubNums, uint32_t srcShape1[DIMENSION_2], uint32_t dstShape1[DIMENSION_2]);
    __aicore__ inline void CopyOut_V0(uint32_t idx, uint32_t ubRows, uint32_t ubNums, event_t event_mte3_v);
    __aicore__ inline void ReduceMaxInplace(const LocalTensor<float>& src_local, uint32_t count);
    __aicore__ inline void ParseTilingData(const ConvRotQuantTilingData* __restrict tilingData);
    __aicore__ inline void ComputeReduceMax(uint32_t ubRows);
    __aicore__ inline void CopyIn_V0(GlobalTensor<xDtype> srcGm, DataCopyExtParams& copyInParams, DataCopyPadExtParams<xDtype>& padParams,
                            uint32_t ubRows, uint32_t ubNums);

    // GM地址
    GlobalTensor<xDtype> xGm_;
    GlobalTensor<xDtype> rotGm_;
    GlobalTensor<yDtype> yGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<xDtype> workspaceGm_;

    // AIC核成员变量
    MatmulImplType &mm_;

    // AIV核成员变量
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> scaleQueue;
    TBuf<QuePosition::VECCALC> bufQueue;
    LocalTensor<float> constScale, constInvScale;
    LocalTensor<float> castTmp, absTmp, scaleTmp, quantScaleTmp, brcbQuantScaleTmp;
    LocalTensor<yDtype> outLocal;
    LocalTensor<xDtype> inLocal;
    LocalTensor<float> scaleLocal;
    TPipe *pipe_;

    // Tiling数据
    ConvRotQuantTilingData tilingData_;

    // 公共参数
    int32_t M_;
    int32_t N_;
    int32_t K_;
    int32_t numBlocks_;
    int32_t virtualM_;
    int32_t totalBaseMBlocks_;
    int8_t dstType_;
    int64_t BASE_M;

    // AIC核参数
    int32_t aicCoreNum_;
    int32_t aivCoreNum_;
    int32_t rowsPerCore_;
    int32_t kSplitSize_;
    int32_t kSplitCount_;

    // AIV核参数
    uint32_t vecbaseM_;
    uint32_t vecloopM_;
    uint32_t loopM_;
    uint32_t headCoreNum_;
    uint32_t rowPerHeadCore_;
    uint32_t rowPerTailCore_;
    uint32_t loopPerHeadCore_;
    uint32_t loopPerTailCore_;
    uint32_t ubSize_;
    uint32_t nN_;
    uint32_t singleLoopRows = 0; // 每次ub最多载入的行数
    uint32_t singleLoopEle = 0;
    uint32_t startRow = 0;       // 当前核开始处理的行数
    uint32_t totalRows = 0;      // 当前核计算的总行数
    uint32_t totalRow_;
    uint32_t loopTimes;
    uint32_t sizeFloat;
    uint32_t sizeHalfLen;
    uint32_t outAlignLen;

    // 运行时变量
    uint32_t coreIdx_;
    uint32_t blockIdx;
};

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::ParseTilingData(const ConvRotQuantTilingData* __restrict tilingData)
{
    // printf("------------------ParseTilingDatazzz------------------\n");
    tilingData_ = *tilingData;

    M_ = tilingData_.M;
    N_ = tilingData_.N;
    K_ = tilingData_.K;
    
    // loopM_ = tilingData_.loopM;
    totalBaseMBlocks_ = tilingData_.totalBaseMBlocks;
    dstType_ = tilingData_.dstType;
    BASE_M = tilingData_.BASE_M;

    aicCoreNum_ = tilingData_.aicCoreNum;
    aivCoreNum_ = tilingData_.aivCoreNum;
    rowsPerCore_ = tilingData_.rowsPerCore;
    numBlocks_ = tilingData_.numBlocks;
    virtualM_ = tilingData_.virtualM;
    kSplitSize_ = tilingData_.kSplitSize;
    kSplitCount_ = tilingData_.kSplitCount;

    vecbaseM_ = tilingData_.vecbaseM;
    vecloopM_ = tilingData_.vecloopM;
    headCoreNum_ = tilingData_.headCoreNum;
    rowPerHeadCore_ = tilingData_.rowPerHeadCore;
    rowPerTailCore_ = tilingData_.rowPerTailCore;
    loopPerHeadCore_ = tilingData_.loopPerHeadCore;
    loopPerTailCore_ = tilingData_.loopPerTailCore;
    singleLoopRows = tilingData->multiRowNumHeadCore;
    ubSize_ = tilingData_.ubSize;
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::Init(const InitParams &params)
{
    // printf("------------------Initzzz------------------\n");
    ParseTilingData(params.tilingData);

    pipe_ = params.pipe;
    coreIdx_ = GetBlockIdx();

    nN_ = static_cast<uint32_t>(N_);
    
    if (coreIdx_ < headCoreNum_) {
        totalRows = rowPerHeadCore_;
        startRow = coreIdx_ * rowPerHeadCore_;
    } else {
        totalRows = rowPerTailCore_ - 1;
        startRow = coreIdx_ * totalRows + headCoreNum_;
    }
    singleLoopEle = singleLoopRows * nN_;
    loopM_ = CeilDiv(totalRows, singleLoopRows);

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ xDtype *>(params.x));
    rotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ xDtype *>(params.rot));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ yDtype *>(params.y));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.scale), startRow);
    workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ xDtype *>(params.workspace));

    if ASCEND_IS_AIC {
        // printf("------------------InitAIC------------------\n");
        // AIC核初始化matmul
        // 注意: TensorA, TensorB, TensorC需要在CubeProcessRows中动态设置
    }

    if ASCEND_IS_AIV {
        // AIV核初始化量化队列和缓冲区
        // 在1C2V模式下，AIC核和AIV核共享tiling设置的block索引空间
        // AIC核：coreIdx_ = GetBlockIdx()，范围0-23
        // AIV核：coreIdx_ = GetBlockIdx()，范围0-47（全局索引）

        // 计算当前AIV核处理的行范围
        // printf("------------------InitAIV------------------\n");


        sizeHalfLen = (nN_ + 15) / 16 * 16;
        sizeFloat = (nN_ + 7) / 8 * 8;
        if constexpr (IsSameType<yDtype, int4b_t>::value) {
            outAlignLen = (nN_ + 63) / 64 * 64;
        } else {
            outAlignLen = (nN_ + 31) / 32 * 32;
        }
        // printf("Ly debug, vecbaseM_:%d, outAlignLen:%d, sizeFloat:%d, dstType_:%d", vecbaseM_, outAlignLen, sizeFloat, dstType_);

        // 初始化队列和缓冲区
        // AIV核从workspace读取float数据，所以inQueue使用float类型
        pipe_->InitBuffer(inQueue, BUFFER_NUM, vecbaseM_ * sizeHalfLen * sizeof(xDtype));
        pipe_->InitBuffer(outQueue, BUFFER_NUM, vecbaseM_ * outAlignLen * sizeof(yDtype) * 2);
        // scaleQueue: 每行一个scale，大小为vecbaseM_
        pipe_->InitBuffer(scaleQueue, BUFFER_NUM, vecbaseM_ * sizeof(float));
        pipe_->InitBuffer(bufQueue, ubSize_ - UB_RESERVED_SIZE);
        LocalTensor<uint8_t> tmp = bufQueue.Get<uint8_t>();
        uint32_t offsetBytes = 0;

        uint32_t singleLoopEleAlign = CeilAlign(singleLoopEle, ALIGN_FACTOR_32);
        uint32_t rowLenAlign = CeilAlign(nN_, ALIGN_FACTOR_32);
        inLocal = tmp.ReinterpretCast<xDtype>();
        offsetBytes += singleLoopEleAlign * sizeof(xDtype);

        castTmp = tmp[offsetBytes].ReinterpretCast<float>();
        offsetBytes += singleLoopEleAlign * sizeof(float);
        absTmp = tmp[offsetBytes].ReinterpretCast<float>();
        offsetBytes += singleLoopEleAlign * sizeof(float);

        outLocal = tmp[offsetBytes].ReinterpretCast<yDtype>();
        offsetBytes += singleLoopEleAlign * sizeof(yDtype);
        scaleLocal = tmp[offsetBytes].ReinterpretCast<float>();
        offsetBytes += SCALE_BUFFER_SIZE * sizeof(float);
        scaleTmp = tmp[offsetBytes].ReinterpretCast<float>();
        offsetBytes += SCALE_BUFFER_SIZE * sizeof(float);
        quantScaleTmp = tmp[offsetBytes].ReinterpretCast<float>();
        offsetBytes += SCALE_BUFFER_SIZE * sizeof(float);

        constScale = tmp[offsetBytes].ReinterpretCast<float>();
        offsetBytes += CONST_SCALE_ELEMENTS * sizeof(float);
        constInvScale = tmp[offsetBytes].ReinterpretCast<float>();
        // printf("------------------InitAIV------------------\n");

        if constexpr (IsSameType<yDtype, int4b_t>::value) {
            Duplicate<float>(constScale, DYNAMIC_QUANT_INT4_SYM_SCALE, CONST_SCALE_ELEMENTS);
            Duplicate<float>(constInvScale, float(1) / DYNAMIC_QUANT_INT4_SYM_SCALE, CONST_SCALE_ELEMENTS);
        } else {
            Duplicate<float>(constScale, DYNAMIC_QUANT_INT8_SYM_SCALE, CONST_SCALE_ELEMENTS);
            Duplicate<float>(constInvScale, float(1) / DYNAMIC_QUANT_INT8_SYM_SCALE, CONST_SCALE_ELEMENTS);
        }
    }

    SyncAll();
}

// ==================== AIC核实现 ====================

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::CubeProcessRows(int32_t mStart, int32_t mSize)
{
    if (mSize <= 0) return;

    uint64_t cubeOffset = static_cast<uint64_t>(mStart) * static_cast<uint64_t>(N_);

    uint64_t totalVirtualRows = mSize * numBlocks_;   //这个numBlocks就是小n
    mm_.SetOrgShape(totalVirtualRows, K_, K_);
    mm_.SetSingleShape(totalVirtualRows, K_, K_);
    mm_.SetTensorA(xGm_[cubeOffset]);
    mm_.SetTensorB(rotGm_[0]);
    mm_.IterateAll(workspaceGm_[cubeOffset], 0);
    mm_.End();
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::AicProcess()
{
    // printf("------------------AicProcesszzz------------------\n");
    // printf("Ly debug, aicCoreNum_:%d, coreIdx_:%d\n", aicCoreNum_, coreIdx_);
    if (coreIdx_ >= aicCoreNum_) {
        return;
    }
    for (int32_t i = 0; i < loopM_; i++) {
        int32_t blockStart = i * aicCoreNum_ * BASE_M + coreIdx_ * BASE_M;
        int32_t remainingRows = M_ - blockStart;
        int32_t currentBlockSize = (BASE_M < remainingRows) ? BASE_M : remainingRows;
        if (currentBlockSize > 0) {
            CubeProcessRows(blockStart, currentBlockSize);
        }
        // 通知AIV核当前块处理完成
        // printf("Ly debug, workspace:\n");
        // DumpTensor(workspaceGm_, 1, 1024);
        CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(SYNC_C2V_0);
    }
}

// ==================== AIV核实现 ====================

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::ReduceMaxInplace(const LocalTensor<float>& src_local, uint32_t count)
{
    // printf("------------------ReduceMaxInplacezzz------------------\n");
    uint64_t repsFp32 = count >> 6;
    uint64_t offsetsFp32 = repsFp32 << 6;
    uint64_t remsFp32 = count & 0x3f;

    if (likely(repsFp32 > 1)) {
        if (repsFp32 - 1 > 255) {
            Max(src_local, src_local[64], src_local, 64, 255, {1, 1, 1, 0, 8, 0});
            PipeBarrier<PIPE_V>();
            Max(src_local, src_local[64 * 255], src_local, 64, repsFp32 - 255 - 1, {1, 1, 1, 0, 8, 0});
        } else {
            Max(src_local, src_local[64], src_local, 64, repsFp32 - 1, {1, 1, 1, 0, 8, 0});
        }
        PipeBarrier<PIPE_V>();
    }
    if (unlikely(remsFp32 > 0) && unlikely(offsetsFp32 > 0)) {
        Max(src_local, src_local[offsetsFp32], src_local, remsFp32, 1, {1, 1, 1, 0, 8, 0});
        PipeBarrier<PIPE_V>();
    }
    uint32_t mask = repsFp32 > 0 ? 64 : count;
    WholeReduceMax(src_local, src_local, mask, 1, 8, 1, 8);
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::CopyIn_V0(GlobalTensor<xDtype> srcGm, DataCopyExtParams& copyInParams, DataCopyPadExtParams<xDtype>& padParams,
        uint32_t ubRows, uint32_t ubNums)
{
    DataCopyPad(inLocal, srcGm, copyInParams, padParams);

    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
    Cast(castTmp, inLocal, RoundMode::CAST_NONE, ubNums);
    PipeBarrier<PIPE_V>();
    event_t eventId1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId1);
    WaitFlag<HardEvent::V_MTE2>(eventId1);
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::Compute_V0(uint32_t ubRows, uint32_t ubNums, uint32_t srcShape1[DIMENSION_2], uint32_t dstShape1[DIMENSION_2])
{
    Abs(absTmp, castTmp, ubNums);
    PipeBarrier<PIPE_V>();
    ComputeReduceMax(ubRows);
    PipeBarrier<PIPE_V>();

    Div(quantScaleTmp, constScale, scaleTmp, BLOCK_SIZE_64, CeilDiv(ubRows, BLOCK_SIZE_64),
        {1, 0, 1, STRIDE_8, 0, STRIDE_8});
    PipeBarrier<PIPE_V>();

    BroadCast<float, DIMENSION_2, 1>(absTmp, quantScaleTmp, dstShape1, srcShape1);
    PipeBarrier<PIPE_V>();

    Mul(absTmp, castTmp, absTmp, ubNums);
    PipeBarrier<PIPE_V>();
    Cast(absTmp.ReinterpretCast<int16_t>(), absTmp, RoundMode::CAST_RINT, ubNums);
    PipeBarrier<PIPE_V>();
    Cast(absTmp.ReinterpretCast<half>(), absTmp.ReinterpretCast<int16_t>(), RoundMode::CAST_ROUND, ubNums);
    PipeBarrier<PIPE_V>();
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::CopyOut_V0(uint32_t idx, uint32_t ubRows, uint32_t ubNums, event_t event_mte3_v)
{
    if (idx != 0) {
        SetFlag<HardEvent::MTE3_V>(event_mte3_v);
        WaitFlag<HardEvent::MTE3_V>(event_mte3_v);
    }
    Mul(scaleLocal, scaleTmp, constInvScale, BLOCK_SIZE_64, CeilDiv(ubRows, BLOCK_SIZE_64),
        {1, 1, 0, STRIDE_8, STRIDE_8, 0});
    Cast(outLocal, absTmp.ReinterpretCast<half>(), RoundMode::CAST_TRUNC, ubNums);
    PipeBarrier<PIPE_V>();
    event_t event_v_mte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(event_v_mte3);
    WaitFlag<HardEvent::V_MTE3>(event_v_mte3);
    DataCopyParams outScaleParams{1, static_cast<uint16_t>(ubRows * sizeof(float)), 0, 0};
    DataCopyPad(scaleGm_[idx * singleLoopRows], scaleLocal, outScaleParams);

    DataCopyParams copyOutParams{1, static_cast<uint16_t>(ubNums * sizeof(yDtype)), 0, 0};
    if constexpr (IsSameType<yDtype, int4b_t>::value) {
        copyOutParams.blockLen = copyOutParams.blockLen >> 1;
    }
    DataCopyPad(yGm_[idx * singleLoopEle], outLocal, copyOutParams);
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::AivProcess()
{
    if (coreIdx_ >= aivCoreNum_) {
        return;
    }
    uint32_t loopCnt = CeilDiv(totalRows, singleLoopRows);
    uint32_t srcShape1[DIMENSION_2] = {singleLoopRows, 1};
    uint32_t dstShape1[DIMENSION_2] = {singleLoopRows, nN_};
    DataCopyExtParams copyInParams{1, 1, 0, 0, 0};
    DataCopyPadExtParams<xDtype> padParams{false, 0, 0, 0};
    event_t event_mte3_v = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    uint32_t ubRows = singleLoopRows;
    uint32_t ubNums = singleLoopEle;
    copyInParams.blockLen = singleLoopEle * sizeof(xDtype);
    for (uint32_t idx = 0; idx < loopM_; idx++) {
        CrossCoreWaitFlag(SYNC_C2V_0);
        if (idx == loopCnt - 1) {
            ubRows = totalRows - idx * singleLoopRows;
            ubNums = ubRows * nN_;
            srcShape1[0] = ubRows;
            dstShape1[0] = ubRows;
            copyInParams.blockLen = ubNums * sizeof(xDtype);
        }
        CopyIn_V0(workspaceGm_[idx * singleLoopEle], copyInParams, padParams, ubRows, ubNums);
        Compute_V0(ubRows, ubNums, srcShape1, dstShape1);
        CopyOut_V0(idx, ubRows, ubNums, event_mte3_v);
    }

}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::ComputeReduceMax(uint32_t ubRows)
{
    LocalTensor<float> calcTensor;
    BinaryRepeatParams repeatParams{1, 1, 1, 0, STRIDE_8, 0};

    for (uint32_t i = 0; i < ubRows; i++) {
        calcTensor = absTmp[i * nN_];
        uint32_t repeatTimes = nN_ / BLOCK_SIZE_64;
        uint32_t remainElements = nN_ % BLOCK_SIZE_64;

        if (remainElements > 0) {
            Max(calcTensor, calcTensor, calcTensor[repeatTimes * BLOCK_SIZE_64], remainElements, 1, repeatParams);
            PipeBarrier<PIPE_V>();
        }

        if (repeatTimes > 1) {
            Max(calcTensor, calcTensor[BLOCK_SIZE_64], calcTensor, BLOCK_SIZE_64, repeatTimes - 1, repeatParams);
            PipeBarrier<PIPE_V>();
        }
    }
    WholeReduceMax(scaleTmp, absTmp, BLOCK_SIZE_64, ubRows, 1, 1, nN_ / STRIDE_8, ReduceOrder::ORDER_ONLY_VALUE);
}
// ==================== 主入口 ====================

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::Process()
{
    // printf("------------------Processzzz------------------\n");
    if ASCEND_IS_AIC {
        AicProcess();
    }

    if ASCEND_IS_AIV {
        AivProcess();
    }
}

} // namespace ConvRotQuantOpt

#endif // CONV_ROT_QUANT_H