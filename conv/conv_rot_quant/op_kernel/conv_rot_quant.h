/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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
constexpr int64_t BASE_M = 128;
constexpr uint32_t VEC_BASE_M = 64;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t MAX_VALUE_NUM = 8;

// 同步模式标志（用于AIC到AIV的通知）
constexpr uint32_t SYNC_MODE = 0x2;
constexpr uint32_t SYNC_C2V_0 = 0x1;

// 量化相关常量
constexpr float DYNAMIC_QUANT_INT8_SYM_SCALE = 127.0;
constexpr float DYNAMIC_QUANT_INT4_SYM_SCALE = 7.0;

// Matmul类型定义
using aType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using bType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using cType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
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
    __aicore__ inline void CopyIn_V0(int32_t i, uint64_t rowOffset);
    __aicore__ inline void Compute_V0(int32_t loopi);
    __aicore__ inline void CopyOut_V0(int32_t i, uint64_t rowOffset);
    __aicore__ inline void ReduceMaxInplace(const LocalTensor<float>& src_local, uint32_t count);
    __aicore__ inline void ParseTilingData(const ConvRotQuantTilingData* __restrict tilingData);

    // 辅助方法
    __aicore__ inline uint32_t CalculateRowOffset(int32_t blockIter, uint32_t vecIndex);

    // GM地址
    GlobalTensor<xDtype> xGm_;
    GlobalTensor<xDtype> rotGm_;
    GlobalTensor<yDtype> yGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> workspaceGm_;

    // AIC核成员变量
    MatmulImplType &mm_;

    // AIV核成员变量
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> scaleQueue;
    TBuf<QuePosition::VECCALC> quantTemp, fp32_buf_, tempCastUb;
    LocalTensor<float> constScale, constInvScale;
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

    // AIC核参数
    int32_t aicCoreNum_;
    int32_t rowsPerCore_;
    int32_t kSplitSize_;
    int32_t kSplitCount_;

    // AIV核参数
    uint32_t vecbaseM_;
    uint32_t headCoreNum_;
    uint32_t rowPerHeadCore_;
    uint32_t rowPerTailCore_;
    uint32_t loopPerHeadCore_;
    uint32_t loopPerTailCore_;
    uint32_t ubSize_;
    uint32_t nN_;
    uint32_t rowLen_;
    uint32_t loopTimes;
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
    totalBaseMBlocks_ = tilingData_.totalBaseMBlocks;
    dstType_ = tilingData_.dstType;

    aicCoreNum_ = tilingData_.aicCoreNum;
    rowsPerCore_ = tilingData_.rowsPerCore;
    numBlocks_ = tilingData_.numBlocks;
    virtualM_ = tilingData_.virtualM;
    kSplitSize_ = tilingData_.kSplitSize;
    kSplitCount_ = tilingData_.kSplitCount;

    vecbaseM_ = tilingData_.vecbaseM;
    headCoreNum_ = tilingData_.headCoreNum;
    rowPerHeadCore_ = tilingData_.rowPerHeadCore;
    rowPerTailCore_ = tilingData_.rowPerTailCore;
    loopPerHeadCore_ = tilingData_.loopPerHeadCore;
    loopPerTailCore_ = tilingData_.loopPerTailCore;
    ubSize_ = tilingData_.ubSize;
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::Init(const InitParams &params)
{
    // printf("------------------Initzzz------------------\n");
    ParseTilingData(params.tilingData);

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ xDtype *>(params.x));
    rotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ xDtype *>(params.rot));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ yDtype *>(params.y));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.scale));
    workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.workspace));

    pipe_ = params.pipe;
    coreIdx_ = GetBlockIdx();

    nN_ = static_cast<uint32_t>(N_);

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
        if (coreIdx_ < headCoreNum_) {
            rowLen_ = rowPerHeadCore_ * nN_;
            loopTimes = loopPerHeadCore_;
        } else {
            rowLen_ = rowPerTailCore_ * nN_;
            loopTimes = loopPerTailCore_;
        }

        sizeHalfLen = (nN_ + 15) / 16 * 16;
        if constexpr (IsSameType<yDtype, int4b_t>::value) {
            outAlignLen = (nN_ + 63) / 64 * 64;
        } else {
            outAlignLen = (nN_ + 31) / 32 * 32;
        }

        // 初始化队列和缓冲区
        // AIV核从workspace读取float数据，所以inQueue使用float类型
        pipe_->InitBuffer(inQueue, BUFFER_NUM, vecbaseM_ * sizeHalfLen * sizeof(float));
        pipe_->InitBuffer(outQueue, BUFFER_NUM, vecbaseM_ * outAlignLen * sizeof(yDtype) * 2);
        // scaleQueue: 每行一个scale，大小为vecbaseM_
        pipe_->InitBuffer(scaleQueue, BUFFER_NUM, vecbaseM_ * sizeof(float));
        pipe_->InitBuffer(quantTemp, 32);
        pipe_->InitBuffer(fp32_buf_, sizeHalfLen * sizeof(float));
        pipe_->InitBuffer(tempCastUb, sizeHalfLen * sizeof(float));

        // 初始化量化常量
        LocalTensor<uint8_t> tmp = quantTemp.Get<uint8_t>();
        constScale = tmp.ReinterpretCast<float>();
        constInvScale = tmp[MAX_VALUE_NUM * sizeof(float)].ReinterpretCast<float>();
        // printf("------------------InitAIV------------------\n");

        if (dstType_ == 1) {  // INT4
            // printf("------------------InitAIV1------------------\n");
            Duplicate<float>(constScale, DYNAMIC_QUANT_INT4_SYM_SCALE, MAX_VALUE_NUM);
            Duplicate<float>(constInvScale, float(1) / DYNAMIC_QUANT_INT4_SYM_SCALE, MAX_VALUE_NUM);
            // printf("------------------InitAIV1------------------\n");
        } else {  // INT8
            // printf("------------------InitAIV2------------------\n");  这里是可以跑进去的
            Duplicate<float>(constScale, DYNAMIC_QUANT_INT8_SYM_SCALE, MAX_VALUE_NUM);
            // printf("------------------InitAIV2------------------\n");
            Duplicate<float>(constInvScale, float(1) / DYNAMIC_QUANT_INT8_SYM_SCALE, MAX_VALUE_NUM);
            // printf("------------------InitAIV2------------------\n");
        }
    }

    SyncAll();
}

// ==================== AIC核实现 ====================

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::CubeProcessRows(int32_t mStart, int32_t mSize)
{
    // printf("------------------CubeProcessRowszzz------------------\n");
    if (mSize <= 0) return;

    // 按照 N 维度的 numBlocks 分块处理
    for (int32_t blockIdx = 0; blockIdx < numBlocks_; blockIdx++) {
        // 当前块在x中的列范围：[blockIdx*K, (blockIdx+1)*K]
        int32_t blockColStart = blockIdx * K_;

        // xBlockOffset: 指向x中当前块的起始地址
        // 例如：x[100:112, 256:512] 的起始地址
        uint64_t xBlockOffset = static_cast<uint64_t>(mStart) * static_cast<uint64_t>(N_) +
                                static_cast<uint64_t>(blockColStart);

        // wkBlockOffset: workspace中的偏移量（与x的位置一致）
        uint64_t wkBlockOffset = xBlockOffset;

        // 对 K 维度进行切分和累加
        for (int32_t kIdx = 0; kIdx < kSplitCount_; kIdx++) {
            int32_t kStart = kIdx * kSplitSize_;
            int32_t currentK = (kIdx == kSplitCount_ - 1) ? (K_ - kStart) : kSplitSize_;
            uint64_t rotOffset = static_cast<uint64_t>(kStart) * static_cast<uint64_t>(K_);

            // 设置矩阵乘法形状
            // A: x[mStart:mStart+mSize, blockIdx*K+kStart:blockIdx*K+kStart+currentK]
            //    每行从xBlockOffset+kStart开始，跨度是currentK列
            //    shape = [mSize, currentK]
            // B: rot[kStart:kStart+currentK, :] = rot[kStart:kStart+currentK, 0:K]
            //    shape = [currentK, K]
            // C: workspace[mStart:mStart+mSize, blockIdx*K:blockIdx*K+K]
            //    shape = [mSize, K]
            mm_.SetOrgShape(mSize, K_, currentK, K_);
            mm_.SetSingleShape(mSize, K_, currentK);

            mm_.SetTensorA(xGm_[xBlockOffset + kStart]);
            mm_.SetTensorB(rotGm_[rotOffset]);

            uint8_t enAtomic = (kIdx == 0) ? 0 : 1;  // 第一次写入，之后原子累加
            mm_.IterateAll(workspaceGm_[wkBlockOffset], enAtomic);
            mm_.End();
        }
    }
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::AicProcess()
{
    // printf("------------------AicProcesszzz------------------\n");
    // AIC核采用轮询方式处理baseM块，实现负载均衡
    for (int32_t blockIter = 0; blockIter < totalBaseMBlocks_; blockIter++) {
        // 判断当前block是否由本核处理
        if (blockIter % aicCoreNum_ == coreIdx_) {
            int32_t blockStart = blockIter * BASE_M;
            int32_t remainingRows = M_ - blockStart;
            int32_t currentBlockSize = (BASE_M < remainingRows) ? BASE_M : remainingRows;

            if (currentBlockSize > 0) {
                CubeProcessRows(blockStart, currentBlockSize);
            }
        }

        // 所有AIC核同步到这一点
        SyncAll();

        // 通知AIV核当前块处理完成
        CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(SYNC_C2V_0);
    }
}

// ==================== AIV核实现 ====================

template <typename xDtype, typename yDtype>
__aicore__ inline uint32_t ConvRotQuant<xDtype, yDtype>::CalculateRowOffset(int32_t blockIter, uint32_t vecIndex)
{
    // printf("------------------CalculateRowOffsetzzz------------------\n");
    // AIV核使用全局索引（0-47），每个AIC核对应一对AIV核
    uint32_t corePairIdx = coreIdx_ / 2;  // 映射到AIC核索引(0-23)

    // 计算当前AIV核对处理的总行数
    uint32_t rowsPerPair = rowPerHeadCore_;

    // 计算baseM块的起始行
    int32_t blockStart = blockIter * BASE_M;

    // 计算当前AIV核对在所有行中的起始偏移
    uint32_t pairStartRow = corePairIdx * rowsPerPair;

    // 计算当前AIV核在block中的行偏移
    uint32_t vecRowOffset = blockStart + pairStartRow + vecIndex * vecbaseM_;

    // 转换为字节数量偏移
    return vecRowOffset * nN_;
}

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
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::CopyIn_V0(int32_t i, uint64_t rowOffset)
{
    // printf("------------------CopyIn_V0zzz------------------\n");
    LocalTensor<float> inLocal = inQueue.AllocTensor<float>();
    DataCopyParams copyParams{(uint16_t)vecbaseM_, (uint16_t)(nN_ * sizeof(float)), 0, 0};
    DataCopyPadParams copyPadParams;
    copyPadParams.isPad = false;
    DataCopyPad(inLocal, workspaceGm_[rowOffset + i * vecbaseM_ * nN_], copyParams, copyPadParams);
    inQueue.EnQue(inLocal);
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::Compute_V0(int32_t loopi)
{
    // printf("------------------Compute_V0zzz------------------\n");
    LocalTensor<float> scaleLocal = scaleQueue.AllocTensor<float>();
    LocalTensor<float> inLocal = inQueue.DeQue<float>();
    LocalTensor<float> tempFp32 = tempCastUb.Get<float>();
    LocalTensor<yDtype> outLocal = outQueue.AllocTensor<yDtype>();
    LocalTensor<float> temp = fp32_buf_.Get<float>();
    LocalTensor<int32_t> tempInt32 = fp32_buf_.Get<int32_t>();
    auto tempHalf = temp.ReinterpretCast<half>();

    for (int32_t i = 0; i < vecbaseM_; i++) {
        uint32_t index = i * sizeHalfLen;

        // 数据已经在inLocal中是float类型，直接使用
        // 计算scale: max(abs(x))
        Abs(temp, inLocal[index], nN_);
        ReduceMaxInplace(temp, nN_);
        PipeBarrier<PIPE_V>();

        event_t event_v_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(event_v_s);
        WaitFlag<HardEvent::V_S>(event_v_s);

        float scale = temp.GetValue(0);
        scaleLocal.SetValue(i, 1 / scale);

        // 量化: x * scale = x / max_abs(x) * max_quant_value
        float scaleValue = (dstType_ == 1) ? DYNAMIC_QUANT_INT4_SYM_SCALE : DYNAMIC_QUANT_INT8_SYM_SCALE;
        Muls(tempFp32, inLocal[index], scaleValue / scale, nN_);

        // float -> int32 四舍五入
        Cast(tempInt32, tempFp32, RoundMode::CAST_RINT, nN_);

        // int32 -> half -> int8/int4
        SetDeqScale(static_cast<half>(1.0));
        PipeBarrier<PIPE_V>();
        Cast(tempHalf, tempInt32, RoundMode::CAST_ROUND, nN_);
        Cast(outLocal[i * outAlignLen], tempHalf, RoundMode::CAST_TRUNC, nN_);
    }

    outQueue.EnQue<yDtype>(outLocal);
    scaleQueue.EnQue<float>(scaleLocal);
    inQueue.FreeTensor(inLocal);
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::CopyOut_V0(int32_t i, uint64_t rowOffset)
{
    // printf("------------------CopyOut_V0zzz------------------\n");
    LocalTensor<yDtype> outLocal = outQueue.DeQue<yDtype>();
    LocalTensor<float> scaleLocal = scaleQueue.DeQue<float>();
    DataCopyExtParams copyParams{(uint16_t)vecbaseM_, (uint16_t)(nN_ * sizeof(yDtype)), 0, 0, 0};

    if constexpr (IsSameType<yDtype, int4b_t>::value) {
        copyParams.blockLen = copyParams.blockLen >> 1;
        DataCopyPad(yGm_[rowOffset + i * vecbaseM_ * nN_], outLocal, copyParams);
    } else {
        DataCopyPad(yGm_[rowOffset + i * vecbaseM_ * nN_], outLocal, copyParams);
    }

    // scale输出: scaleLocal包含vecbaseM_个float(每行一个scale)
    // rowOffset是按nN计算的字节偏移，需要转换为行偏移
    uint32_t rowStart = rowOffset / nN_ + i * vecbaseM_;
    DataCopyParams copyParams1{1, static_cast<uint16_t>(vecbaseM_ * sizeof(float)), 0, 0};
    DataCopyPad(scaleGm_[rowStart], scaleLocal, copyParams1);

    outQueue.FreeTensor(outLocal);
    scaleQueue.FreeTensor(scaleLocal);
}

template <typename xDtype, typename yDtype>
__aicore__ inline void ConvRotQuant<xDtype, yDtype>::AivProcess()
{
    // printf("------------------AivProcesszzz------------------\n");
    // AIV核使用全局索引（0-47），每个AIC核对应一对AIV核
    uint32_t vecIndex = coreIdx_ % 2;  // 0 或 1，处理前半部分或后半部分

    // AIV核等待并处理每个baseM块
    for (int32_t blockIter = 0; blockIter < totalBaseMBlocks_; blockIter++) {
        // 等待AIC核完成当前块的matmul计算
        CrossCoreWaitFlag(SYNC_C2V_0);

        int32_t blockStart = blockIter * BASE_M;
        int32_t remainingRows = M_ - blockStart;
        int32_t currentBlockSize = (BASE_M < remainingRows) ? BASE_M : remainingRows;

        if (currentBlockSize > 0) {
            // 计算当前AIV核处理的数据范围
            uint64_t rowOffset = CalculateRowOffset(blockIter, vecIndex);

            // 处理该baseM块的前半部分(vecIndex=0)或后半部分(vecIndex=1)
            for (int32_t i = 0; i < loopTimes; i++) {
                CopyIn_V0(i, rowOffset);
                Compute_V0(i);
                CopyOut_V0(i, rowOffset);
            }
        }
    }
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