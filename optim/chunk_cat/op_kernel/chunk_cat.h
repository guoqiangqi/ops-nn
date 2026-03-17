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
 * \file chunk_cat.h
 * \brief
 */

#ifndef ASCEND_CHUNK_CAT_H
#define ASCEND_CHUNK_CAT_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
using namespace AscendC;
constexpr int64_t BUFFER_NUM = 1;
constexpr int64_t UB_BLOCK_SIZE = 32;
constexpr int64_t TRANS_BLOCK = 16;

struct TensorInfo {
    bool isSplit{false};
    int64_t chunkDimSize{0};
    int64_t chunkCol{0};
    int64_t chunkRow{0};
    int64_t chunkRowAlign{0};
    // int64_t chunkRowAlignUb{0};
    int64_t originCol{1};
    int64_t tensorCol{0};
    int64_t splitCol{0};
    int64_t splitColAlign{0};
    int64_t startOffset{0};
    // int64_t tensori{0};
    // int64_t srcGmOffset{0};
};

struct UbLoopInfo {
    bool isAllZero{true};
    int64_t ubRowGroup{0};
    int64_t ubColGroup{0};
    int64_t count{0};
    int64_t totalUbCol{0};
    int64_t totalUbColAlign{0};
    int64_t currentUbRowFactor{0};
    int64_t currentUbColFactor{0};
    int64_t colStart{0};
    int64_t rowStart{0};
    int64_t* inputCol_;
};

template <typename T1, typename T2, bool NEAD_CAST=false>
class ChunkCat
{
public:
    __aicore__ inline ChunkCat(TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ChunkCatTilingData& tilingData)
    {
        // // // // // // printf("#############################################################################################################\n");
        blockIdx_ = GetBlockIdx();
        int32_t usedCoreNum = GetBlockNum();
        // if (blockIdx_ != 0) {
        //     return;
        // }
        // 获取tiling信息
        isAllAlign_ = tilingData.isAllAlign;
        dim_ = tilingData.dim;
        numChunk_ = tilingData.numChunk;
        outputRow_ = tilingData.outputRow;
        outputCol_ = tilingData.outputCol;
        blockRowFactor_ = tilingData.blockRowFactor;
        blockColFactor_ = tilingData.blockColFactor;
        tailBlockRowFactor_ = tilingData.tailBlockRowFactor;
        tailBlockColFactor_ = tilingData.tailBlockColFactor;
        ubRowFactor_ = tilingData.ubRowFactor;
        ubColFactor_ = tilingData.ubColFactor;
        inputNum_ = tilingData.inputNum;
        int64_t blockRowNum = tilingData.blockRowNum;
        int64_t blockColNum = tilingData.blockColNum;

        blockRowGroup_ = blockIdx_ / blockColNum;
        blockColGroup_ = blockIdx_ % blockColNum;
        currentBlockRowFactor_ = blockRowGroup_ == blockRowNum - 1 ? tailBlockRowFactor_ : blockRowFactor_;
        currentBlockColFactor_ = blockColGroup_ == blockColNum - 1 ? tailBlockColFactor_ : blockColFactor_;
        int64_t dstGmOffset = blockRowGroup_ * blockRowFactor_ * outputCol_ + blockColGroup_ * blockColFactor_;
        // // printf("dstGmOffset = %d\n", dstGmOffset);
        dstGlobal_.SetGlobalBuffer((__gm__ T2*)y + dstGmOffset);

        pipe_->InitBuffer(srcBuf_, tilingData.inUbSize);
        pipe_->InitBuffer(dstBuf_, tilingData.outUbSize);
        srcLocal_ = srcBuf_.Get<T1>();
        dstLocal_ = dstBuf_.Get<T2>();
        dstLocalT1_ = dstLocal_.template ReinterpretCast<T1>();

        // pipe_->InitBuffer(queIn_, BUFFER_NUM, tilingData.inUbSize);
        // pipe_->InitBuffer(queOut_, BUFFER_NUM, tilingData.outUbSize);

        // 获取动态输入信息
        inputList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(x));
        // desc_.SetShapeAddr(buf_); // 用于获取shape信息
    }

    __aicore__ inline void Process()
    {
        // if (blockIdx_ != 0) {
        //     return;
        // }
        // // // printf("currentBlockRowFactor_ = %d\n", currentBlockRowFactor_);
        // // // printf("currentBlockRowFactor_ = %d\n", currentBlockRowFactor_);
        int64_t rowLoop = GetAlign(currentBlockRowFactor_, ubRowFactor_) / ubRowFactor_;
        int64_t colLoop = GetAlign(currentBlockColFactor_, ubColFactor_) / ubColFactor_;
        int64_t rowTail = currentBlockRowFactor_ % ubRowFactor_;
        int64_t colTail = currentBlockColFactor_ % ubColFactor_;
        const bool hasRowTail = (rowTail != 0);
        const bool hasColTail = (colTail != 0);
        const int64_t lastRow = rowLoop - 1;
        const int64_t lastCol = colLoop - 1;
        // printf("rowLoop = %d\n", rowLoop);
        // printf("colLoop = %d\n", colLoop);
        // printf("rowTail = %d\n", rowTail);
        // printf("colTail = %d\n", colTail);
        uint64_t buf[10];
        desc_.SetShapeAddr(buf); // 用于获取shape信息
        int64_t inputCol_[32];
        
        for (int64_t i = 0; i < rowLoop * colLoop; i++) {
            // srcGlobal_.SetGlobalBuffer(inputList_.GetDataPtr<T1>(0));
            // AscendC::DataCopy(srcLocal_, srcGlobal_, 512);
            // printf("i = %d\n", i);
            UbLoopInfo ubLoopInfo{};
            ubLoopInfo.inputCol_ = inputCol_;
            ubLoopInfo.ubRowGroup = i / colLoop;
            ubLoopInfo.ubColGroup = i % colLoop;
            ubLoopInfo.currentUbRowFactor = (hasRowTail && ubLoopInfo.ubRowGroup == lastRow) ? rowTail : ubRowFactor_;
            ubLoopInfo.currentUbColFactor = (hasColTail && ubLoopInfo.ubColGroup == lastCol) ? colTail : ubColFactor_;
            // for (int64_t j = 0; j < 1; j++) {
            //     srcGlobal_.SetGlobalBuffer(inputList_.GetDataPtr<T1>(0));
            //     AscendC::DataCopy(srcLocal_, srcGlobal_, 512);
            // }
            // testCount2++;
            // printf("testCount2 = %d\n", testCount2);

            // 搬入
            
            CopyIn(ubLoopInfo);
            // 计算
            Compute(ubLoopInfo);
            // 搬出
            CopyCout(ubLoopInfo);
        }
    }

private:
    __aicore__ inline void CopyIn(UbLoopInfo& ubLoopInfo)
    {
        // 1、清零ub
        dupToZero();
        // 2、遍历tensor搬运
        int64_t totalCol = 0;
        int64_t localOffset = 0;
        ubLoopInfo.colStart = blockColGroup_ * blockColFactor_ + ubLoopInfo.ubColGroup * ubColFactor_;
        ubLoopInfo.rowStart = blockRowGroup_ * blockRowFactor_ + ubLoopInfo.ubRowGroup * ubRowFactor_;
        // printf("ubLoopInfo.colStart = %d\n", ubLoopInfo.colStart);
        // printf("ubLoopInfo.rowStart = %d\n", ubLoopInfo.rowStart);
        // printf("ubLoopInfo.currentUbRowFactor = %d\n", ubLoopInfo.currentUbRowFactor);
        // printf("ubLoopInfo.currentUbColFactor = %d\n", ubLoopInfo.currentUbColFactor);
        // srcGlobal_.SetGlobalBuffer(inputList_.GetDataPtr<T1>(0));
        // AscendC::DataCopy(srcLocal_, srcGlobal_, 512);
        // TensorDesc<T1> desc_;
        // ListTensorDesc inputList_;

        for (uint32_t i = 0; i < inputNum_; i++) {
            // srcGlobal_.SetGlobalBuffer(inputList_.GetDataPtr<T1>(0));
            // AscendC::DataCopy(srcLocal_, srcGlobal_, 512);
            if (ubLoopInfo.totalUbCol >= ubLoopInfo.currentUbColFactor) {
                break;
            }
            srcGlobal_.SetGlobalBuffer(inputList_.GetDataPtr<T1>(i));
            // AscendC::DataCopy(srcLocal_, srcGlobal_, 512);
            TensorInfo tensorInfo{};
            
            inputList_.GetDesc(desc_, i); // scalar很大(将buf改为局部变量有改善)
            // srcGlobal_.SetGlobalBuffer(inputList_.GetDataPtr<T1>(0));
            // AscendC::DataCopy(srcLocal_, srcGlobal_, 512);
            
            // tensorInfo.tensori = i;
            
            // PipeBarrier<PIPE_MTE2>();
            // 获取chunk相关信息
            tensorInfo.chunkDimSize = desc_.GetShape(dim_);
            tensorInfo.chunkCol = (tensorInfo.chunkDimSize + numChunk_ - 1) / numChunk_;
            
            CopyInChunk(totalCol, localOffset, ubLoopInfo, tensorInfo);

            // if (ubLoopInfo.count > 32) {
            //     inputCol_[0] = totalCol;
            //     ubLoopInfo.count = 1;
            //     // 提前做部分concat，逻辑待完善
            //     // 3、ub重排
            //     // 4、跨block对齐转置
            //     // 5、ub重排
            //     // 6、跨block对齐转置
            // }
        }
    }

    __aicore__ inline void Compute(const UbLoopInfo& ubLoopInfo)
    {
        if (isAllAlign_) {
            if (ubLoopInfo.isAllZero) {
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                DataCopy(dstLocalT1_, srcLocal_, ubLoopInfo.currentUbRowFactor * ubLoopInfo.currentUbColFactor);
            } else {
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
                int64_t srcOffset = 0;
                int64_t dstOffset = 0;
                for (int64_t i = 0; i < ubLoopInfo.count; i++) {
                    uint16_t blockCount = ubLoopInfo.currentUbRowFactor;
                    uint16_t blockLen = ubLoopInfo.inputCol_[i] / (UB_BLOCK_SIZE / sizeof(T1));
                    uint16_t srcGap = 0;
                    uint16_t dstGap = (ubLoopInfo.totalUbColAlign - ubLoopInfo.inputCol_[i]) / (UB_BLOCK_SIZE / sizeof(T1));
                    DataCopyParams copyParams{blockCount, blockLen, srcGap, dstGap};
                    // // printf("srcOffset = %d\n", srcOffset);
                    // // printf("dstOffset = %d\n", dstOffset);
                    // // printf("blockCount = %d\n", blockCount);
                    // // printf("blockLen = %d\n", blockLen);
                    // // printf("dstGap = %d\n", dstGap);
                    DataCopy(dstLocalT1_[dstOffset], srcLocal_[srcOffset], copyParams);
                    
                    // DumpTensor(srcLocal[srcOffset], i, blockCount * blockLen);
                    // DumpTensor(dstLocal[dstOffset], i, blockLen);
                    srcOffset += blockCount * ubLoopInfo.inputCol_[i];
                    dstOffset += ubLoopInfo.inputCol_[i];
                }
                PipeBarrier<PIPE_V>();
            }
            
            if constexpr (NEAD_CAST) {
                DataCopy(srcLocal_, dstLocalT1_, ubLoopInfo.currentUbRowFactor * ubLoopInfo.currentUbColFactor);
                PipeBarrier<PIPE_V>();
                uint32_t castCount = ubLoopInfo.currentUbRowFactor * ubLoopInfo.currentUbColFactor;
                Cast(dstLocal_, srcLocal_, RoundMode::CAST_NONE, castCount);
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            return;
        }
        if (ubLoopInfo.isAllZero) {
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        } else {
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            // 3、ub重排
            UBRearrange1(ubLoopInfo, srcLocal_, dstLocalT1_);
            // 4、跨block对齐转置
            Trans1(ubLoopInfo, dstLocalT1_, srcLocal_);
            // 5、ub重排
            UBRearrange2(ubLoopInfo, srcLocal_, dstLocalT1_);
            // 6、跨block对齐转置
            Trans2(ubLoopInfo, dstLocalT1_, srcLocal_);
        }

        // 7、cast or ubToub
        if constexpr (NEAD_CAST) {
            uint32_t castCount = ubLoopInfo.currentUbRowFactor * GetAlign(ubLoopInfo.currentUbColFactor, UB_BLOCK_SIZE / sizeof(T2));
            Cast(dstLocal_, srcLocal_, RoundMode::CAST_NONE, castCount);
        } else {
            DataCopy(dstLocalT1_, srcLocal_, ubLoopInfo.currentUbRowFactor * GetAlign(ubLoopInfo.currentUbColFactor, UB_BLOCK_SIZE / sizeof(T2)));
        }
        
    }

    __aicore__ inline void CopyCout(const UbLoopInfo& ubLoopInfo)
    {
        // // // printf("**********************************************************\n");
        uint16_t blockCount = ubLoopInfo.currentUbRowFactor;
        uint32_t blockLen = ubLoopInfo.currentUbColFactor * sizeof(T2);
        uint32_t dstStride = (outputCol_ - ubLoopInfo.currentUbColFactor)* sizeof(T2);
        DataCopyExtParams copyParamsOut{blockCount, blockLen, 0, dstStride, 0};
        int64_t dstOffset = ubLoopInfo.ubRowGroup * ubRowFactor_ * outputCol_ + ubLoopInfo.ubColGroup * ubColFactor_;
        // // printf("dstOffset = %d\n", dstOffset);
        // // printf("blockCount = %d\n", blockCount);
        // // printf("blockLen = %d\n", blockLen);
        // // printf("dstStride = %d\n", dstStride);
        DataCopyPad(dstGlobal_[dstOffset], dstLocal_, copyParamsOut);
        // DumpTensor(dstLocal, 0000, blockCount * GetAlign(blockLen, UB_BLOCK_SIZE) / sizeof(T2));
        // DumpTensor(dstGlobal_[dstOffset], 1111, blockLen / sizeof(T2));
        // DumpTensor(dstGlobal_[dstOffset + 6 * outputCol_], 1111, blockLen / sizeof(T2));
        // // // printf("**********************************************************\n");
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }

    __aicore__ inline int64_t GetAlign(int64_t value, int64_t align)
    {
        return (value + align - 1) / align * align;
    }

    __aicore__ inline void dupToZero()
    {
        // PipeBarrier<PIPE_V>();
        // TEventID eventIdMTE2ToV = pipe_->FetchEventID(HardEvent::MTE2_V);
        // SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
        // WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
        // TEventID eventIdMTE3ToV = pipe_->FetchEventID(HardEvent::MTE3_V);
        // SetFlag<HardEvent::MTE3_V>(eventIdMTE3ToV);
        // WaitFlag<HardEvent::MTE3_V>(eventIdMTE3ToV);
        T1 inputVal(0.0);
        Duplicate<T1>(srcLocal_, inputVal, srcLocal_.GetSize());
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool IsTensorInRange(int64_t totalCol, const UbLoopInfo& ubLoopInfo, const TensorInfo& tensorInfo)
    {
        return (totalCol < ubLoopInfo.colStart + ubLoopInfo.currentUbColFactor) && (totalCol + tensorInfo.tensorCol > ubLoopInfo.colStart);
    }

    __aicore__ inline void SplitTensorDim0(int64_t& totalCol, const UbLoopInfo& ubLoopInfo, TensorInfo& tensorInfo)
    {
        // tensor是否被切分
        tensorInfo.splitCol = tensorInfo.tensorCol;
        int64_t colEnd = ubLoopInfo.colStart + ubLoopInfo.currentUbColFactor;
        // // printf("colEnd = %d\n", colEnd);
        // // printf("totalCol = %d\n", totalCol);
        // // printf("tensorInfo.tensorCol = %d\n", tensorInfo.tensorCol);
        if (totalCol < ubLoopInfo.colStart && (totalCol + tensorInfo.tensorCol) > colEnd) {
            // 中间部分
            tensorInfo.isSplit = true;
            tensorInfo.splitCol = ubLoopInfo.currentUbColFactor;
            tensorInfo.startOffset = ubLoopInfo.colStart - totalCol;
            // // printf("tensorInfo.startOffset = %d\n", tensorInfo.startOffset);
            // // printf("tensorInfo.splitCol = %d\n", tensorInfo.splitCol);
        } else if (totalCol < ubLoopInfo.colStart) {
            // 被切分的后半部分
            tensorInfo.isSplit = true;
            tensorInfo.splitCol = totalCol + tensorInfo.tensorCol - ubLoopInfo.colStart;
            tensorInfo.startOffset = ubLoopInfo.colStart - totalCol;
        } else if ((totalCol + tensorInfo.tensorCol) > colEnd) {
            // 被切分的前半部分
            tensorInfo.isSplit = true;
            tensorInfo.splitCol = colEnd - totalCol;
        }
        tensorInfo.splitColAlign = GetAlign(tensorInfo.splitCol, UB_BLOCK_SIZE / sizeof(T1));
    }
    __aicore__ inline void ExecuteDataCopy(int64_t localOffset, int64_t gmOffset, uint16_t blockCount,
                                           uint32_t blockLen, uint32_t srcStride)
    {
        // printf("localOffset = %d\n", localOffset);
        // printf("gmOffset = %d\n", gmOffset);
        // printf("blockCount = %d\n", blockCount);
        // printf("blockLen = %d\n", blockLen);
        // printf("srcStride = %d\n", srcStride);
        AscendC::DataCopyExtParams copyParams{blockCount, blockLen, srcStride, 0, 0};
        uint8_t rightPadValue = (GetAlign(blockLen, UB_BLOCK_SIZE) - blockLen) / sizeof(T1);
        AscendC::DataCopyPadExtParams<T1> padParams{true, 0, rightPadValue, 0};
        AscendC::DataCopyPad(srcLocal_[localOffset], srcGlobal_[gmOffset], copyParams, padParams);
        // AscendC::DataCopy(srcLocal_, srcGlobal_, 512);
        // DumpTensor(srcGlobal_[gmOffset], 0000, blockCount * GetAlign(blockLen, UB_BLOCK_SIZE) / sizeof(T1));
        // DumpTensor(srcLocal_[localOffset], 1111, blockCount * GetAlign(blockLen, UB_BLOCK_SIZE) / sizeof(T1));
    }

    __aicore__ inline void DoRowsCopy(int64_t localOffset, const UbLoopInfo& ubLoopInfo, const TensorInfo& tensorInfo)
    {
        // // printf("DoRowsCopy\n");
        uint16_t blockCount = tensorInfo.isSplit ?
            static_cast<uint16_t>(ubLoopInfo.currentUbRowFactor) : 1;
        uint32_t blockLen = tensorInfo.isSplit ?
            static_cast<uint32_t>(tensorInfo.splitCol * sizeof(T1)) :
            static_cast<uint32_t>(ubLoopInfo.currentUbRowFactor * tensorInfo.splitCol * sizeof(T1));
        uint32_t srcStride = (tensorInfo.tensorCol - tensorInfo.splitCol) * sizeof(T1);
        // printf("ubLoopInfo.rowStart = %d\n", ubLoopInfo.rowStart);
        // printf("tensorInfo.tensorCol = %d\n", tensorInfo.tensorCol);
        // printf("tensorInfo.startOffset = %d\n", tensorInfo.startOffset);
        ExecuteDataCopy(localOffset, ubLoopInfo.rowStart * tensorInfo.tensorCol + tensorInfo.startOffset, blockCount, blockLen, srcStride);
    }

    __aicore__ inline void DoLastRowsCopy(int64_t localOffset, const UbLoopInfo& ubLoopInfo, const TensorInfo& tensorInfo)
    {
        // // // printf("DoLastRowsCopy\n");
        // if (tensorInfo.chunkRow == tensorInfo.chunkRowAlign) {
        //     DoRowsCopy(localOffset, ubLoopInfo, tensorInfo);
        //     return;
        // }
        // 从gm搬运部分，其他部分预留全0ub
        // 0 无切分
        int64_t srcGmOffset = ubLoopInfo.rowStart * tensorInfo.tensorCol;
        uint32_t srcStride = (tensorInfo.tensorCol - tensorInfo.splitCol) * sizeof(T1);
        if (!tensorInfo.isSplit) {
            uint32_t blockLen = static_cast<uint32_t>(
                (tensorInfo.chunkDimSize * tensorInfo.originCol - ubLoopInfo.rowStart * tensorInfo.tensorCol) * sizeof(T1)
            );
            ExecuteDataCopy(localOffset, srcGmOffset + tensorInfo.startOffset, 1, blockLen, srcStride);
            return;
        }

        uint16_t blockCount = 0;
        uint32_t blockLen = 0;
        int64_t remainderCol = (tensorInfo.chunkDimSize % tensorInfo.chunkCol) * tensorInfo.originCol;
        // 1 有切分
        // 1.0 remainder等于0
        if (remainderCol == 0) {
            // // // printf("1.0\n");
            blockCount = tensorInfo.chunkRow - ubLoopInfo.rowStart;
            blockLen = tensorInfo.splitCol * sizeof(T1);
        }
        // 1.1 切分+偏移值小于等于remainder
        else if (tensorInfo.startOffset + tensorInfo.splitCol <= remainderCol) {
            // // // printf("1.1\n");
            blockCount = tensorInfo.chunkRowAlign - ubLoopInfo.rowStart;
            blockLen = tensorInfo.splitCol * sizeof(T1);
        }
        // 1.2 偏移值大于等于remainder
        else if (tensorInfo.startOffset >= remainderCol) {
            // // // printf("1.2\n");
            blockCount = tensorInfo.chunkRow - ubLoopInfo.rowStart;
            blockLen = tensorInfo.splitCol * sizeof(T1);
        }
        // 1.3  偏移值小于remainder，且切分+偏移值大于remainder
        else {
            // // // printf("1.3");
            // 1.3.1
            blockLen = (remainderCol - tensorInfo.startOffset) * sizeof(T1);
            int64_t localOffsetPart = localOffset + (tensorInfo.chunkRow - ubLoopInfo.rowStart) * tensorInfo.splitColAlign;
            int64_t srcOffsetPart = srcGmOffset + tensorInfo.startOffset +
                                    (tensorInfo.chunkRow - ubLoopInfo.rowStart) * tensorInfo.tensorCol;
            ExecuteDataCopy(localOffsetPart, srcOffsetPart, 1, blockLen, srcStride);
            // PipeBarrier<PIPE_MTE2>();
            // 1.3.2
            blockCount = tensorInfo.chunkRow - ubLoopInfo.rowStart;
            blockLen = tensorInfo.splitCol * sizeof(T1);
        }
        ExecuteDataCopy(localOffset, srcGmOffset + tensorInfo.startOffset, blockCount, blockLen, srcStride);
    }

    __aicore__ inline void CopyInChunk(int64_t& totalCol, int64_t& localOffset, UbLoopInfo& ubLoopInfo, TensorInfo& tensorInfo)
    {
        // 获取concat阶段输入的col
        for (uint32_t j = 1; j < desc_.GetDim(); j++) {
            tensorInfo.originCol *= desc_.GetShape(j);
        }
        tensorInfo.tensorCol = tensorInfo.chunkCol * tensorInfo.originCol;
        // 判断当前核是否处理当前tensor
        if (!IsTensorInRange(totalCol, ubLoopInfo, tensorInfo)) {
            totalCol += tensorInfo.tensorCol;
            return;
        }
        // testCount1++;
        // printf("testCount1 = %d\n", testCount1);
        // srcGlobal_.SetGlobalBuffer(inputList_.GetDataPtr<T1>(0));
        // AscendC::DataCopy(srcLocal_, srcGlobal_, 512);
        // 输入切分
        SplitTensorDim0(totalCol, ubLoopInfo, tensorInfo);
        tensorInfo.chunkRow = tensorInfo.chunkDimSize / tensorInfo.chunkCol;
        tensorInfo.chunkRowAlign = GetAlign(tensorInfo.chunkDimSize, tensorInfo.chunkCol) / tensorInfo.chunkCol;
        // // tensorInfo.srcGmOffset = (blockRowGroup_ * blockRowFactor_ + ubLoopInfo.ubRowGroup * ubRowFactor_) * tensorInfo.tensorCol;
        // // srcGlobal_.SetGlobalBuffer(inputList_.GetDataPtr<T1>(i) + tensorInfo.srcGmOffset + tensorInfo.startOffset);
        // // testCount1++;
        // // printf("testCount1 = %d\n", testCount1);
        // AscendC::DataCopy(srcLocal_, srcGlobal_, 512);
        // // printf("ubLoopInfo.rowStart = %d\n", ubLoopInfo.rowStart);
        // // printf("tensorInfo.chunkRowAlign = %d\n", tensorInfo.chunkRowAlign);
        if (ubLoopInfo.rowStart >= tensorInfo.chunkRowAlign) {
            ubLoopInfo.inputCol_[ubLoopInfo.count] = tensorInfo.splitCol;
            ubLoopInfo.totalUbColAlign += tensorInfo.splitCol;
            localOffset += isAllAlign_ ? ubLoopInfo.currentUbRowFactor * tensorInfo.splitCol : 16 * UB_BLOCK_SIZE / sizeof(T1) * tensorInfo.splitCol;
            ubLoopInfo.totalUbCol += tensorInfo.splitCol;
            ubLoopInfo.count++;
            totalCol += tensorInfo.tensorCol;
            return;
        }
        // AscendC::DataCopy(srcLocal_, srcGlobal_, 512);
        
        int64_t rowEnd = ubLoopInfo.rowStart + ubLoopInfo.currentUbRowFactor;
        if (rowEnd < tensorInfo.chunkRowAlign) {
            DoRowsCopy(localOffset, ubLoopInfo, tensorInfo);
        } else {
            DoLastRowsCopy(localOffset, ubLoopInfo, tensorInfo);
        }
        ubLoopInfo.isAllZero = false;
        if (isAllAlign_) {
            ubLoopInfo.inputCol_[ubLoopInfo.count] = tensorInfo.splitCol;
            ubLoopInfo.totalUbColAlign += tensorInfo.splitCol;
            localOffset += ubLoopInfo.currentUbRowFactor * tensorInfo.splitCol;
        }
        else if (tensorInfo.isSplit) {
            ubLoopInfo.inputCol_[ubLoopInfo.count] = -tensorInfo.splitCol;
            ubLoopInfo.totalUbColAlign += tensorInfo.splitColAlign;
            localOffset += 16 * UB_BLOCK_SIZE / sizeof(T1) * tensorInfo.splitColAlign;
        } else {
            ubLoopInfo.inputCol_[ubLoopInfo.count] = tensorInfo.splitCol;
            ubLoopInfo.totalUbColAlign += tensorInfo.splitCol;
            localOffset += 16 * UB_BLOCK_SIZE / sizeof(T1) * tensorInfo.splitCol;
        }
        totalCol += tensorInfo.tensorCol;
        ubLoopInfo.totalUbCol += tensorInfo.splitCol;
        ubLoopInfo.count++;
    }

    __aicore__ inline void UBRearrange1(const UbLoopInfo& ubLoopInfo, LocalTensor<T1>& srcLocal, LocalTensor<T1>& dstLocal)
    {
        int64_t srcOffset = 0;
        int64_t dstOffset = 0;
        for (int64_t i = 0; i < ubLoopInfo.count; i++) {
            uint16_t blockCount = 16;
            uint16_t blockLen = ubLoopInfo.inputCol_[i] > 0 ? ubLoopInfo.inputCol_[i]: GetAlign(-ubLoopInfo.inputCol_[i], UB_BLOCK_SIZE / sizeof(T1));
            uint16_t srcGap = 0;
            uint16_t dstGap = ubLoopInfo.totalUbColAlign - blockLen;
            DataCopyParams copyParams{blockCount, blockLen, srcGap, dstGap};
            DataCopy(dstLocal[dstOffset], srcLocal[srcOffset], copyParams);
            // DumpTensor(srcLocal[srcOffset], i, blockCount * blockLen);
            // DumpTensor(dstLocal[dstOffset], i, blockLen);
            srcOffset += 16 * blockCount * blockLen;
            dstOffset += 16 * blockLen;
        }
        PipeBarrier<PIPE_V>();
        // DumpTensor(dstLocal, 2222222, 16 * ubLoopInfo.totalUbColAlign);
    }

    __aicore__ inline void Trans1(const UbLoopInfo& ubLoopInfo, LocalTensor<T1>& srcLocal, LocalTensor<T1>& dstLocal)
    {
        uint8_t repeatTimes = ubLoopInfo.totalUbColAlign;
        uint16_t srcRepStride = repeatTimes == 1 ? 0 : 1;
        uint16_t dstRepStride = repeatTimes == 1 ? 0 : 16;
        TransDataTo5HDParams transDataParams{false, false, repeatTimes, dstRepStride, srcRepStride};
        uint64_t srcLocalList[TRANS_BLOCK];
        for (int i = 0; i < TRANS_BLOCK; i++) {
            uint64_t offset = i * ubLoopInfo.totalUbColAlign * 16;
            srcLocalList[i] = reinterpret_cast<uint64_t>(srcLocal[offset].GetPhyAddr());
        }
        uint64_t dstLocalList[TRANS_BLOCK];
        for (int i = 0; i < TRANS_BLOCK; i++) {
            uint64_t offset = i * 16;
            dstLocalList[i] = reinterpret_cast<uint64_t>(dstLocal[offset].GetPhyAddr());
        }
        TransDataTo5HD<T1>(dstLocalList, srcLocalList, transDataParams);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void UBRearrange2(const UbLoopInfo& ubLoopInfo, LocalTensor<T1>& srcLocal, LocalTensor<T1>& dstLocal)
    {
        int64_t srcOffset = 0;
        int64_t dstOffset = 0;
        for (int64_t i = 0; i < ubLoopInfo.count; i++) {
            uint16_t blockCount = 16;
            uint16_t blockLen = ubLoopInfo.inputCol_[i] > 0 ? ubLoopInfo.inputCol_[i] : -ubLoopInfo.inputCol_[i];
            uint16_t srcGap = ubLoopInfo.inputCol_[i] > 0 ? 0 : GetAlign(-ubLoopInfo.inputCol_[i], UB_BLOCK_SIZE / sizeof(T1)) + ubLoopInfo.inputCol_[i];
            uint16_t dstGap = GetAlign(ubLoopInfo.totalUbCol, UB_BLOCK_SIZE / sizeof(T2)) - blockLen;
            DataCopyParams copyParams{blockCount, blockLen, srcGap, dstGap};
            DataCopy(dstLocal[dstOffset], srcLocal[srcOffset], copyParams);
            // // // printf("srcOffset = %d\n", srcOffset);
            // // // printf("dstOffset = %d\n", dstOffset);
            // // // printf("blockCount = %d\n", blockCount);
            // // // printf("blockLen = %d\n", blockLen);
            // // // printf("dstGap = %d\n", dstGap);
            srcOffset += ubLoopInfo.inputCol_[i] > 0 ? (16 * blockCount * blockLen) : (16 * blockCount * GetAlign(blockLen, UB_BLOCK_SIZE / sizeof(T1)));
            dstOffset += (16 * blockLen);
            
        }
        PipeBarrier<PIPE_V>();
        // DumpTensor(dstLocal, 2222222, 800);
        // DumpTensor(dstLocal[800], 2222222, 16*14);
    }

    __aicore__ inline void Trans2(const UbLoopInfo& ubLoopInfo, LocalTensor<T1>& srcLocal, LocalTensor<T1>& dstLocal)
    {
        uint8_t repeatTimes = GetAlign(ubLoopInfo.totalUbCol, UB_BLOCK_SIZE / sizeof(T2));
        uint16_t srcRepStride = repeatTimes == 1 ? 0 : 16;
        uint16_t dstRepStride = repeatTimes == 1 ? 0 : 1;
        TransDataTo5HDParams transDataParams = {false, false, repeatTimes, dstRepStride, srcRepStride};
        uint64_t srcLocalList[TRANS_BLOCK];
        for (int i = 0; i < TRANS_BLOCK; i++) {
            uint64_t offset = i * 16;
            srcLocalList[i] = reinterpret_cast<uint64_t>(srcLocal[offset].GetPhyAddr());
        }
        uint64_t dstLocalList[TRANS_BLOCK];
        for (int i = 0; i < TRANS_BLOCK; i++) {
            uint64_t offset = i * GetAlign(ubLoopInfo.totalUbCol, UB_BLOCK_SIZE / sizeof(T2)) * 16;
            dstLocalList[i] = reinterpret_cast<uint64_t>(dstLocal[offset].GetPhyAddr());
        }
        TransDataTo5HD<T1>(dstLocalList, srcLocalList, transDataParams);
        PipeBarrier<PIPE_V>();
    }

private:
    TPipe *pipe_;
    int64_t blockIdx_{0};
    bool isAllAlign_{false};
    int64_t dim_{0};
    int64_t numChunk_{0};
    int64_t outputRow_{0};
    int64_t outputCol_{0};
    int64_t blockRowFactor_{0};
    int64_t blockColFactor_{0};
    int64_t tailBlockRowFactor_{0};
    int64_t tailBlockColFactor_{0};
    int64_t ubRowFactor_{0};
    int64_t ubColFactor_{0};
    int64_t blockRowGroup_{0};
    int64_t blockColGroup_{0};
    // int64_t inputCol_[32];
    uint32_t inputNum_{0};
    int64_t currentBlockRowFactor_{0};
    int64_t currentBlockColFactor_{0};

    // uint64_t buf_[10];

    TensorDesc<T1> desc_;
    ListTensorDesc inputList_;

    GlobalTensor<T2> dstGlobal_;
    GlobalTensor<T1> srcGlobal_;
    // TQue<TPosition::VECIN, 1> queIn_;
    // TQue<TPosition::VECOUT, 1> queOut_;
    TBuf<AscendC::TPosition::VECCALC> srcBuf_;
    TBuf<AscendC::TPosition::VECCALC> dstBuf_;
    LocalTensor<T1> srcLocal_;
    LocalTensor<T2> dstLocal_;
    LocalTensor<T1> dstLocalT1_;

    int64_t testCount1{0};
    int64_t testCount2{0};
};
#endif
