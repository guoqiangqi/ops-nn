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
 * \file index_put_v2_simd.h
 * \brief
 */

#ifndef INDEX_PUT_V2_SIMD
#define INDEX_PUT_V2_SIMD

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "index_put_v2_struct.h"
#include "kernel_operator_list_tensor_intf.h"

namespace IndexPutV2 {
using namespace AscendC;

constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint64_t ubBlockSize = 32;
constexpr uint32_t MAX_DIM_NUM = 8;


template<typename TX, typename TIDX, bool IsAtomicAdd>
class IndexPutV2Simd {
public:
    __aicore__ inline IndexPutV2Simd(){};
    __aicore__ inline void Init(
        GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes, GM_ADDR indexedStrides, GM_ADDR indices,
        IndexPutV2SimdTilingData tilingData_);
    __aicore__ inline void Process();
    __aicore__ inline void CopyOut(LocalTensor<TX> valueLocal, int64_t ubRowOffset, int64_t inputGmOffset, int64_t curCols);
    __aicore__ inline void CopyInIndices(LocalTensor<TIDX> xLocal, GlobalTensor<TIDX> xGm, int64_t gmOffset, int64_t localOffset, uint32_t copyCount, uint32_t copyLen);
    __aicore__ inline void HandleIndices(int64_t curRows);
    __aicore__ inline void CopyInValue(int64_t copyCount, int64_t copyLen, int64_t blockOffset);
    __aicore__ inline void GetIndices(int64_t curRows);

private:
    TPipe pipe_;
    GlobalTensor<TX> inputGM_;
    GlobalTensor<TIDX> indicesGM_;
    GlobalTensor<TX> valueGM_;

    TQueBind<TPosition::GM, TPosition::VECIN, DOUBLE_BUFFER> indicesQue_;    // 一次存储rowsFactor组索引
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> valueQue_;   // 一次存储rowsFactor * cowsFactor个元素
    TBuf<QuePosition::VECCALC> linearIndexBuf_;          // 将indicesQue通过HandleIndices转换为一维索引

    IndexPutV2SimdTilingData tilingData_;

    uint32_t needCoreNum_ = 0;  // tiling中按照value切分的实际核数
    uint32_t blockIdx_ = 0;     // 核号
    uint32_t rowCoreIdx_ = 0;   // 行核idx
    uint32_t colCoreIdx_ = 0;   // 列核idx

    uint64_t rowGmOffset_ = 0; // 当前核处理的数据块在GM行上的偏移
    uint64_t colGmOffset_ = 0; // 当前核处理的数据块在GM列上的偏移
    uint64_t blockOffset_ = 0; // 该核对应在GM上的偏移
    uint64_t rowsUbLoop = 0;   // 处理一个block的行上循环次数
    uint64_t colsUbLoop = 0;   // 处理一个block的列上循环次数
    uint64_t indicesOffsetBase_ = 0; // indicesGM_上面的偏移
    uint64_t rowsFactor_ = 0;
    uint64_t colsFactor_ = 0;
    int64_t actualRowsNum_ = 0;  // 当前核实际处理的行数（尾核可能更少）
    int64_t actualColsNum_ = 0;  // 当前核实际处理的列数（尾核可能更少）
    int64_t invalidIndex = -1;
    ListTensorDesc indicesList_;

};

template<typename TX, typename TIDX, bool IsAtomicAdd>
__aicore__ inline void IndexPutV2Simd<TX, TIDX, IsAtomicAdd>::Init(
    GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes, GM_ADDR indexedStrides, GM_ADDR indices,
    IndexPutV2SimdTilingData tilingData)
{
    tilingData_ = tilingData;
    blockIdx_ = GetBlockIdx();
    needCoreNum_ = tilingData_.coreNum;
    indicesList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(indices));

    // 核号从0开始，有效范围 [0, needCoreNum_-1]，等于时也应退出
    if (blockIdx_ >= needCoreNum_) {
        return;
    }

    // 行主序映射：blockIdx_ = rowCoreIdx_ * blockNumInCol + colCoreIdx_
    rowCoreIdx_ = blockIdx_ / tilingData_.blockNumInCol;
    colCoreIdx_ = blockIdx_ % tilingData_.blockNumInCol;

    // GM偏移基于核间切分粒度（normalCoreRowsNum/normalCoreColsNum），而非UB因子
    rowGmOffset_ = rowCoreIdx_ * tilingData_.normalCoreRowsNum;
    colGmOffset_ = colCoreIdx_ * tilingData_.normalCoreColsNum;

    // value在GM上按 indexedLength x nonIndexedLength 连续排布，行偏移需乘以完整列宽
    blockOffset_ = rowGmOffset_ * tilingData_.nonIndexedLength + colGmOffset_;

    rowsFactor_ = tilingData_.rowsFactor;  // ub一次最多能够处理的行数
    colsFactor_ = tilingData_.colsFactor;  // ub一次最多能够处理的列数

    // 尾核处理：最后一个核可能分到的行/列数与正常核不同
    actualRowsNum_ = (rowCoreIdx_ == tilingData_.blockNumInRow - 1)
        ? tilingData_.tailCoreRowsNum : tilingData_.normalCoreRowsNum;
    actualColsNum_ = (colCoreIdx_ == tilingData_.blockNumInCol - 1)
        ? tilingData_.tailCoreColsNum : tilingData_.normalCoreColsNum;

    // UB循环次数 = 当前核实际行/列数 / UB因子，向上取整
    rowsUbLoop = Ops::Base::CeilDiv(actualRowsNum_, tilingData_.rowsFactor);
    colsUbLoop = Ops::Base::CeilDiv(actualColsNum_, tilingData_.colsFactor);

    inputGM_.SetGlobalBuffer((__gm__ TX*)inputX);
    // indicesGM_ 不在此处初始化，GetIndices中通过indicesList_按维度逐个设置
    valueGM_.SetGlobalBuffer((__gm__ TX*)value);

    // indices GM 读取起始位置：当前核负责的行起点
    indicesOffsetBase_ = rowGmOffset_;

    // indicesQue_: indexedDimNum 个维度，每维 rowsFactor 个索引
    uint64_t indicesBuf = Ops::Base::CeilDiv(tilingData_.indexedDimNum * tilingData_.rowsFactor * sizeof(TIDX), ubBlockSize);
    uint64_t valueBuf = Ops::Base::CeilDiv(tilingData_.colsFactor * tilingData_.rowsFactor * sizeof(TX), ubBlockSize);
    uint64_t linearIndexBuf = Ops::Base::CeilDiv(tilingData_.rowsFactor * sizeof(TIDX), ubBlockSize);
    pipe_.InitBuffer(indicesQue_, DOUBLE_BUFFER, indicesBuf);
    pipe_.InitBuffer(valueQue_, DOUBLE_BUFFER, valueBuf);
    pipe_.InitBuffer(linearIndexBuf_, linearIndexBuf);
    
}

// 索引搬入：将 indexedDimNum 个维度的索引搬入同一块 UB buffer
// curRows: 本轮实际搬运的行数（尾块可能小于 rowsFactor）
template<typename TX, typename TIDX, bool IsAtomicAdd>
__aicore__ inline void IndexPutV2Simd<TX, TIDX, IsAtomicAdd>::GetIndices(int64_t curRows)
{
    // Alloc 一次，所有维度的索引写入同一块 buffer
    // UB 布局: [dim0 的 curRows 个索引][dim1 的 curRows 个索引]...[dimN 的]
    LocalTensor<TIDX> indicesLocal = indicesQue_.AllocTensor<TIDX>();
    for (uint32_t i = 0; i < tilingData_.indexedDimNum; ++i) {
        // 每个维度是独立的 GM tensor，通过 indicesList_ 获取
        indicesGM_.SetGlobalBuffer(indicesList_.GetDataPtr<TIDX>(i));
        // 写入 UB 的偏移：第 i 个维度从 i * rowsFactor_ 处开始
        int64_t localOffset = i * rowsFactor_;
        CopyInIndices(indicesLocal, indicesGM_, indicesOffsetBase_, localOffset, 1, curRows);
    }
    indicesQue_.EnQue(indicesLocal);
    // 更新 GM 读取位置，为下一轮 rowId 迭代做准备
    indicesOffsetBase_ += curRows;
}

// 将 UB 中一行 value 数据搬出到 inputGM_ 的目标位置
// valueLocal:    已 DeQue 的 value UB tensor
// ubRowOffset:   UB 中第 i 行的起始元素偏移（= i * curCols）
// inputGmOffset: inputGM_ 上的目标元素偏移（= linearIndex + 列偏移）
// curCols:       当前行搬出的列数
template<typename TX, typename TIDX, bool IsAtomicAdd>
__aicore__ inline void IndexPutV2Simd<TX, TIDX, IsAtomicAdd>::CopyOut(
    LocalTensor<TX> valueLocal, int64_t ubRowOffset, int64_t inputGmOffset, int64_t curCols)
{
    DataCopyExtParams dataCopyExtParams;
    dataCopyExtParams.blockCount = 1;
    dataCopyExtParams.blockLen = curCols * sizeof(TX);
    dataCopyExtParams.srcStride = 0;
    dataCopyExtParams.dstStride = 0;
    // 写入 inputGM_（非 valueGM_），index_put_v2 语义是将 value 写入 input 的指定位置
    DataCopyPad(inputGM_[inputGmOffset], valueLocal[ubRowOffset], dataCopyExtParams);
}

// 将一个维度的索引从 GM 搬入 UB 的指定偏移位置
// localOffset: UB 内写入的起始元素偏移（不同维度写到不同位置，避免覆盖）
// gmOffset:    GM 上的读取起始元素偏移
template<typename TX, typename TIDX, bool IsAtomicAdd>
__aicore__ inline void IndexPutV2Simd<TX, TIDX, IsAtomicAdd>::CopyInIndices(
    LocalTensor<TIDX> xLocal, GlobalTensor<TIDX> xGm,
    int64_t gmOffset, int64_t localOffset, uint32_t copyCount, uint32_t copyLen)
{
    DataCopyPadExtParams<TIDX> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = copyCount;
    dataCoptExtParams.blockLen = copyLen * sizeof(TIDX);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;
    // 写入 xLocal[localOffset] 而非 xLocal[0]，确保不同维度数据不互相覆盖
    DataCopyPad(xLocal[localOffset], xGm[gmOffset], dataCoptExtParams, dataCopyPadExtParams);
}

template<typename TX, typename TIDX, bool IsAtomicAdd>
__aicore__ inline void IndexPutV2Simd<TX, TIDX, IsAtomicAdd>::CopyInValue(int64_t copyCount, int64_t copyLen, int64_t gmOffset)
{
    // GM 中相邻行之间的间隔：完整行宽 - 本次搬运的列数，value是多行搬入
    int64_t gmStride = tilingData_.nonIndexedLength - copyLen;
    LocalTensor<TX> valueLocal = valueQue_.AllocTensor<TX>();
    DataCopyPadExtParams<TX> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = copyCount;
    dataCoptExtParams.blockLen = copyLen * sizeof(TX);
    dataCoptExtParams.srcStride = gmStride * sizeof(TX);
    dataCoptExtParams.dstStride = 0;    // UB 上行与行紧密排列
    DataCopyPad(valueLocal, valueGM_[gmOffset], dataCoptExtParams, dataCopyPadExtParams);
    valueQue_.EnQue(valueLocal);
}

template<typename TX, typename TIDX, bool IsAtomicAdd>
__aicore__ inline void IndexPutV2Simd<TX, TIDX, IsAtomicAdd>::Process()
{
    if (blockIdx_ >= tilingData_.coreNum) {
        return;
    }

    for (uint16_t rowId = 0; rowId < rowsUbLoop; rowId++) {
        // 当前行迭代实际处理的行数（最后一轮可能不足 rowsFactor_）
        int64_t curRows = (rowId == rowsUbLoop - 1)
            ? (actualRowsNum_ - rowId * rowsFactor_) : static_cast<int64_t>(rowsFactor_);

        // 搬入索引并合一为线性索引
        GetIndices(curRows);
        HandleIndices(curRows);

        // 等待 HandleIndices（Vec 单元）完成写入 linearIndexBuf_
        LocalTensor<TIDX> tmpLocal = linearIndexBuf_.Get<TIDX>();
        event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIDVToS);
        WaitFlag<HardEvent::V_S>(eventIDVToS);

        for (uint16_t colId = 0; colId < colsUbLoop; colId++) {
            // 当前列迭代实际处理的列数（最后一轮可能不足 colsFactor_）
            int64_t curCols = (colId == colsUbLoop - 1)
                ? (actualColsNum_ - colId * colsFactor_) : static_cast<int64_t>(colsFactor_);

            // value GM 偏移 = 核起始偏移 + 行迭代推进 + 列迭代推进
            int64_t valueGmOffset = blockOffset_
                + rowId * rowsFactor_ * tilingData_.nonIndexedLength
                + colId * colsFactor_;

            // 搬入 curRows 行 × curCols 列 的 value 数据
            CopyInValue(curRows, curCols, valueGmOffset);
            // DeQue 一次（与 CopyInValue 中 EnQue 配对）
            LocalTensor<TX> valueLocal = valueQue_.DeQue<TX>();

            for (int64_t i = 0; i < curRows; i++) {
                // 从 linearIndexBuf_ 读取第 i 行的线性索引
                int64_t linearIdx = static_cast<int64_t>(tmpLocal.GetValue(i));
                if (linearIdx == invalidIndex) {
                    continue;   // 越界索引跳过，其他行仍然有效需要继续处理
                }
                // inputGM 目标偏移 = 线性索引（索引合一结果） + 列偏移
                // linearIdx 已包含 input 各索引维度的步长贡献
                // colGmOffset_ 是核的列起点，colId * colsFactor_ 是 UB 列迭代偏移
                int64_t inputGmTarget = linearIdx + colGmOffset_ + colId * colsFactor_;
                // UB 中第 i 行的起始偏移 = i * curCols（行紧密排列）
                int64_t ubRowOffset = i * curCols;
                if constexpr(IsAtomicAdd) {
                    SetAtomicAdd<TX>();
                    CopyOut(valueLocal, ubRowOffset, inputGmTarget, curCols);
                    SetAtomicNone();
                } else {
                    CopyOut(valueLocal, ubRowOffset, inputGmTarget, curCols);
                }
            }

            // FreeTensor 一次（与 DeQue 配对）
            valueQue_.FreeTensor(valueLocal);
        }
    }
}

// 多维索引合一：将 indexedDimNum 个维度的索引合并为一维线性索引
// 包含：负索引转正、越界标记（-1）、多维合一（linear = sum(idx[k] * stride[k]))
// curRows: 本轮实际处理的行数
template<typename TX, typename TIDX, bool IsAtomicAdd>
__aicore__ inline void IndexPutV2Simd<TX, TIDX, IsAtomicAdd>::HandleIndices(int64_t curRows)
{
    // 每个向量寄存器能处理的元素数
    uint16_t oneRepeatNum = GetVecLen() / sizeof(TIDX);
    // 循环次数 = 向上取整（curRows / oneRepeatNum）
    uint16_t repeatTimes = Ops::Base::CeilDiv(curRows, static_cast<int64_t>(oneRepeatNum));

    // 从 indicesQue_ 取出索引数据（与 GetIndices 中的 EnQue 配对）
    LocalTensor<TIDX> indicesLocal = indicesQue_.DeQue<TIDX>();
    // 获取物理地址用于 MicroAPI 寄存器级操作
    __local_mem__ TIDX *indicesAddr = (__local_mem__ TIDX *)indicesLocal.GetPhyAddr();
    LocalTensor<TIDX> linearIndex = linearIndexBuf_.Get<TIDX>();
    __local_mem__ TIDX * linearIndexAddr = (__local_mem__ TIDX *)linearIndex.GetPhyAddr();

    int64_t inputShapesArr[MAX_DIM_NUM];
    int64_t indexedStridesArr[MAX_DIM_NUM];
    for (uint16_t i = 0; i < MAX_DIM_NUM; i++) {
        inputShapesArr[i] = tilingData_.inputShapes[i];
        indexedStridesArr[i] = tilingData_.indexedStrides[i];
    }
    uint16_t indexedDimNum = static_cast<uint16_t>(tilingData_.indexedDimNum);
    uint16_t rowsFactor = static_cast<uint16_t>(rowsFactor_);
    uint16_t idxDtypeSize = sizeof(TIDX);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<TIDX> idxReg;          // 当前维度的索引值
        MicroAPI::RegTensor<TIDX> idxFusionReg;    // 累加的线性索引
        MicroAPI::RegTensor<TIDX> zeroReg;          // 零值寄存器，用于负索引比较

        for (uint16_t i = 0; i < repeatTimes; i++) {
            // 最后一轮可能不足 oneRepeatNum 个元素，调整 mask 避免处理无效数据
            uint32_t curRepeatNum = (i == repeatTimes - 1)
                ? (curRows - i * oneRepeatNum) : oneRepeatNum;
            MicroAPI::MaskReg maskReg = MicroAPI::UpdateMask<TIDX>(curRepeatNum);

            MicroAPI::Duplicate(idxFusionReg, static_cast<TIDX>(0), maskReg);
            // 初始化越界融合掩码为全 0（无越界），后续用 OR 累积
            MicroAPI::MaskReg crossFusionMask = MicroAPI::CreateMask<TIDX, MicroAPI::MaskPattern::ALLF>();
            MicroAPI::Duplicate(zeroReg, static_cast<TIDX>(0), maskReg);

            for (uint16_t k = 0; k < indexedDimNum; k++) {
                TIDX inputShape = static_cast<TIDX>(*(inputShapesArr + k));
                TIDX indexedStride = static_cast<TIDX>(*(indexedStridesArr + k));

                // 从 UB 加载第 k 个维度的索引
                // UB 布局：[dim0: rowsFactor 个][dim1: rowsFactor 个]...(这里的rowsFactor是不是得对齐)
                // 偏移 = k * rowsFactor_ + i * oneRepeatNum（元素单位 → 字节偏移）
                auto indicesAddrUpdate = indicesAddr + (k * rowsFactor_ + i * oneRepeatNum) * idxDtypeSize;
                MicroAPI::DataCopy(idxReg, indicesAddrUpdate, maskReg);

                // ---- 1. 负索引转正：idx < 0 → idx += inputShape[k] ----
                MicroAPI::MaskReg negMask;
                MicroAPI::Compare<TIDX, CMPMODE::LT>(negMask, idxReg, zeroReg, maskReg);    // idxReg小于0的用negMask标记为1
                MicroAPI::Adds(idxReg, idxReg, inputShape, negMask);

                // ---- 2. 越界检查：idx >= inputShape[k] → 标记为越界 ----
                // 0-based 索引，有效范围 [0, inputShape[k]-1]，等于 inputShape[k] 时也越界
                MicroAPI::MaskReg crossMask;
                MicroAPI::RegTensor<TIDX> dimSizeReg;
                MicroAPI::Duplicate(dimSizeReg, inputShape, maskReg);
                MicroAPI::Compare<TIDX, CMPMODE::GE>(crossMask, idxReg, dimSizeReg, maskReg);   // idxReg中大于等于shape维度的用crossMask标记为1
                // 任一维度越界即标记：用 OR 累积（而非 AND）
                MicroAPI::MaskOr(crossFusionMask, crossFusionMask, crossMask, maskReg);

                // ---- 3. 索引合一：idxFusion += idx * stride[k] ----
                // stride[k] 是输入张量第 k 维的步长，已由 Tiling 端计算好
                MicroAPI::Muls(idxReg, idxReg, indexedStride, maskReg);
                MicroAPI::Add(idxFusionReg, idxFusionReg, idxReg, maskReg);
            }

            // ---- 4. 所有维度处理完后，将越界位置标记为 -1 ----
            MicroAPI::Duplicate(idxFusionReg, static_cast<TIDX>(-1), crossFusionMask);
            auto linearIndexAddrUpdate = linearIndexAddr + i * oneRepeatNum * idxDtypeSize;
            MicroAPI::DataCopy(linearIndexAddrUpdate, idxFusionReg, maskReg);
        }
    }

    // 释放 indices buffer，归还双缓冲
    indicesQue_.FreeTensor(indicesLocal);
}

} // namespace IndexPutV2Simd

#endif // INDEX_PUT_V2_SIMD
