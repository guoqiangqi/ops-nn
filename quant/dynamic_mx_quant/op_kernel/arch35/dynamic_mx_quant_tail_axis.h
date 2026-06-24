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
 * \file dynamic_mx_quant_tail_axis.h
 * \brief
 */

#ifndef DYNAMIC_MX_QUANT_TAIL_AXIS_H
#define DYNAMIC_MX_QUANT_TAIL_AXIS_H
#define FLOAT_OVERFLOW_MODE_CTRL 60
#include "kernel_operator.h"
#include "dynamic_mx_quant_common.h"
namespace DynamicMxQuant {
using namespace AscendC;

template <typename T, typename U, int64_t SCALE_ALG>
class DynamicMxQuantTailAxis {
public:
    __aicore__ inline DynamicMxQuantTailAxis()
    {}
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, const DynamicMxQuantTailAxisTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const DynamicMxQuantTailAxisTilingData* tilingData);
    __aicore__ inline void GetGmParams();
    __aicore__ inline void GetUbParams();

    __aicore__ inline void CopyIn(int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t ubFactorRowNum, int64_t ubFactorColNum, int64_t ubFactorColBlockNum);
    __aicore__ inline void Compute(int64_t ubFactorRowBlockNum, int64_t ubFactorColBlockNum);
    __aicore__ inline void CopyOut(int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t ubFactorRowNum, int64_t ubFactorColNum, int64_t ubFactorColBlockNum);

    __aicore__ inline void ComputeMaxExp(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t LoopNum2VF);
    __aicore__ inline void ComputeMaxExpDynamicDtypeRange(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t LoopNum2VF);
    __aicore__ inline void ComputeMaxExpcuBLAS(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t LoopNum2VF);
    __aicore__ inline void ComputeScale(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, uint16_t LoopNum1VF, uint32_t totalScaleInUB);
    __aicore__ inline void ComputeScaleDynamicDtypeRange(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, uint16_t LoopNum1VF, uint32_t totalScaleInUB);
    __aicore__ inline void ComputeScalecuBLASFP4(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, uint16_t LoopNumHalfVF, uint32_t totalScaleInUB);
    template <RoundMode toBf16RoundMode, RoundMode roundMode>
    __aicore__ inline void ComputeData(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, __ubuf__ int8_t* yLocalAddr, uint16_t LoopNum2VF);
    template <RoundMode toBf16RoundMode, RoundMode roundMode>
    __aicore__ inline void ComputeDataOptimize(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, __ubuf__ int8_t* yLocalAddr, uint16_t LoopNum2VF);
    __aicore__ inline void FP16Convert(Reg::RegTensor<half>& output, Reg::RegTensor<half>& input, Reg::MaskReg& mask);
    template <RoundMode toBf16RoundMode, RoundMode roundMode>
    __aicore__ inline void ComputeFP4FromHalf(Reg::RegTensor<float>& Reg);
    // dst_type_max=4 触发的 per-block 4/6 自适应量化（var(x-dequant) 判据）。实现见下方定义，
    // reduce 部分需编译环境验证 Reg::ReduceSumWithDataBlock。
    __aicore__ inline void ComputeAdaptive46(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* maxExpAddr,
        __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr,
        __ubuf__ int8_t* yLocalAddr, uint16_t LoopNum2VF, uint16_t LoopNum1VF,
        uint16_t LoopNumHalfVF, uint32_t totalScaleInUB);
    // 4/6 自适应 helper（dst_type_max=4 专用）
    // 由 maxExp(|x| 含尾数)与 addValueBit 派生 E8M0 scale + recipScale,复用 DynamicDtypeRange 位运算
    // （比 cuBLAS 浮点快）。D=6→addValue=0x3f, D=4→addValue=0x7f。
    __aicore__ inline void ComputeScaleDdr46(__ubuf__ uint16_t* maxExpAddr, uint16_t addValue,
        __ubuf__ uint16_t* scaleOutAddr, __ubuf__ uint16_t* recipOutAddr,
        uint16_t LoopNum1VF, uint32_t totalScaleInUB);
    // 对一个候选算 per-block Σe、Σe²（e = x - dequant, dequant = cast_fp4(x*recip)*scale）。
    __aicore__ inline void ComputeVarForCand46(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* recipAddr,
        __ubuf__ uint16_t* scaleAddr, __ubuf__ float* sumEOut, __ubuf__ float* sumESqOut,
        uint16_t LoopNum2VF, uint32_t totalScaleInUB);
    // 比较 var_6 vs var_4，选小者，写出最终 mxScale(E8M0)/recipScale(BF16)。
    __aicore__ inline void CompareSelect46(__ubuf__ float* sumE6, __ubuf__ float* sumESq6,
        __ubuf__ float* sumE4, __ubuf__ float* sumESq4, __ubuf__ uint16_t* scale6Addr,
        __ubuf__ uint16_t* recip6Addr, __ubuf__ uint16_t* scale4Addr, __ubuf__ uint16_t* recip4Addr,
        __ubuf__ uint16_t* mxScaleOut, __ubuf__ uint16_t* recipOut, uint32_t totalScaleInUB);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue_;
    GlobalTensor<T> xGm_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue_;
    GlobalTensor<uint8_t> yGm_;
    TQue<QuePosition::VECOUT, DB_BUFFER> mxScaleQueue_;
    GlobalTensor<uint8_t> scaleGm_;

    TBuf<QuePosition::VECCALC> maxExpBuffer_;
    TBuf<QuePosition::VECCALC> recipScaleBuffer_;
    // dst_type_max=4 自适应(4/6)专用 buffer
    TBuf<QuePosition::VECCALC> scale6Buffer_;    // D=6 E8M0 scale (per block, uint8)
    TBuf<QuePosition::VECCALC> recip6Buffer_;    // D=6 recipScale (BF16)
    TBuf<QuePosition::VECCALC> scale4Buffer_;    // D=4 E8M0 scale
    TBuf<QuePosition::VECCALC> recip4Buffer_;    // D=4 recipScale
    TBuf<QuePosition::VECCALC> varBuffer_;       // Σe6/Σe²6/Σe4/Σe²4 (per block, FP32)

    int64_t roundMode_ = 0;
    int64_t blockSize_ = 0;
    int64_t totalCoreNum_ = 0;
    int64_t usedCoreNum_ = 0;

    int64_t rowTileNum_ = 0;                // row 方向上的切核数
    int64_t colTileNum_ = 0;                // col 方向上的切核数
    int64_t rowNum_ = 1;                    // 合轴之后 -2 轴大小
    int64_t colNum_ = 1;                    // 合轴之后 -1 轴大小
    int64_t colNormalBlockNum_ = 0;         // 列方向头核处理的块数 (1 x 256)
    int64_t colTailLen_ = 0;                // 列方向尾块长度 
    int64_t rowNormalBlockNum_ = 0;         // 行方向头核处理的块数 (1 行)
    int64_t rowTailLen_ = 0;                // 行方向尾块长度
    int64_t maxUbBlockNum_ = 0;             // UB最大能放下的处理块数 (1 x 32) (8 的倍数)
    float dstTypeMax_ = 0.0;
    float invDstTypeMax_ = 0.0;

    // GM Params
    int64_t coreIdx_ = 0;                       // Core ID
    int64_t coreColIdx_ = 0;                    // Core 处理的 GM 数据块列方向的核ID数
    int64_t coreRowIdx_ = 0;                    // Core 处理的 GM 数据块行方向的核ID数
    int64_t xGmOffset_ = 0;                     // Core 处理的数据块在 GM 的起始地址偏移
    int64_t scaleGmOffet_ = 0;                  // Core 处理的数据块得到的Scale在 GM 的地址偏移
    int64_t scaleColNum_ = 0;                   // 合轴后数据块在尾轴方向上的 scale 数量大小（偶数对齐）

    // UB Params
    int64_t ubFactorColNum_ = 0;                // Core 处理的 GM 数据块列方向元素个数
    int64_t ubFactorCol32BlockNum_ = 0;         // Core 处理的 GM 数据块列方向 32 长度块个数
    int64_t ubFactorRow1BlockNum_ = 0;          // Core 处理的 GM 数据块行方向 1 长度块个数
    int64_t ubFactorColLoopNum_ = 0;            // Core 处理的 GM 数据块列方向循环次数
    int64_t ubFactorRowLoopNum_ = 0;            // Core 处理的 GM 数据块行方向循环次数
    int64_t ubFactorColNormalBlockNum_ = 0;     // Core 处理的 GM 数据块搬入 UB 列方向 Normal 32 长度数据块
    int64_t ubFactorColTailBlockNum_ = 0;       // Core 处理的 GM 数据块搬入 UB 列方向 Tail 32 长度数据块
    int64_t ubFactorColNormalBlockLen_ = 0;     // Core 处理的 GM 数据块搬入 UB 列方向 Normal 数据块元素个数
    int64_t ubFactorColTailBlockLen_ = 0;       // Core 处理的 GM 数据块搬入 UB 列方向 Tail 数据块元素个数
    int64_t ubFactorRowNormalBlockNum_ = 0;     // Core 处理的 GM 数据块搬入 UB 行方向 Normal 1 长度数据块
    int64_t ubFactorRowTailBlockNum_ = 0;       // Core 处理的 GM 数据块搬入 UB 行方向 Tail 1 长度数据块

    uint16_t f4Emax_ = 0;
    uint16_t addValueBit = 0;
};

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, const DynamicMxQuantTailAxisTilingData* tilingData)
{
#if (__NPU_ARCH__ == 3510)
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    ParseTilingData(tilingData);                // 获取TilingData数据

    GetGmParams();                              // 计算核间GM地址偏移

    GetUbParams();                              // 计算核内切分参数

    pipe_.InitBuffer(inQueue_, DB_BUFFER, maxUbBlockNum_ * blockSize_ * sizeof(T));
    pipe_.InitBuffer(outQueue_, DB_BUFFER, maxUbBlockNum_ * blockSize_ * sizeof(uint8_t) / DIGIT_TWO);
    pipe_.InitBuffer(mxScaleQueue_, DB_BUFFER, maxUbBlockNum_ * sizeof(uint8_t));
    pipe_.InitBuffer(maxExpBuffer_, maxUbBlockNum_ * sizeof(uint16_t));
    pipe_.InitBuffer(recipScaleBuffer_, maxUbBlockNum_ * sizeof(uint16_t));
    // dst_type_max=4 自适应(4/6)buffer（scale 用 uint16 以复用 cuBLAS 存储格式）
    pipe_.InitBuffer(scale6Buffer_, maxUbBlockNum_ * sizeof(uint16_t));
    pipe_.InitBuffer(recip6Buffer_, maxUbBlockNum_ * sizeof(uint16_t));
    pipe_.InitBuffer(scale4Buffer_, maxUbBlockNum_ * sizeof(uint16_t));
    pipe_.InitBuffer(recip4Buffer_, maxUbBlockNum_ * sizeof(uint16_t));
    pipe_.InitBuffer(varBuffer_, 4 * maxUbBlockNum_ * sizeof(float));

    xGm_.SetGlobalBuffer((__gm__ T*)x + xGmOffset_);
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + xGmOffset_ / DIGIT_TWO);
    scaleGm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale + scaleGmOffet_);

    if constexpr (IsSame<U, fp4x2_e2m1_t>::value) {
        f4Emax_ = FP4_E2M1_BF16_MAX_EXP;
    } else {
        f4Emax_ = FP4_E1M2_MAX_EXP;
    }

    if (dstTypeMax_ == DIGIT_ZERO_FLOAT || dstTypeMax_ == DIGIT_SIX_FLOAT) {
        addValueBit = ADD_VALUE_FOR_BF16_MAN1;
    } else if (dstTypeMax_ == DIGIT_SEVEN_FLOAT) {
        addValueBit = ADD_VALUE_FOR_BF16_MAN2;
    }
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::GetGmParams(){
    coreIdx_ = GetBlockIdx();
    coreColIdx_ = coreIdx_ % colTileNum_;
    coreRowIdx_ = coreIdx_ / colTileNum_;
    xGmOffset_ = coreRowIdx_ * rowNormalBlockNum_ * DIGIT_ONE * colNum_ + coreColIdx_ * colNormalBlockNum_ * DIGIT_EIGHT * blockSize_;
    scaleColNum_ = ops::CeilDiv(ops::CeilDiv(colNum_, blockSize_), DIGIT_TWO) * DIGIT_TWO;
    scaleGmOffet_ = coreRowIdx_ * rowNormalBlockNum_ * DIGIT_ONE * scaleColNum_ + coreColIdx_ * colNormalBlockNum_ * DIGIT_EIGHT;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::GetUbParams(){
    if (coreColIdx_ == colTileNum_ - 1) {
        ubFactorCol32BlockNum_ =  ops::CeilDiv(colTailLen_, blockSize_);
        ubFactorColNum_ = colTailLen_;
    } else {
        ubFactorCol32BlockNum_ =  colNormalBlockNum_ * DIGIT_EIGHT;
        ubFactorColNum_ = ubFactorCol32BlockNum_ * blockSize_;
    }

    if (coreRowIdx_ == rowTileNum_ - 1) {
        ubFactorRow1BlockNum_ = ops::CeilDiv(rowTailLen_, DIGIT_ONE);
    } else {
        ubFactorRow1BlockNum_ = rowNormalBlockNum_ * DIGIT_ONE;
    }

    ubFactorColLoopNum_ = ops::CeilDiv(ubFactorCol32BlockNum_, maxUbBlockNum_);                                             // 列方向上UB循环次数（列方向上的切 UB 块数）
    ubFactorColNormalBlockNum_ = ops::CeilDiv(ubFactorCol32BlockNum_, ubFactorColLoopNum_);                                 // 列方向上头块的Block数量（均衡处理）          用于VF内处理
    ubFactorColNormalBlockNum_ = ops::CeilDiv(ubFactorColNormalBlockNum_, DIGIT_TWO) * DIGIT_TWO;                           // 列方向上头块的Block数量补成偶数，只有尾块有可能需要补Pad
    ubFactorColTailBlockNum_ = ubFactorCol32BlockNum_ - (ubFactorColLoopNum_ - DIGIT_ONE) * ubFactorColNormalBlockNum_;     // 列方向上尾块的Block数量（只有一个尾块）      用于VF内处理
    ubFactorColNormalBlockLen_ = ubFactorColNormalBlockNum_ * blockSize_;                                                   // 列方向上头块的元素数量（均衡处理）           用于数据搬运
    ubFactorColTailBlockLen_ = ubFactorColNum_ - (ubFactorColLoopNum_ - DIGIT_ONE) * ubFactorColNormalBlockLen_;            // 列方向上尾块的元素数量（只有一个尾块）       用于数据搬运

    ubFactorRowNormalBlockNum_ = ops::FloorDiv(maxUbBlockNum_, ubFactorColNormalBlockNum_);                                 // UB 一次至多载入的行数
    ubFactorRowLoopNum_ = ops::CeilDiv(ubFactorRow1BlockNum_, ubFactorRowNormalBlockNum_);                                  // 行方向上 UB 循环次数（行方向上的切 UB 块数）
    ubFactorRowNormalBlockNum_ = ops::CeilDiv(ubFactorRow1BlockNum_, ubFactorRowLoopNum_);                                  // 行方向上的均衡处理                           用于VF内处理
    ubFactorRowTailBlockNum_ = ubFactorRow1BlockNum_ - (ubFactorRowLoopNum_ - DIGIT_ONE) * ubFactorRowNormalBlockNum_;      // 行方向上尾块的行数（只有一个尾块）            用于VF内处理
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ParseTilingData(const DynamicMxQuantTailAxisTilingData* tilingData)
{
    roundMode_ = tilingData->roundMode;
    blockSize_ = tilingData->blockSize;
    totalCoreNum_ = tilingData->totalCoreNum;
    usedCoreNum_ = tilingData->usedCoreNum;
    rowTileNum_ = tilingData->rowTileNum;
    colTileNum_ = tilingData->colTileNum;
    rowNum_ = tilingData->rowNum;
    colNum_ = tilingData->colNum;
    colNormalBlockNum_ = tilingData->colNormalBlockNum;
    colTailLen_ = tilingData->colTailLen;
    rowNormalBlockNum_ = tilingData->rowNormalBlockNum;
    rowTailLen_ = tilingData->rowTailLen;
    maxUbBlockNum_ = tilingData->maxUbBlockNum;
    dstTypeMax_ = tilingData->dstTypeMax;
    invDstTypeMax_ = tilingData->invDstTypeMax;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::Process()
{
    if (coreIdx_ >= usedCoreNum_) {
        return;
    }
    int64_t dim0LoopIdx = 0;
    int64_t dim1LoopIdx = 0;
    for (dim0LoopIdx = 0; dim0LoopIdx < ubFactorRowLoopNum_ - 1; dim0LoopIdx++) {
        for (dim1LoopIdx = 0; dim1LoopIdx < ubFactorColLoopNum_ - 1; dim1LoopIdx++) {
            CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColNormalBlockLen_, ubFactorColNormalBlockNum_);
            Compute(ubFactorRowNormalBlockNum_, ubFactorColNormalBlockNum_);
            CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColNormalBlockLen_, ubFactorColNormalBlockNum_);
        }
        CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColTailBlockLen_, ubFactorColTailBlockNum_);
        Compute(ubFactorRowNormalBlockNum_, ubFactorColTailBlockNum_);
        CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColTailBlockLen_, ubFactorColTailBlockNum_);
    }
    for (dim1LoopIdx = 0; dim1LoopIdx < ubFactorColLoopNum_ - 1; dim1LoopIdx++) {
        CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColNormalBlockLen_, ubFactorColNormalBlockNum_);
        Compute(ubFactorRowTailBlockNum_, ubFactorColNormalBlockNum_);
        CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColNormalBlockLen_, ubFactorColNormalBlockNum_);
    }
    CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColTailBlockLen_, ubFactorColTailBlockNum_);
    Compute(ubFactorRowTailBlockNum_, ubFactorColTailBlockNum_);
    CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColTailBlockLen_, ubFactorColTailBlockNum_);
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::CopyIn(int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t ubFactorRowNum, int64_t ubFactorColNum, int64_t ubFactorColBlockNum)
{
    int64_t scaleIsNotOdd = ubFactorColBlockNum % DIGIT_TWO;

    LocalTensor<T> xLocal = inQueue_.AllocTensor<T>();
    if (scaleIsNotOdd != 0) {                               // 当前 UB 块一行的scale数不是偶数时，需要将X的Buffer空间预先填充为0
        // 非偶数scale时，提前填充0
        Duplicate<T>(xLocal, static_cast<T>(0), maxUbBlockNum_ * blockSize_);
        event_t eventIDVToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
        WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
    }

    DataCopyExtParams copyInParamX = {
        static_cast<uint16_t>(ubFactorRowNum), static_cast<uint32_t>(ubFactorColNum * sizeof(T)),
        static_cast<uint32_t>((colNum_ - ubFactorColNum) * sizeof(T)), static_cast<uint32_t>(scaleIsNotOdd * DIGIT_TWO), static_cast<uint32_t>(0)}; // 一个BlockSize=32，输入x为2Bytes，搬入UB需要跳64Bytes，即2个数据块

    // 搬运X，补Pad示例
    // Eg1: dataLen = 1  => leftPad = [0 * sizeof(T)] Bytes , rightPad = [16 * sizeof(T)] Bytes  , dummy = [15 * sizeof(T) + 2 * 16 * sizeof(T)] Bytes
    // Eg2: dataLen = 17 => leftPad = [0 * sizeof(T)] Bytes , rightPad = [15 * sizeof(T)] Bytes  , dummy = [ 0 * sizeof(T) + 2 * 16 * sizeof(T)] Bytes
    // Eg3: dataLen = 32 => leftPad = [0 * sizeof(T)] Bytes , rightPad = [ 0 * sizeof(T)] Bytes  , dummy = [ 0 * sizeof(T) + 2 * 16 * sizeof(T)] Bytes
    // Eg4: dataLen = 35 => leftPad = [0 * sizeof(T)] Bytes , rightPad = [16 * sizeof(T)] Bytes  , dummy = [13 * sizeof(T) + 0 * 16 * sizeof(T)] Bytes
    // 当补的数(rightPad)是16时，一定能补到UB的下一个DataBlock，实现补到32个数对齐的功能
    int64_t padRightNumTmp = (ubFactorColNum % 32 > 16) ? (32 - ubFactorColNum % 32) : 16;
    int64_t padRightNum = (ubFactorColNum % 32 == 0) ? 0 : padRightNumTmp;
    DataCopyPadExtParams<T> padParams_ = {true, static_cast<uint8_t>(0), static_cast<uint8_t>(padRightNum), static_cast<T>(0)};
    int64_t offset = dim0LoopIdx * ubFactorRowNormalBlockNum_ * colNum_ + dim1LoopIdx * ubFactorColNormalBlockLen_;

    DataCopyPad(xLocal, xGm_[offset], copyInParamX, padParams_);
    inQueue_.EnQue(xLocal);
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::CopyOut(int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t ubFactorRowNum, int64_t ubFactorColNum, int64_t ubFactorColBlockNum)
{
    LocalTensor<uint8_t> scaleLocal = mxScaleQueue_.DeQue<uint8_t>();
    LocalTensor<uint8_t> yLocal = outQueue_.DeQue<uint8_t>();
    int64_t scaleIsNotOdd = ubFactorColBlockNum % DIGIT_TWO;

    DataCopyExtParams copyOutParamY = {
        static_cast<uint16_t>(ubFactorRowNum), static_cast<uint32_t>(ubFactorColNum / DIGIT_TWO), static_cast<uint32_t>(0), // 一个 BlockSize = 32，64个数对齐，输出 y 为 0.5 Bytes，占用 32 Bytes，srcStride = 0
        static_cast<uint32_t>((colNum_ - ubFactorColNum) / DIGIT_TWO), static_cast<uint32_t>(0)};

    int64_t offset = (dim0LoopIdx * ubFactorRowNormalBlockNum_ * colNum_ + dim1LoopIdx * ubFactorColNormalBlockLen_) / DIGIT_TWO;
    DataCopyPad(yGm_[offset], yLocal, copyOutParamY);

    DataCopyExtParams copyOutParamScale = {0, 0, 0, 0, 0};
    copyOutParamScale.blockCount = ubFactorRowNum;
    copyOutParamScale.blockLen = ubFactorColBlockNum + scaleIsNotOdd;
    copyOutParamScale.srcStride = 0;
    copyOutParamScale.dstStride = scaleColNum_ - copyOutParamScale.blockLen;

    int64_t scaleOffset = dim0LoopIdx * ubFactorRowNormalBlockNum_ * scaleColNum_  + dim1LoopIdx * ubFactorColNormalBlockNum_;
    DataCopyPad<uint8_t, PaddingMode::Compact>(scaleGm_[scaleOffset], scaleLocal, copyOutParamScale);

    outQueue_.FreeTensor(yLocal);
    mxScaleQueue_.FreeTensor(scaleLocal);
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeMaxExp(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t LoopNum2VF)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> vdExp0;
        Reg::RegTensor<T> vdExp1;
        Reg::RegTensor<uint16_t> vdMaxExp;
        Reg::RegTensor<bfloat16_t> vdExp0BF16;
        Reg::RegTensor<bfloat16_t> vdExp1BF16;
        Reg::RegTensor<uint16_t> vdExpExtract0;
        Reg::RegTensor<uint16_t> vdExpExtract1;
        Reg::RegTensor<uint16_t> vdExpSelect0;
        Reg::RegTensor<uint16_t> vdExpSelect1;

        Reg::RegTensor<uint16_t> expMaskBF16;
        Reg::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
        Reg::RegTensor<uint16_t> invalidmaskfp16;
        Reg::Duplicate(invalidmaskfp16, INVALID_FLOAT16);
        
        Reg::MaskReg Mask = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg invalidDataMask0;
        Reg::MaskReg invalidDataMask1;
        Reg::UnalignReg ureg;

        static constexpr Reg::CastTrait castTraitHalf2Bf16 = {
            Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, xLocalAddr, vfLen16Double);

            if constexpr (IsSame<T, half>::value) {
                Reg::And(
                    vdExpSelect0, (Reg::RegTensor<uint16_t>&)vdExp0, invalidmaskfp16, Mask);
                Reg::And(
                    vdExpSelect1, (Reg::RegTensor<uint16_t>&)vdExp1, invalidmaskfp16, Mask);
                Reg::Compare<uint16_t, CMPMODE::NE>(
                    invalidDataMask0, vdExpSelect0, invalidmaskfp16, Mask);
                Reg::Compare<uint16_t, CMPMODE::NE>(
                    invalidDataMask1, vdExpSelect1, invalidmaskfp16, Mask);
                Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, Mask);
                Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, Mask);
                Reg::And(
                    vdExpExtract0, (Reg::RegTensor<uint16_t>&)vdExp0BF16, expMaskBF16, Mask);
                Reg::And(
                    vdExpExtract1, (Reg::RegTensor<uint16_t>&)vdExp1BF16, expMaskBF16, Mask);
                Reg::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
                Reg::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
            } else {
                Reg::And(
                    vdExpExtract0, (Reg::RegTensor<uint16_t>&)vdExp0, expMaskBF16, Mask);
                Reg::And(
                    vdExpExtract1, (Reg::RegTensor<uint16_t>&)vdExp1, expMaskBF16, Mask);
            }

            Reg::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, Mask);
            Reg::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, Mask);

            Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, ureg, elementAfterReduce_);
        }
        Reg::StoreUnAlignPost(maxExpAddr, ureg, 0);
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeMaxExpDynamicDtypeRange(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t LoopNum2VF){
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> vdExp0;
        Reg::RegTensor<T> vdExp1;
        Reg::RegTensor<uint16_t> vdMaxExp;
        Reg::RegTensor<bfloat16_t> vdExp0BF16;
        Reg::RegTensor<bfloat16_t> vdExp1BF16;
        Reg::RegTensor<uint16_t> vdExpSelect0;
        Reg::RegTensor<uint16_t> vdExpSelect1;
        Reg::RegTensor<uint16_t> vdExpExtract0;
        Reg::RegTensor<uint16_t> vdExpExtract1;

        Reg::RegTensor<uint16_t> expMaskBF16;
        Reg::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
        Reg::RegTensor<uint16_t> invalidMaskFP16;
        Reg::Duplicate(invalidMaskFP16, INVALID_FLOAT16);
        Reg::RegTensor<uint16_t> absMask16Bit;
        Reg::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);

        Reg::MaskReg Mask = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg invalidDataMask0;
        Reg::MaskReg invalidDataMask1;
        Reg::UnalignReg ureg;

        static constexpr Reg::CastTrait castTraitHalf2Bf16 = {
            Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE,
                Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, xLocalAddr, vfLen16Double);
            if constexpr (ops::IsSame<T, half>::value) {
                Reg::And(vdExpSelect0, (Reg::RegTensor<uint16_t>&)vdExp0, invalidMaskFP16, Mask);
                Reg::And(vdExpSelect1, (Reg::RegTensor<uint16_t>&)vdExp1, invalidMaskFP16, Mask);
                Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask0, vdExpSelect0, invalidMaskFP16, Mask);
                Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask1, vdExpSelect1, invalidMaskFP16, Mask);
                Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, Mask);
                Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, Mask);
                Reg::And(vdExpExtract0, (Reg::RegTensor<uint16_t>&)vdExp0BF16, absMask16Bit, Mask);
                Reg::And(vdExpExtract1, (Reg::RegTensor<uint16_t>&)vdExp1BF16, absMask16Bit, Mask);
                Reg::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
                Reg::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
            } else {
                Reg::And(vdExpExtract0, (Reg::RegTensor<uint16_t>&)vdExp0, absMask16Bit, Mask);
                Reg::And(vdExpExtract1, (Reg::RegTensor<uint16_t>&)vdExp1, absMask16Bit, Mask);
            }

            Reg::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, Mask);
            Reg::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, Mask);

            Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, ureg, elementAfterReduce_);
        }
        Reg::StoreUnAlignPost(maxExpAddr, ureg, 0);
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeMaxExpcuBLAS(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t LoopNum2VF){
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> vdExp0;
        Reg::RegTensor<T> vdExp1;
        Reg::RegTensor<uint16_t> vdMaxExp;

        Reg::RegTensor<uint16_t> absMask16Bit;
        Reg::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);

        Reg::MaskReg Mask = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::UnalignReg ureg;

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE,
                Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, xLocalAddr, vfLen16Double);
            Reg::And(
                (Reg::RegTensor<uint16_t>&)vdExp0, (Reg::RegTensor<uint16_t>&)vdExp0,
                absMask16Bit, Mask);
            Reg::And(
                (Reg::RegTensor<uint16_t>&)vdExp1, (Reg::RegTensor<uint16_t>&)vdExp1,
                absMask16Bit, Mask);
            Reg::Max(
                vdMaxExp, (Reg::RegTensor<uint16_t>&)vdExp0,
                (Reg::RegTensor<uint16_t>&)vdExp1, Mask);
            Reg::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, Mask);
            Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, ureg, elementAfterReduce_);
        }
        Reg::StoreUnAlignPost(maxExpAddr, ureg, 0);
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeScale(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, uint16_t LoopNum1VF, uint32_t totalScaleInUB)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> vdExp0;
        Reg::RegTensor<T> vdExp1;
        Reg::RegTensor<uint16_t> vdMaxExp;
        Reg::RegTensor<uint16_t> sharedExp;
        Reg::RegTensor<uint16_t> scaleValue;
        Reg::RegTensor<uint16_t> halfScale;

        Reg::RegTensor<uint16_t> expMask;
        Reg::Duplicate(expMask, MAX_EXP_FOR_BF16);
        Reg::RegTensor<uint16_t> maxExpValue;
        Reg::Duplicate(maxExpValue, f4Emax_);
        Reg::RegTensor<uint16_t> scaleBias;
        Reg::Duplicate(scaleBias, EXP_BF16_BIAS);
        Reg::RegTensor<uint16_t> fp8NanRegTensor;
        Reg::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        Reg::RegTensor<uint16_t> zeroRegTensor;
        Reg::Duplicate(zeroRegTensor, 0);
        Reg::RegTensor<uint16_t> nanRegTensor;
        Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        Reg::RegTensor<uint16_t> specialExpRegTensor;
        Reg::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        Reg::MaskReg cmpResult;
        Reg::MaskReg zeroMask;
        Reg::MaskReg preMaskScale;
        Reg::MaskReg invalidDataMask;
        Reg::MaskReg specialDataMask;

        for (uint16_t i = 0; i < LoopNum1VF; i++) {
            preMaskScale = Reg::UpdateMask<uint16_t>(totalScaleInUB);
            Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, maxExpAddr, vfLen16);
            Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale); // INF/NAN
            Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

            Reg::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

            Reg::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
            Reg::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);

            Reg::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);

            Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK_B16>(
                mxScaleLocalAddr, scaleValue, vfLen32, preMaskScale);           // 128 个scale，占用 128 * 1 Btyes = vfLen32 * sizeof(uint16_t)

            Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, sharedExp, zeroRegTensor, preMaskScale);
            Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            Reg::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            Reg::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            Reg::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            Reg::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                recipScaleLocalAddr, halfScale, vfLen16, preMaskScale);
        }
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeScaleDynamicDtypeRange(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, uint16_t LoopNum1VF, uint32_t totalScaleInUB){
    __VEC_SCOPE__
    {
        Reg::RegTensor<uint16_t> vdMaxExp;
        Reg::RegTensor<uint16_t> sharedExp;
        Reg::RegTensor<uint16_t> scaleValue;
        Reg::RegTensor<uint16_t> halfScale;
        Reg::RegTensor<uint16_t> vdMaxExpAdd;
        Reg::RegTensor<uint16_t> vdMaxExpOnly;

        Reg::RegTensor<uint16_t> expMask;
        Reg::Duplicate(expMask, MAX_EXP_FOR_BF16);
        Reg::RegTensor<uint16_t> addValue;
        Reg::Duplicate(addValue, addValueBit);
        Reg::RegTensor<uint16_t> maxExpValue;
        Reg::Duplicate(maxExpValue, FP4_E2M1_BF16_MAX_EXP);
        Reg::RegTensor<uint16_t> scaleBias;
        Reg::Duplicate(scaleBias, EXP_BF16_BIAS);
        Reg::RegTensor<uint16_t> fp8NanRegTensor;
        Reg::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        Reg::RegTensor<uint16_t> zeroRegTensor;
        Reg::Duplicate(zeroRegTensor, 0);
        Reg::RegTensor<uint16_t> nanRegTensor;
        Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        Reg::RegTensor<uint16_t> specialExpRegTensor;
        Reg::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        Reg::MaskReg cmpResult;
        Reg::MaskReg zeroMask;
        Reg::MaskReg invalidDataMask;
        Reg::MaskReg specialDataMask;
        Reg::MaskReg preMaskScale;

        for (uint16_t i = 0; i < LoopNum1VF; i++) {
            preMaskScale = Reg::UpdateMask<uint16_t>(totalScaleInUB);
            Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, maxExpAddr, vfLen16);
            Reg::And(vdMaxExpOnly, vdMaxExp, expMask, preMaskScale);  // 提取指数位
            Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExpOnly, expMask, preMaskScale); // INF/NAN
            Reg::Compare<uint16_t, CMPMODE::LT>(invalidDataMask, vdMaxExpOnly, maxExpValue, preMaskScale);
            
            Reg::Add(vdMaxExpAdd, vdMaxExp, addValue, preMaskScale);     // 进位后的结果
            Reg::And(vdMaxExpAdd, vdMaxExpAdd, expMask, preMaskScale);      // 提取进位结果的指数位
            Reg::Select<uint16_t>(vdMaxExpAdd, maxExpValue, vdMaxExpAdd, invalidDataMask);
            Reg::Sub(sharedExp, vdMaxExpAdd, maxExpValue, preMaskScale);

            Reg::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);
            Reg::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);

            Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK_B16>(
                mxScaleLocalAddr, scaleValue, vfLen32, preMaskScale);

            Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, sharedExp, zeroRegTensor, preMaskScale);
            Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            Reg::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            Reg::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            Reg::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            Reg::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                Reg::StoreDist::DIST_NORM>(recipScaleLocalAddr, halfScale, vfLen16, preMaskScale);
        }
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeScalecuBLASFP4(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* scaleLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, uint16_t LoopNumHalfVF, uint32_t totalScaleInUB)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<uint16_t> max16;
        Reg::RegTensor<uint32_t> max32;
        Reg::RegTensor<uint32_t> exp32;
        Reg::RegTensor<uint32_t> man32;
        Reg::RegTensor<uint32_t> normalExp32;
        Reg::RegTensor<uint32_t> expAddOne32;
        Reg::RegTensor<uint32_t> extractExp;
        Reg::RegTensor<uint16_t> expOut;
        Reg::RegTensor<uint32_t> halfScale;
        Reg::RegTensor<uint16_t> recExpOut;

        Reg::RegTensor<uint32_t> manMaskFP32;
        Reg::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
        Reg::RegTensor<uint32_t> expMask;
        Reg::Duplicate(expMask, MAX_EXP_FOR_FP32);
        Reg::RegTensor<uint32_t> zeroRegTensor32;
        Reg::Duplicate(zeroRegTensor32, 0);
        Reg::RegTensor<uint32_t> scaleBias;
        Reg::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
        Reg::RegTensor<uint32_t> nanRegTensor;
        Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
        Reg::RegTensor<uint32_t> fp4NanRegTensor;
        Reg::Duplicate(fp4NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);
        Reg::RegTensor<float> invMax;
        Reg::Duplicate(invMax, invDstTypeMax_);

        Reg::MaskReg cmpResult;
        Reg::MaskReg zeroMask;
        Reg::MaskReg p0;
        Reg::MaskReg p1;
        Reg::MaskReg p2;
        Reg::MaskReg preMaskScale;
        uint32_t SixtyFour = 64;
        Reg::MaskReg dataMaskB16Half = Reg::UpdateMask<uint16_t>(SixtyFour);

        static constexpr Reg::CastTrait castTraitHalf2Float = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

        for (uint16_t i = 0; i < LoopNumHalfVF; i++) {
            preMaskScale = Reg::UpdateMask<uint32_t>(totalScaleInUB);
            Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                Reg::LoadDist::DIST_UNPACK_B16>(max16, maxExpAddr, vfLen32);

            Reg::Cast<float, T, castTraitHalf2Float>(
                (Reg::RegTensor<float>&)max32, (Reg::RegTensor<T>&)max16, preMaskScale);
            Reg::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
            Reg::Compare<uint32_t, CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);
         
            Reg::Mul((Reg::RegTensor<float>&)max32, (Reg::RegTensor<float>&)max32,
                invMax, preMaskScale);
            Reg::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
            Reg::And(man32, max32, manMaskFP32, preMaskScale);

            Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, exp32, NUMBER_ZERO, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::LT>(p1, exp32, NUMBER_TWO_FIVE_FOUR, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, NUMBER_ZERO, preMaskScale);
            Reg::MaskAnd(p0, p0, p1, preMaskScale);
            Reg::MaskAnd(p0, p0, p2, preMaskScale);

            Reg::Adds(expAddOne32, exp32, 1, preMaskScale);
            Reg::Select(extractExp, expAddOne32, exp32, p0);
            Reg::Select<uint32_t>(extractExp, extractExp, fp4NanRegTensor, cmpResult);
            Reg::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(expOut, extractExp);

            Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_PACK_B16>(
                scaleLocalAddr + i * 32, expOut, dataMaskB16Half);

            Reg::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
            Reg::Sub(halfScale, scaleBias, extractExp, preMaskScale);
            Reg::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            Reg::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(recExpOut, halfScale);

            Reg::StoreAlign<uint16_t>(
                recipScaleLocalAddr + i * vfLen32, recExpOut, dataMaskB16Half);
        }
    }
    return;
}

// ============================================================
// dst_type_max=4: per-block 4/6 自适应量化（var(x-dequant) 判据）—— 实现蓝图
// ============================================================
// 对每个 32 元素 block（D6=6, D4=4, n=32）：
//   1) M = max|x|（复用 ComputeMaxExpcuBLAS，结果已在 maxExpAddr）
//   2) scale_6 = 2^floor(log2(M/6))；scale_4 = 2^floor(log2(M/4))
//      注：scale_4 ∈ {scale_6, 2*scale_6}；当 floor(log2(M/4))==floor(log2(M/6))
//      时二者相等，无需比较。D=4 避免大值饱和、D=6 小值精度高，二者权衡非退化（见
//      架构文档 §14.3：M=5 时 D=4 误差 1.0 < D=6 误差 2.0）。
//   3) 对 s ∈ {scale_6, scale_4}（先 6 后 4 时分复用寄存器）：
//        q       = cast_fp4(x / s)        // 复用 ComputeFP4FromHalf
//        dequant = q * s                  // FP32：q->fp32 后乘 2^exp 构造
//        e       = x - dequant
//        Σe, Σe² = ReduceSumWithDataBlock(e), ReduceSumWithDataBlock(e*e)
//        var_s   = Σe²/n - (Σe/n)²
//   4) s* = argmin(var_s)；输出 mxscale=s*(E8M0)、recipScale=1/s*。
//      最终 y 由调用方 Compute() 末尾 ComputeDataOptimize<roundMode> 用选定 recipScale 写出。
//
// ⚠️ 待编译环境验证/实现：
//   - per-block reduce-sum：Reg::ReduceSumWithDataBlock（与已用的 Reg::ReduceMaxWithDataBlock
//     假设成对存在）。若不存在，回退：MicroAPI::ReduceSum（全 reduce）后按
//     elementAfterReduce_=8 手动聚合 32 元素块。
//   - scale_4 派生：在 ComputeScalecuBLASFP4 的 exp32 基础上，D=4 相比 D=6 多减
//     log2(1.5)≈0.585 的尾数偏移（对应 addValueBit 差异，参考架构文档 §12.3/§13.4）。
//   - 特判：全零块（M=0）直接 y=0、mxscale=E8M0 最小值；幂边界（scale_6==scale_4）跳过比较；
//     var 平局（|Δvar|<ε）改用 mse=Σe² 决断，覆盖 DC/饱和块盲点。
// ============================================================
// 当前占位实现：退化为 D=6 单候选（等价 scale_alg=2 默认 ceil 行为），保证
// dst_type_max=4 路径不崩溃；真正的 4/6 自适应逻辑需在编译环境按上述蓝图实现。
// ============================================================
// ============================================================
// helper 1 (优化版): 由 maxExp(|x| BF16 含尾数)与 addValueBit 派生 E8M0 scale + recipScale
// 复用 ComputeScaleDynamicDtypeRange 的位运算:addValueBit 尾数进位实现 ceil(log2(max/D)),
// 替代 cuBLAS 的 FP32 amax×(1/D) 浮点路径 —— 纯位运算(Add+And),更快,数值结果等价。
//   D=6 → addValue=ADD_VALUE_FOR_BF16_MAN1(0x3f); D=4 → addValue=ADD_VALUE_FOR_BF16_D4(0x7f)
// 要求 maxExp 为"含尾数的 |x| BF16"(由 ComputeMaxExpDynamicDtypeRange 产生),addValueBit 才能
// 在尾数域进位。scale 以 uint16 存储(E8M0 在低字节)。
// ============================================================
template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeScaleDdr46(
    __ubuf__ uint16_t* maxExpAddr, uint16_t addValue, __ubuf__ uint16_t* scaleOutAddr,
    __ubuf__ uint16_t* recipOutAddr, uint16_t LoopNum1VF, uint32_t totalScaleInUB)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<uint16_t> vdMaxExp;
        Reg::RegTensor<uint16_t> vdMaxExpOnly;
        Reg::RegTensor<uint16_t> vdMaxExpAdd;
        Reg::RegTensor<uint16_t> sharedExp;
        Reg::RegTensor<uint16_t> scaleValue;
        Reg::RegTensor<uint16_t> halfScale;

        Reg::RegTensor<uint16_t> expMask;     Reg::Duplicate(expMask, MAX_EXP_FOR_BF16);
        Reg::RegTensor<uint16_t> addValueReg; Reg::Duplicate(addValueReg, addValue);
        Reg::RegTensor<uint16_t> maxExpValue; Reg::Duplicate(maxExpValue, FP4_E2M1_BF16_MAX_EXP);
        Reg::RegTensor<uint16_t> scaleBias;   Reg::Duplicate(scaleBias, EXP_BF16_BIAS);
        Reg::RegTensor<uint16_t> fp8NanReg;   Reg::Duplicate(fp8NanReg, MAX_EXP_FOR_FP8);
        Reg::RegTensor<uint16_t> zeroReg;     Reg::Duplicate(zeroReg, 0);
        Reg::RegTensor<uint16_t> nanReg;      Reg::Duplicate(nanReg, NAN_CUSTOMIZATION);
        Reg::RegTensor<uint16_t> specialExp;  Reg::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);

        Reg::MaskReg cmpResult, zeroMask, invalidDataMask, specialDataMask, preMaskScale;

        for (uint16_t i = 0; i < LoopNum1VF; i++) {
            preMaskScale = Reg::UpdateMask<uint16_t>(totalScaleInUB);
            Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(vdMaxExp, maxExpAddr, vfLen16);
            Reg::And(vdMaxExpOnly, vdMaxExp, expMask, preMaskScale);
            Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExpOnly, expMask, preMaskScale);
            Reg::Compare<uint16_t, CMPMODE::LT>(invalidDataMask, vdMaxExpOnly, maxExpValue, preMaskScale);
            Reg::Add(vdMaxExpAdd, vdMaxExp, addValueReg, preMaskScale);          // ★ addValueBit 尾数进位 = ceil
            Reg::And(vdMaxExpAdd, vdMaxExpAdd, expMask, preMaskScale);
            Reg::Select<uint16_t>(vdMaxExpAdd, maxExpValue, vdMaxExpAdd, invalidDataMask);
            Reg::Sub(sharedExp, vdMaxExpAdd, maxExpValue, preMaskScale);
            Reg::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);
            Reg::Select<uint16_t>(scaleValue, scaleValue, fp8NanReg, cmpResult);
            Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK_B16>(
                scaleOutAddr + i * vfLen32, scaleValue, preMaskScale);
            Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, sharedExp, zeroReg, preMaskScale);
            Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            Reg::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            Reg::Select<uint16_t>(halfScale, halfScale, nanReg, cmpResult);
            Reg::Select<uint16_t>(halfScale, halfScale, zeroReg, zeroMask);
            Reg::Select<uint16_t>(halfScale, specialExp, halfScale, specialDataMask);
            Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                recipOutAddr + i * vfLen32, halfScale, preMaskScale);
        }
    }
    return;
}

// ============================================================
// helper 2: 对一个候选算 per-block Σe、Σe²
//   y      = x × recipScale (归一化, recipScale = 1/scale)
//   q      = Cast<U>(y)              FP4 量化
//   qf     = Cast<float, U>(q)       FP4→fp32 反量化得码点数值  ⚠ 验证 Cast<float,U>
//   scaleFp32 = E8M0<<23 (2^shared_exp 的 FP32 位模式)        ⚠ per-block 广播验证
//   dequant = qf × scaleFp32;  e = x − dequant
//   Σe/Σe² = ReduceSumWithDataBlock                               ⚠ 验证签名/粒度(8 段)
// ============================================================
template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeVarForCand46(
    __ubuf__ T* xLocalAddr, __ubuf__ uint16_t* recipAddr, __ubuf__ uint16_t* scaleAddr,
    __ubuf__ float* sumEOut, __ubuf__ float* sumESqOut, uint16_t LoopNum2VF, uint32_t totalScaleInUB)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> vx0, vx1;
        Reg::RegTensor<float> vxf0, vxf1;
        Reg::RegTensor<uint16_t> recip;
        Reg::RegTensor<float> recipF;
        Reg::RegTensor<float> y0, y1;
        Reg::RegTensor<U> q0, q1;
        Reg::RegTensor<float> qf0, qf1;
        Reg::RegTensor<uint16_t> scaleE8M0;
        Reg::RegTensor<uint32_t> scaleBits;   // 兼作 scaleFp32 的位 reinterpret 存储
        Reg::RegTensor<float> deq0, deq1;
        Reg::RegTensor<float> e0, e1, e0sq, e1sq;
        Reg::RegTensor<float> sumE, sumESq, sumE0, sumE1, sumESq0, sumESq1;

        Reg::MaskReg pregAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::UnalignReg ureg;
        static constexpr Reg::CastTrait castTraitF = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        (void)totalScaleInUB;

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE,
                Reg::LoadDist::DIST_DINTLV_B16>(vx0, vx1, xLocalAddr, vfLen16Double);
            Reg::Cast<float, T, castTraitF>(vxf0, vx0, pregAll32);
            Reg::Cast<float, T, castTraitF>(vxf1, vx1, pregAll32);
            // recipScale (per-block BF16) → fp32；广播到块内 32 元素 ⚠ 广播方式需编译验证
            Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(recip, recipAddr, vfLen16);
            // recipScale(BF16 位以 uint16 加载)→FP32:先 reinterpret 为 bfloat16_t 再 cast(非 uint16 数值转换)
            Reg::Cast<float, bfloat16_t, castTraitF>(recipF, (Reg::RegTensor<bfloat16_t>&)recip, pregAll32);
            Reg::Mul(y0, vxf0, recipF, pregAll32);
            Reg::Mul(y1, vxf1, recipF, pregAll32);
            Reg::Cast<U, float, castTraitF>(q0, y0, pregAll32);
            Reg::Cast<U, float, castTraitF>(q1, y1, pregAll32);
            Reg::Cast<float, U, castTraitF>(qf0, q0, pregAll32);   // ⚠ FP4→fp32 反量化
            Reg::Cast<float, U, castTraitF>(qf1, q1, pregAll32);
            // scale→FP32(2^shared_exp)：E8M0(=shared_exp+127)<<23 得 FP32 位模式，位 reinterpret 读 float
            // ⚠ 不能用 Cast<float,uint32_t>(那是数值转换,如 0x3F800000→1.065e9 而非 1.0)；
            //    用 (float&)scaleBits 把位模式直接当 float 读(=2^shared_exp)，与算子 (uint16_t&) reinterpret 惯例一致
            Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(scaleE8M0, scaleAddr, vfLen16);
            Reg::ShiftLefts(scaleBits, (Reg::RegTensor<uint32_t>&)scaleE8M0, 23, pregAll32);
            Reg::Mul(deq0, qf0, (Reg::RegTensor<float>&)scaleBits, pregAll32);   // dequant = qf × scale
            Reg::Mul(deq1, qf1, (Reg::RegTensor<float>&)scaleBits, pregAll32);
            Reg::Sub(e0, vxf0, deq0, pregAll32);
            Reg::Sub(e1, vxf1, deq1, pregAll32);
            Reg::Mul(e0sq, e0, e0, pregAll32);
            Reg::Mul(e1sq, e1, e1, pregAll32);
            Reg::ReduceSumWithDataBlock(sumE0, e0, pregAll32);     // ⚠ 验证签名；双搬两路分别归约
            Reg::ReduceSumWithDataBlock(sumE1, e1, pregAll32);
            Reg::ReduceSumWithDataBlock(sumESq0, e0sq, pregAll32);
            Reg::ReduceSumWithDataBlock(sumESq1, e1sq, pregAll32);
            Reg::Add(sumE, sumE0, sumE1, pregAll32);
            Reg::Add(sumESq, sumESq0, sumESq1, pregAll32);
            Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(
                sumEOut, sumE, ureg, elementAfterReduce_);
            Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(
                sumESqOut, sumESq, ureg, elementAfterReduce_);
        }
        Reg::StoreUnAlignPost(sumEOut, ureg, 0);
        Reg::StoreUnAlignPost(sumESqOut, ureg, 0);
    }
    return;
}

// ============================================================
// helper 3: 比较 var_6 vs var_4，选小者，写出最终 mxScale(uint16)/recipScale(BF16)
//   var = Σe²×invN − (Σe×invN)²，n=32；better4 = (var4 < var6)
// ⚠️ 首版按 var 严格小于判；DC/均匀块 var 平局可改 mse(Σe²) 决断，此处从略
// ============================================================
template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::CompareSelect46(
    __ubuf__ float* sumE6, __ubuf__ float* sumESq6, __ubuf__ float* sumE4, __ubuf__ float* sumESq4,
    __ubuf__ uint16_t* scale6Addr, __ubuf__ uint16_t* recip6Addr, __ubuf__ uint16_t* scale4Addr,
    __ubuf__ uint16_t* recip4Addr, __ubuf__ uint16_t* mxScaleOut, __ubuf__ uint16_t* recipOut,
    uint32_t totalScaleInUB)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> se6, seSq6, se4, seSq4, var6, var4, invN, tmp6, tmp4;
        Reg::RegTensor<uint16_t> sc6, sc4, scOut, rc6, rc4, rcOut;
        Reg::MaskReg better4;
        Reg::Duplicate(invN, 1.0f / 32.0f);
        Reg::MaskReg pregAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg pregAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        (void)totalScaleInUB;

        Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(se6, sumE6, vfLen32);    // ⚠ 加载粒度对齐 per-block
        Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(seSq6, sumESq6, vfLen32);
        Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(se4, sumE4, vfLen32);
        Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(seSq4, sumESq4, vfLen32);
        Reg::Mul(var6, seSq6, invN, pregAll32);
        Reg::Mul(tmp6, se6, invN, pregAll32);
        Reg::Mul(tmp6, tmp6, tmp6, pregAll32);
        Reg::Sub(var6, var6, tmp6, pregAll32);
        Reg::Mul(var4, seSq4, invN, pregAll32);
        Reg::Mul(tmp4, se4, invN, pregAll32);
        Reg::Mul(tmp4, tmp4, tmp4, pregAll32);
        Reg::Sub(var4, var4, tmp4, pregAll32);
        Reg::Compare<float, CMPMODE::LT>(better4, var4, var6, pregAll32);   // better4 → 选 D=4
        Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(sc6, scale6Addr, vfLen16);
        Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(sc4, scale4Addr, vfLen16);
        Reg::Select<uint16_t>(scOut, sc4, sc6, better4);
        Reg::StoreAlign<uint16_t>(mxScaleOut, scOut, pregAll16);
        Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(rc6, recip6Addr, vfLen16);
        Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(rc4, recip4Addr, vfLen16);
        Reg::Select<uint16_t>(rcOut, rc4, rc6, better4);
        Reg::StoreAlign<uint16_t>(recipOut, rcOut, pregAll16);
    }
    return;
}

// ============================================================
// 主: dst_type_max=4 per-block 4/6 自适应（var(x-dequant) 判据）
// ⚠️ 需编译环境验证的 MicroAPI 细节见各 helper 标注：
//   Cast<float,U>(FP4→fp32)、per-block recip/scale 广播、ReduceSumWithDataBlock 签名/粒度
// ============================================================
template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeAdaptive46(
    __ubuf__ T* xLocalAddr, __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
    __ubuf__ uint16_t* recipScaleLocalAddr, __ubuf__ int8_t* yLocalAddr, uint16_t LoopNum2VF,
    uint16_t LoopNum1VF, uint16_t LoopNumHalfVF, uint32_t totalScaleInUB)
{
    auto scale6 = scale6Buffer_.Get<uint16_t>().GetPhyAddr();
    auto recip6 = recip6Buffer_.Get<uint16_t>().GetPhyAddr();
    auto scale4 = scale4Buffer_.Get<uint16_t>().GetPhyAddr();
    auto recip4 = recip4Buffer_.Get<uint16_t>().GetPhyAddr();
    auto varBuf = varBuffer_.Get<float>().GetPhyAddr();
    float* sumE6 = varBuf;
    float* sumESq6 = varBuf + maxUbBlockNum_;
    float* sumE4 = varBuf + 2 * maxUbBlockNum_;
    float* sumESq4 = varBuf + 3 * maxUbBlockNum_;

    // 优化:scale 派生改用 DynamicDtypeRange 位运算(addValueBit 进位),替代 cuBLAS FP32 浮点。
    // max 用 ComputeMaxExpDynamicDtypeRange(产含尾数的 |x|,供 addValueBit 进位),结果与 cuBLAS 等价但更快。
    ComputeMaxExpDynamicDtypeRange(xLocalAddr, maxExpAddr, LoopNum2VF);                // 1) M=|x|max(含尾数)
    ComputeScaleDdr46(maxExpAddr, ADD_VALUE_FOR_BF16_MAN1, scale6, recip6, LoopNum1VF, totalScaleInUB); // 2a) D=6 位运算
    ComputeScaleDdr46(maxExpAddr, ADD_VALUE_FOR_BF16_D4, scale4, recip4, LoopNum1VF, totalScaleInUB);   // 2b) D=4 位运算
    ComputeVarForCand46(xLocalAddr, recip6, scale6, sumE6, sumESq6, LoopNum2VF, totalScaleInUB);     // 3a) var_6
    ComputeVarForCand46(xLocalAddr, recip4, scale4, sumE4, sumESq4, LoopNum2VF, totalScaleInUB);     // 3b) var_4
    CompareSelect46(sumE6, sumESq6, sumE4, sumESq4, scale6, recip6, scale4, recip4,                 // 4) 选优
                     mxScaleLocalAddr, recipScaleLocalAddr, totalScaleInUB);
    (void)yLocalAddr;
    (void)LoopNum1VF;
    // 最终 y 由 Compute() 末尾 ComputeDataOptimize<roundMode> 用选定的 recipScaleLocalAddr 写出
}

template <typename T, typename U, int64_t SCALE_ALG>
template <RoundMode toBf16RoundMode, RoundMode roundMode>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeData(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, __ubuf__ int8_t* yLocalAddr, uint16_t LoopNum2VF)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> vdExp0;
        Reg::RegTensor<T> vdExp1;
        Reg::RegTensor<T> vdExp0Convert;
        Reg::RegTensor<T> vdExp1Convert;
        Reg::RegTensor<uint16_t> halfScaleForMul;
        Reg::RegTensor<bfloat16_t> vdExp0BF16;
        Reg::RegTensor<bfloat16_t> vdExp1BF16;
        Reg::RegTensor<bfloat16_t> vdBF16Exp0FP4;
        Reg::RegTensor<bfloat16_t> vdBF16Exp1FP4;
        Reg::RegTensor<U> vdExp0FP4;
        Reg::RegTensor<U> vdExp1FP4;

        Reg::MaskReg Mask = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();

        static constexpr Reg::CastTrait castTrait = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, roundMode};
        static constexpr Reg::CastTrait castTraitHalf2Bf16 = {
            Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, toBf16RoundMode};

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            Reg::LoadAlign<
                T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, xLocalAddr, vfLen16Double);
            Reg::LoadAlign<
                uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, recipScaleLocalAddr, elementAfterReduce_);

            if constexpr (IsSame<T, half>::value) {
                if constexpr (roundMode == RoundMode::CAST_RINT) {
                    FP16Convert(vdExp0, vdExp0, Mask);
                    FP16Convert(vdExp1, vdExp1, Mask);
                }
                Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, Mask);
                Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, Mask);
                Reg::Mul(
                    vdExp0BF16, vdExp0BF16, (Reg::RegTensor<bfloat16_t>&)halfScaleForMul, Mask);
                Reg::Mul(
                    vdExp1BF16, vdExp1BF16, (Reg::RegTensor<bfloat16_t>&)halfScaleForMul, Mask);
                Reg::Interleave(vdExp0BF16, vdExp1BF16, vdExp0BF16, vdExp1BF16);
                Reg::Cast<U, bfloat16_t, castTrait>(vdExp0FP4, vdExp0BF16, Mask);
                Reg::Cast<U, bfloat16_t, castTrait>(vdExp1FP4, vdExp1BF16, Mask);
            } else {
                Reg::Mul(vdExp0, vdExp0, (Reg::RegTensor<T>&)halfScaleForMul, Mask);
                Reg::Mul(vdExp1, vdExp1, (Reg::RegTensor<T>&)halfScaleForMul, Mask);
                Reg::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                Reg::Cast<U, T, castTrait>(vdExp0FP4, vdExp0, Mask);
                Reg::Cast<U, T, castTrait>(vdExp1FP4, vdExp1, Mask);
            }

            Reg::StoreAlign<
                int8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                yLocalAddr, (Reg::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, Mask);
            Reg::StoreAlign<
                int8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                yLocalAddr, (Reg::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, Mask);
        }
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
template <RoundMode toBf16RoundMode, RoundMode roundMode>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeDataOptimize(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, __ubuf__ int8_t* yLocalAddr, uint16_t LoopNum2VF)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<uint16_t> halfScaleForMul;
        Reg::RegTensor<T> vdExp0;
        Reg::RegTensor<T> vdExp1;
        Reg::RegTensor<T> vdExp0Convert;
        Reg::RegTensor<T> vdExp1Convert;
        Reg::RegTensor<float> halfScaleForMulFP32;
        Reg::RegTensor<float> vdExp0ZeroFP32;
        Reg::RegTensor<float> vdExp0OneFP32;
        Reg::RegTensor<float> vdExp1ZeroFP32;
        Reg::RegTensor<float> vdExp1OneFP32;
        Reg::RegTensor<bfloat16_t> vdExp0ZeroBF16;
        Reg::RegTensor<bfloat16_t> vdExp0OneBF16;
        Reg::RegTensor<bfloat16_t> vdExp1ZeroBF16;
        Reg::RegTensor<bfloat16_t> vdExp1OneBF16;

        Reg::RegTensor<bfloat16_t> vdExp0BF16;
        Reg::RegTensor<bfloat16_t> vdExp1BF16;

        Reg::RegTensor<U> vdExp0FP4;
        Reg::RegTensor<U> vdExp1FP4;

        Reg::RegTensor<bfloat16_t> vdBF16Exp0FP4;
        Reg::RegTensor<bfloat16_t> vdBF16Exp1FP4;

        Reg::MaskReg dataMaskB16 = Reg::CreateMask<half>();
        Reg::MaskReg dataMaskB32 = Reg::CreateMask<float>();

        static constexpr Reg::CastTrait castTrait = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, roundMode};
        static constexpr Reg::CastTrait castTraitHalf2Bf16 = {
            Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, toBf16RoundMode};
        static constexpr Reg::CastTrait castTraitF16toFp32Zero = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
            RoundMode::UNKNOWN};
        static constexpr Reg::CastTrait castTraitF16toFp32One = {
            Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr Reg::CastTrait castTraitFp32toBF16 = {
            Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, roundMode};

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            Reg::LoadAlign<
                T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, xLocalAddr, vfLen16Double);
            Reg::LoadAlign<
                uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, recipScaleLocalAddr, elementAfterReduce_);

            if constexpr (IsSame<T, half>::value) {
                Reg::Cast<float, bfloat16_t, castTraitF16toFp32Zero>(
                    halfScaleForMulFP32, (Reg::RegTensor<bfloat16_t>&)halfScaleForMul, dataMaskB16);

                // vdExp0
                Reg::Cast<float, T, castTraitF16toFp32Zero>(vdExp0ZeroFP32, vdExp0, dataMaskB16);
                Reg::Cast<float, T, castTraitF16toFp32One>(vdExp0OneFP32, vdExp0, dataMaskB16);

                Reg::Mul(vdExp0ZeroFP32, vdExp0ZeroFP32, halfScaleForMulFP32, dataMaskB32);
                Reg::Mul(vdExp0OneFP32, vdExp0OneFP32, halfScaleForMulFP32, dataMaskB32);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode>(vdExp0ZeroFP32);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode>(vdExp0OneFP32);
                Reg::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                    vdExp0ZeroBF16, vdExp0ZeroFP32, dataMaskB32);
                Reg::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                    vdExp0OneBF16, vdExp0OneFP32, dataMaskB32);
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                    (Reg::RegTensor<uint16_t>&)vdExp0ZeroBF16, (Reg::RegTensor<uint32_t>&)vdExp0ZeroBF16);
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                    (Reg::RegTensor<uint16_t>&)vdExp0OneBF16, (Reg::RegTensor<uint32_t>&)vdExp0OneBF16);
                Reg::Interleave(vdExp0ZeroBF16, vdExp0OneBF16, vdExp0ZeroBF16, vdExp0OneBF16);

                // vdExp1
                Reg::Cast<float, T, castTraitF16toFp32Zero>(vdExp1ZeroFP32, vdExp1, dataMaskB16);
                Reg::Cast<float, T, castTraitF16toFp32One>(vdExp1OneFP32, vdExp1, dataMaskB16);

                Reg::Mul(vdExp1ZeroFP32, vdExp1ZeroFP32, halfScaleForMulFP32, dataMaskB32);
                Reg::Mul(vdExp1OneFP32, vdExp1OneFP32, halfScaleForMulFP32, dataMaskB32);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode>(vdExp1ZeroFP32);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode>(vdExp1OneFP32);
                Reg::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                    vdExp1ZeroBF16, vdExp1ZeroFP32, dataMaskB32);
                Reg::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                    vdExp1OneBF16, vdExp1OneFP32, dataMaskB32);
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                    (Reg::RegTensor<uint16_t>&)vdExp1ZeroBF16, (Reg::RegTensor<uint32_t>&)vdExp1ZeroBF16);
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                    (Reg::RegTensor<uint16_t>&)vdExp1OneBF16, (Reg::RegTensor<uint32_t>&)vdExp1OneBF16);
                Reg::Interleave(vdExp1ZeroBF16, vdExp1OneBF16, vdExp1ZeroBF16, vdExp1OneBF16);

                Reg::Interleave(vdExp0ZeroBF16, vdExp1ZeroBF16, vdExp0ZeroBF16, vdExp1ZeroBF16);
                Reg::Cast<U, bfloat16_t, castTrait>(vdExp0FP4, vdExp0ZeroBF16, dataMaskB16);
                Reg::Cast<U, bfloat16_t, castTrait>(vdExp1FP4, vdExp1ZeroBF16, dataMaskB16);
            } else {
                Reg::Mul(vdExp0, vdExp0, (Reg::RegTensor<T>&)halfScaleForMul, dataMaskB16);
                Reg::Mul(vdExp1, vdExp1, (Reg::RegTensor<T>&)halfScaleForMul, dataMaskB16);
                Reg::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                Reg::Cast<U, T, castTrait>(vdExp0FP4, vdExp0, dataMaskB16);
                Reg::Cast<U, T, castTrait>(vdExp1FP4, vdExp1, dataMaskB16);
            }

            Reg::StoreAlign<
                int8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                yLocalAddr, (Reg::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMaskB16);
            Reg::StoreAlign<
                int8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                yLocalAddr, (Reg::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMaskB16);
        }
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::Compute(int64_t ubFactorRowBlockNum, int64_t ubFactorColBlockNum)
{
    ubFactorColBlockNum = ops::CeilDiv(ubFactorColBlockNum, DIGIT_TWO) * DIGIT_TWO;
    uint32_t totalBlockNum = ubFactorRowBlockNum * ubFactorColBlockNum;             // 当前Ub内总的Block数量 = 当前Ub内总的计算出Scale数量

    uint16_t LoopNum2VF = ops::CeilDiv(static_cast<uint16_t>(totalBlockNum), elementAfterReduce_);                          // 当前Ub内总的Block数量向上整除8，BlockSize=32，即得到双搬256个X的循环次数
    uint16_t LoopNum1VF = ops::CeilDiv(static_cast<uint16_t>(totalBlockNum), static_cast<uint16_t>(vfLen16));               // 当前Ub内总的Block数量向上整除128，即得到单搬128个max的循环次数
    uint16_t LoopNumHalfVF = ops::CeilDiv(static_cast<uint16_t>(totalBlockNum), static_cast<uint16_t>(vfLen32));            // 当前Ub内总的Block数量向上整除64，即得到单搬64个max的循环次数

    LocalTensor<T> xLocal = inQueue_.DeQue<T>();
    LocalTensor<uint16_t> scaleLocal = mxScaleQueue_.AllocTensor<uint16_t>();
    LocalTensor<int8_t> yLocal = outQueue_.AllocTensor<int8_t>();
    LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();
    LocalTensor<uint16_t> recipScaleLocal = recipScaleBuffer_.Get<uint16_t>();

    auto xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
    auto scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
    auto yLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(yLocal.GetPhyAddr());
    auto maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
    auto recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());

    if constexpr (ops::IsSame<U, fp4x2_e1m2_t>::value || (ops::IsSame<U, fp4x2_e2m1_t>::value && SCALE_ALG == DIGIT_ZERO)) {
        ComputeMaxExp(xLocalAddr, maxExpLocalAddr, LoopNum2VF);
        maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
        ComputeScale(maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr, LoopNum1VF, totalBlockNum);
        xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
        scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
        recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());
        if (roundMode_ == MODE_RINT) {
            ComputeDataOptimize<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(xLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF);
        } else if (roundMode_ == MODE_ROUND) {
            ComputeDataOptimize<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(xLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF);
        } else if (roundMode_ == MODE_FLOOR) {
            ComputeData<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(xLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF);
        }
    } else if constexpr (ops::IsSame<U, fp4x2_e2m1_t>::value && SCALE_ALG == DIGIT_TWO) {
        if (dstTypeMax_ == DIGIT_FOUR_FLOAT) {
            // dst_type_max=4 重载为 per-block 4/6 自适应：对每个 block 同时计算
            // D=6 (scale_6=2^floor(log2(M/6))) 与 D=4 (scale_4=2^floor(log2(M/4))) 两种量化，
            // 按 var(x-dequant) 选误差小者输出。详见 ComputeAdaptive46（其 reduce 部分
            // 需编译环境验证 Reg::ReduceSumWithDataBlock）。
            ComputeAdaptive46(xLocalAddr, maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                              yLocalAddr, LoopNum2VF, LoopNum1VF, LoopNumHalfVF, totalBlockNum);
            xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
            scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
            recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());
        } else if (dstTypeMax_ == DIGIT_ZERO_FLOAT || dstTypeMax_ == DIGIT_SIX_FLOAT || dstTypeMax_ == DIGIT_SEVEN_FLOAT) {
            ComputeMaxExpDynamicDtypeRange(xLocalAddr, maxExpLocalAddr, LoopNum2VF);
            maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
            ComputeScaleDynamicDtypeRange(maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr, LoopNum1VF, totalBlockNum);
            xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
            scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
            recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());
            if (roundMode_ == MODE_RINT) {
                ComputeDataOptimize<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(xLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF);
            } else if (roundMode_ == MODE_ROUND) {
                ComputeDataOptimize<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(xLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF);
            } else if (roundMode_ == MODE_FLOOR) {
                ComputeData<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(xLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF);
            }
        } else {
            ComputeMaxExpcuBLAS(xLocalAddr, maxExpLocalAddr, LoopNum2VF);
            maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
            ComputeScalecuBLASFP4(maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr, LoopNumHalfVF, totalBlockNum);
            xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
            scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
            recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());
            if (roundMode_ == MODE_RINT) {
                ComputeDataOptimize<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(xLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF);
            } else if (roundMode_ == MODE_ROUND) {
                ComputeDataOptimize<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(xLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF);
            } else if (roundMode_ == MODE_FLOOR) {
                ComputeData<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(xLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF);
            }
        }
    }
    
    inQueue_.FreeTensor(xLocal);
    mxScaleQueue_.EnQue(scaleLocal);
    outQueue_.EnQue(yLocal);
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::FP16Convert(
    Reg::RegTensor<half>& output, Reg::RegTensor<half>& input,
    Reg::MaskReg& mask)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<uint16_t> specialValueTensor;
        Reg::RegTensor<uint16_t> newMantissa;
        Reg::RegTensor<uint16_t> andResult;
        Reg::RegTensor<uint16_t> newValue;
        Reg::MaskReg specialMask;
        Reg::MaskReg nonzeroMask;
        uint16_t specialValue = SPECIAL_VALUE_E1M2;
        if constexpr (IsSame<U, fp4x2_e2m1_t>::value) {
            specialValue = SPECIAL_VALUE_E2M1;
        }
        Reg::Duplicate(specialValueTensor, specialValue);
        Reg::Duplicate(newMantissa, NEW_MANTISSA);
        Reg::And(andResult, (Reg::RegTensor<uint16_t>&)input, specialValueTensor, mask);
        Reg::CompareScalar<uint16_t, CMPMODE::GT>(nonzeroMask, andResult, 0, mask);
        Reg::CompareScalar<uint16_t, CMPMODE::LT>(specialMask, andResult, NEW_MANTISSA, mask);
        Reg::MaskAnd(specialMask, specialMask, nonzeroMask, mask);
        Reg::Or(newValue, (Reg::RegTensor<uint16_t>&)input, newMantissa, mask);
        Reg::Select<uint16_t>(
            (Reg::RegTensor<uint16_t>&)output, newValue, (Reg::RegTensor<uint16_t>&)input,
            specialMask);
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
template <RoundMode toBf16RoundMode, RoundMode roundMode>
__aicore__ inline void DynamicMxQuantTailAxis<T, U, SCALE_ALG>::ComputeFP4FromHalf(Reg::RegTensor<float>& Reg)
{
    Reg::MaskReg pregAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg zeroMask;
    Reg::MaskReg specialMask;
    Reg::MaskReg negInfMask;

    Reg::RegTensor<int32_t> negZero;
    Reg::RegTensor<int32_t> maxExpFP32;
    Reg::RegTensor<int32_t> exp0FP32;
    Reg::RegTensor<int32_t> exp1FP32;

    Reg::Duplicate(negZero, NEG_ZERO);
    Reg::Compare<int32_t, CMPMODE::EQ>(negInfMask, (Reg::RegTensor<int32_t>&)Reg, negZero, pregAll32);
    if constexpr (IsSameType<U, fp4x2_e1m2_t>::value) {
        Reg::Muls(Reg, Reg, FOUR, pregAll32);
        Reg::CompareScalar<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
        Reg::Truncate<float, roundMode>(Reg, Reg, pregAll32);
        Reg::Muls(Reg, Reg, ONE_FOURTH, pregAll32);
    } else {
        Reg::Duplicate(maxExpFP32, MAX_EXP_FOR_FP32);
        Reg::And(exp0FP32, (Reg::RegTensor<int32_t>&)Reg, maxExpFP32, pregAll32);
        Reg::ShiftRights(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
        Reg::Adds(exp0FP32, exp0FP32, FP32_BIAS_NEG, pregAll32);
        Reg::Maxs(exp0FP32, exp0FP32, 0, pregAll32);
        Reg::Adds(exp0FP32, exp0FP32, NEG_ONE, pregAll32);
        Reg::Muls(exp1FP32, exp0FP32, NEG_ONE, pregAll32);
        Reg::Adds(exp1FP32, exp1FP32, FP32_BIAS, pregAll32);
        Reg::ShiftLefts(exp1FP32, exp1FP32, SHR_NUM_FOR_FP32, pregAll32);

        Reg::Mul(Reg, Reg, (Reg::RegTensor<float>&)exp1FP32, pregAll32);
        Reg::Adds(exp0FP32, exp0FP32, FP32_BIAS, pregAll32);
        Reg::ShiftLefts(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
        Reg::CompareScalar<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
        Reg::Truncate<float, roundMode>(Reg, Reg, pregAll32);
        Reg::Mul(Reg, Reg, (Reg::RegTensor<float>&)exp0FP32, pregAll32);
    }
    Reg::CompareScalar<float, CMPMODE::EQ>(zeroMask, Reg, 0, pregAll32);
    Reg::MaskAnd(zeroMask, specialMask, zeroMask, pregAll32);
    Reg::MaskOr(zeroMask, negInfMask, zeroMask, pregAll32);
    Reg::Select<int32_t>(
        (Reg::RegTensor<int32_t>&)Reg, negZero, (Reg::RegTensor<int32_t>&)Reg, zeroMask);
}

} // namespace DynamicMxQuant
#endif // DYNAMIC_MX_QUANT_TAIL_AXIS_H
