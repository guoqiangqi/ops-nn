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
 * \file fake_mx_quant_tail_axis.h
 * \brief
 */

#ifndef FAKE_MX_QUANT_TAIL_AXIS_H
#define FAKE_MX_QUANT_TAIL_AXIS_H
#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "kernel_operator.h"
#include "fake_mx_quant_common.h"
#include "fake_mx_quant_tilingdata.h"

namespace FakeMxQuant {
using namespace AscendC;

template <typename T, typename U, int64_t SCALE_ALG>
class FakeMxQuantTailAxis {
public:
    __aicore__ inline FakeMxQuantTailAxis(){}
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, const FakeMxQuantTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const FakeMxQuantTilingData* tilingData);
    __aicore__ inline void GetGmParams();
    __aicore__ inline void GetUbParams();

    __aicore__ inline void CopyIn(int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t ubFactorRowNum, int64_t ubFactorColNum);
    __aicore__ inline void Compute(int64_t ubFactorRowBlockNum, int64_t ubFactorColBlockNum);
    __aicore__ inline void CopyOut(int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t ubFactorRowNum, int64_t ubFactorColNum);
    __aicore__ inline void FP16Convert(AscendC::Reg::RegTensor<half>& output, AscendC::Reg::RegTensor<half>& input,
        AscendC::Reg::MaskReg& mask);
    __aicore__ inline void ComputeMaxExpOCP(__ubuf__ T* xAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t LoopNum2VF);
    __aicore__ inline void ComputeMaxExpDynamicDtypeRange(__ubuf__ T* xAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t LoopNum2VF);
    __aicore__ inline void ComputeScaleOCP(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* scaleAddr,
        __ubuf__ uint16_t* recipScaleAddr, uint16_t LoopNum1VF, uint32_t totalScaleNum);
    __aicore__ inline void ComputeScaleDynamicDtypeRange(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* scaleAddr,
        __ubuf__ uint16_t* recipScaleAddr, uint16_t LoopNum1VF, uint32_t totalScaleNum);
    __aicore__ inline void ComputeMaxExpcuBLAS(__ubuf__ T* xAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t LoopNum2VF);
    __aicore__ inline void ComputeScalecuBLAS(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* scaleAddr,
        __ubuf__ uint16_t* recipScaleAddr, uint16_t LoopNumHalfVF, uint32_t totalScaleNum);
    __aicore__ inline void ComputeScalecuBLASFP4(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* scaleAddr,
        __ubuf__ uint16_t* recipScaleAddr, uint16_t LoopNumHalfVF, uint32_t totalScaleNum);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeDataFp4(__ubuf__ T* xAddr, __ubuf__ uint16_t* scaleAddr, __ubuf__ uint16_t* recipScaleAddr,
        __ubuf__ T* yAddr,uint16_t LoopNum2VF, uint32_t totalNum);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeFP4FromHalf(Reg::RegTensor<float>& Reg);
    __aicore__ inline void ComputeDataFp8(__ubuf__ T* xAddr, __ubuf__ uint16_t* scaleAddr, __ubuf__ uint16_t* recipScaleAddr,
        __ubuf__ T* yAddr,uint16_t LoopNum2VF, uint32_t totalNum);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue_;
    GlobalTensor<T> xGm_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue_;
    GlobalTensor<T> yGm_;

    TBuf<QuePosition::VECCALC> maxExpBuffer_;
    TBuf<QuePosition::VECCALC> scaleBuffer_;
    TBuf<QuePosition::VECCALC> recipScaleBuffer_;

    // Tiling Data
    int64_t roundMode_ = 0;
    int64_t quantDataType_ = 0;
    int64_t scaleAlg_ = 0;
    float dstTypeMax_ = 0.0;
    int64_t blockSize_ = 0;
    int64_t totalCoreNum_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t colTileNum_ = 0;
    int64_t rowTileNum_ = 0;
    int64_t rowNum_ = 0;
    int64_t colNum_ = 0;
    int64_t colNormalBlockNum_ = 0;
    int64_t colTailLen_ = 0;
    int64_t rowNormalBlockNum_ = 0;
    int64_t rowTailLen_ = 0;
    int64_t maxUbBlockNum_ = 0;

    // GM Params
    int64_t coreIdx_ = 0;                       // Core ID
    int64_t coreColIdx_ = 0;                    // Core 处理的 GM 数据块列方向的核ID数
    int64_t coreRowIdx_ = 0;                    // Core 处理的 GM 数据块行方向的核ID数
    int64_t xGmOffset_ = 0;                     // Core 处理的数据块在 GM 的起始地址偏移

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

    uint16_t fpEmax_ = 0;
    uint16_t addValueBit = 0;
    uint16_t subValue = 0;
    uint32_t dtypeMax = 0;
};

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::Init(GM_ADDR x, GM_ADDR y, const FakeMxQuantTilingData* tilingData)
{
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    ParseTilingData(tilingData);

    GetGmParams();                              // 计算核间GM地址偏移

    GetUbParams();                              // 计算核内切分参数

    pipe_.InitBuffer(inQueue_, DB_BUFFER, maxUbBlockNum_ * blockSize_ * sizeof(T));
    pipe_.InitBuffer(outQueue_, DB_BUFFER, maxUbBlockNum_ * blockSize_ * sizeof(T));
    pipe_.InitBuffer(maxExpBuffer_, maxUbBlockNum_ * sizeof(uint16_t));
    pipe_.InitBuffer(scaleBuffer_, maxUbBlockNum_ * sizeof(uint16_t));
    pipe_.InitBuffer(recipScaleBuffer_, maxUbBlockNum_ * sizeof(uint16_t));

    xGm_.SetGlobalBuffer((__gm__ T*)x + xGmOffset_);
    yGm_.SetGlobalBuffer((__gm__ T*)y + xGmOffset_);

    if constexpr (ops::IsSame<U, fp4x2_e2m1_t>::value) {
        fpEmax_ = FP4_E2M1_BF16_MAX_EXP;
    } else if constexpr (ops::IsSame<U, fp4x2_e1m2_t>::value) {
        fpEmax_ = FP4_E1M2_MAX_EXP;
    } else if constexpr (ops::IsSame<U, fp8_e4m3fn_t>::value) {
        fpEmax_ = FP8_E4M3_MAX_EXP;
        dtypeMax = FP8_E4M3_MAX;
    } else if constexpr (ops::IsSame<U, fp8_e5m2_t>::value) {
        fpEmax_ = FP8_E5M2_MAX_EXP;
        dtypeMax = FP8_E5M2_MAX;
    }

    if (dstTypeMax_ == DIGIT_ZERO_FLOAT || dstTypeMax_ == DIGIT_SIX_FLOAT) {
        addValueBit = ADD_VALUE_FOR_BF16_MAN1;
    } else if (dstTypeMax_ == DIGIT_SEVEN_FLOAT) {
        addValueBit = ADD_VALUE_FOR_BF16_MAN2;
    }
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::GetGmParams(){
    coreIdx_ = GetBlockIdx();
    coreColIdx_ = coreIdx_ % colTileNum_;
    coreRowIdx_ = coreIdx_ / colTileNum_;
    xGmOffset_ += coreRowIdx_ * rowNormalBlockNum_ * DIGIT_ONE * colNum_ +
        coreColIdx_ * colNormalBlockNum_ * DIGIT_EIGHT * blockSize_;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::GetUbParams(){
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

    ubFactorColLoopNum_ = ops::CeilDiv(ubFactorCol32BlockNum_, maxUbBlockNum_);                                       // 列方向上UB循环次数（列方向上的切 UB 块数）
    ubFactorColNormalBlockNum_ = ops::CeilDiv(ubFactorCol32BlockNum_, ubFactorColLoopNum_);                           // 列方向上头块的Block数量（均衡处理）          用于VF内处理
    ubFactorColTailBlockNum_ = ubFactorCol32BlockNum_ - (ubFactorColLoopNum_ - DIGIT_ONE) * ubFactorColNormalBlockNum_;     // 列方向上尾块的Block数量（只有一个尾块）      用于VF内处理
    ubFactorColNormalBlockLen_ = ubFactorColNormalBlockNum_ * blockSize_;                                                   // 列方向上头块的元素数量（均衡处理）           用于数据搬运
    ubFactorColTailBlockLen_ = ubFactorColNum_ - (ubFactorColLoopNum_ - DIGIT_ONE) * ubFactorColNormalBlockLen_;            // 列方向上尾块的元素数量（只有一个尾块）       用于数据搬运

    ubFactorRowNormalBlockNum_ = ops::FloorDiv(maxUbBlockNum_, ubFactorColNormalBlockNum_);                           // UB 一次至多载入的行数
    ubFactorRowLoopNum_ = ops::CeilDiv(ubFactorRow1BlockNum_, ubFactorRowNormalBlockNum_);                            // 行方向上 UB 循环次数（行方向上的切 UB 块数）
    ubFactorRowNormalBlockNum_ = ops::CeilDiv(ubFactorRow1BlockNum_, ubFactorRowLoopNum_);                            // 行方向上的均衡处理                           用于VF内处理
    ubFactorRowTailBlockNum_ = ubFactorRow1BlockNum_ - (ubFactorRowLoopNum_ - DIGIT_ONE) * ubFactorRowNormalBlockNum_;      // 行方向上尾块的行数（只有一个尾块）            用于VF内处理
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ParseTilingData(const FakeMxQuantTilingData* tilingData){
    roundMode_ = tilingData->roundMode;
    quantDataType_ = tilingData->quantDataType;
    scaleAlg_ = tilingData->scaleAlg;
    dstTypeMax_ = tilingData->dstTypeMax;
    blockSize_ = tilingData->blockSize;
    totalCoreNum_ = tilingData->totalCoreNum;
    usedCoreNum_ = tilingData->usedCoreNum;
    colTileNum_ = tilingData->colTileNum;
    rowTileNum_ = tilingData->rowTileNum;
    rowNum_ = tilingData->rowNum;
    colNum_ = tilingData->colNum;
    colNormalBlockNum_ = tilingData->colNormalBlockNum;
    colTailLen_ = tilingData->colTailLen;
    rowNormalBlockNum_ = tilingData->rowNormalBlockNum;
    rowTailLen_ = tilingData->rowTailLen;
    maxUbBlockNum_ = tilingData->maxUbBlockNum;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::CopyIn(int64_t dim0LoopIdx, int64_t dim1LoopIdx,
    int64_t ubFactorRowNum, int64_t ubFactorColNum){
    DataCopyExtParams inCopyParams_ = {
    static_cast<uint16_t>(ubFactorRowNum), static_cast<uint32_t>(ubFactorColNum * sizeof(T)),
    static_cast<uint32_t>((colNum_ - ubFactorColNum) * sizeof(T)), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};

    // 当补的数是16个时，一定能补到下一个DataBlock，实现补到32个数对齐的功能
    // int64_t padRightNum = (ubFactorColNum % 32 <= 16 && ubFactorColNum % 32 != 0) ? 16 : (32 - ubFactorColNum % 32);
    int64_t padRightNumTmp = (ubFactorColNum % 32 > 16) ? (32 - ubFactorColNum % 32) : 16;
    int64_t padRightNum = (ubFactorColNum % 32 == 0) ? 0 : padRightNumTmp;
    DataCopyPadExtParams<T> padParams_ = {
        true, static_cast<uint8_t>(0), static_cast<uint8_t>(padRightNum), static_cast<T>(0)};

    int64_t offset = dim0LoopIdx * ubFactorRowNormalBlockNum_ * colNum_ + dim1LoopIdx * ubFactorColNormalBlockLen_;
    LocalTensor<T> x = inQueue_.AllocTensor<T>();
    DataCopyPad(x, xGm_[offset], inCopyParams_, padParams_);
    inQueue_.EnQue(x);
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::CopyOut(int64_t dim0LoopIdx, int64_t dim1LoopIdx,
    int64_t ubFactorRowNum, int64_t ubFactorColNum){
    int64_t srcStride = (ubFactorColNum % 32 <= 16 && ubFactorColNum % 32 > 0) ? 1 : 0;  // CopyIn进来的时候，补了16个数，这里需要跳过这个DataBlock
    DataCopyExtParams outCopyParams_ = {
    static_cast<uint16_t>(ubFactorRowNum), static_cast<uint32_t>(ubFactorColNum * sizeof(T)), static_cast<uint32_t>(srcStride),
    static_cast<uint32_t>((colNum_ - ubFactorColNum) * sizeof(T)), static_cast<uint32_t>(0)};

    int64_t offset = dim0LoopIdx * ubFactorRowNormalBlockNum_ * colNum_ + dim1LoopIdx * ubFactorColNormalBlockLen_;
    LocalTensor<T> yOut = outQueue_.DeQue<T>();
    DataCopyPad(yGm_[offset], yOut, outCopyParams_);
    outQueue_.FreeTensor(yOut);
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::FP16Convert(AscendC::Reg::RegTensor<half>& output,
    AscendC::Reg::RegTensor<half>& input, AscendC::Reg::MaskReg& mask){
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> specialValueTensor;
        AscendC::Reg::RegTensor<uint16_t> newMantissa;
        AscendC::Reg::RegTensor<uint16_t> andResult;
        AscendC::Reg::RegTensor<uint16_t> newValue;
        AscendC::Reg::MaskReg specialMask;
        AscendC::Reg::MaskReg nonzeroMask;
        uint16_t specialValue = SPECIAL_VALUE_E1M2;
        if constexpr (ops::IsSame<U, fp4x2_e2m1_t>::value) {
            specialValue = SPECIAL_VALUE_E2M1;
        }
        AscendC::Reg::Duplicate(specialValueTensor, specialValue);
        AscendC::Reg::Duplicate(newMantissa, NEW_MANTISSA);
        AscendC::Reg::And(andResult, (AscendC::Reg::RegTensor<uint16_t>&)input, specialValueTensor, mask);
        AscendC::Reg::CompareScalar<uint16_t, CMPMODE::GT>(nonzeroMask, andResult, 0, mask);
        AscendC::Reg::CompareScalar<uint16_t, CMPMODE::LT>(specialMask, andResult, NEW_MANTISSA, mask);
        AscendC::Reg::MaskAnd(specialMask, specialMask, nonzeroMask, mask);
        AscendC::Reg::Or(newValue, (AscendC::Reg::RegTensor<uint16_t>&)input, newMantissa, mask);
        AscendC::Reg::Select<uint16_t>(
            (AscendC::Reg::RegTensor<uint16_t>&)output, newValue, (AscendC::Reg::RegTensor<uint16_t>&)input,
            specialMask);
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ComputeMaxExpOCP(__ubuf__ T* xAddr, __ubuf__ uint16_t* maxExpAddr,
    uint16_t LoopNum2VF){
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vdExp0;
        AscendC::Reg::RegTensor<T> vdExp1;
        AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16;
        AscendC::Reg::RegTensor<uint16_t> vdExpSelect0;
        AscendC::Reg::RegTensor<uint16_t> vdExpSelect1;
        AscendC::Reg::RegTensor<uint16_t> vdExpExtract0;
        AscendC::Reg::RegTensor<uint16_t> vdExpExtract1;

        AscendC::Reg::RegTensor<uint16_t> expMaskBF16;
        AscendC::Reg::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
        AscendC::Reg::RegTensor<uint16_t> invalidMaskFP16;
        AscendC::Reg::Duplicate(invalidMaskFP16, INVALID_FLOAT16);

        AscendC::Reg::MaskReg Mask = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg invalidDataMask0;
        AscendC::Reg::MaskReg invalidDataMask1;
        AscendC::Reg::UnalignReg ureg;

        static constexpr AscendC::Reg::CastTrait castTraitHalf2Bf16 = {
            AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            AscendC::Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, xAddr, vfLen16Double);
            if constexpr (ops::IsSame<T, half>::value) {
                AscendC::Reg::And(vdExpSelect0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, invalidMaskFP16, Mask);
                AscendC::Reg::And(vdExpSelect1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, invalidMaskFP16, Mask);
                AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask0, vdExpSelect0, invalidMaskFP16, Mask);
                AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask1, vdExpSelect1, invalidMaskFP16, Mask);
                AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, Mask);
                AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, Mask);
                AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0BF16, expMaskBF16, Mask);
                AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1BF16, expMaskBF16, Mask);
                AscendC::Reg::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
                AscendC::Reg::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
            } else {
                AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, expMaskBF16, Mask);
                AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, expMaskBF16, Mask);
            }

            AscendC::Reg::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, Mask);
            AscendC::Reg::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, Mask);

            AscendC::Reg::StoreUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, ureg, elementAfterReduce_);
        }
        AscendC::Reg::StoreUnAlignPost(maxExpAddr, ureg, 0);
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ComputeMaxExpDynamicDtypeRange(__ubuf__ T* xAddr, __ubuf__ uint16_t* maxExpAddr,
    uint16_t LoopNum2VF){
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vdExp0;
        AscendC::Reg::RegTensor<T> vdExp1;
        AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16;
        AscendC::Reg::RegTensor<uint16_t> vdExpSelect0;
        AscendC::Reg::RegTensor<uint16_t> vdExpSelect1;
        AscendC::Reg::RegTensor<uint16_t> vdExpExtract0;
        AscendC::Reg::RegTensor<uint16_t> vdExpExtract1;

        AscendC::Reg::RegTensor<uint16_t> expMaskBF16;
        AscendC::Reg::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
        AscendC::Reg::RegTensor<uint16_t> invalidMaskFP16;
        AscendC::Reg::Duplicate(invalidMaskFP16, INVALID_FLOAT16);
        AscendC::Reg::RegTensor<uint16_t> absMask16Bit;
        AscendC::Reg::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);

        AscendC::Reg::MaskReg Mask = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg invalidDataMask0;
        AscendC::Reg::MaskReg invalidDataMask1;
        AscendC::Reg::UnalignReg ureg;

        static constexpr AscendC::Reg::CastTrait castTraitHalf2Bf16 = {
            AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            AscendC::Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, xAddr, vfLen16Double);
            if constexpr (ops::IsSame<T, half>::value) {
                AscendC::Reg::And(vdExpSelect0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, invalidMaskFP16, Mask);
                AscendC::Reg::And(vdExpSelect1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, invalidMaskFP16, Mask);
                AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask0, vdExpSelect0, invalidMaskFP16, Mask);
                AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask1, vdExpSelect1, invalidMaskFP16, Mask);
                AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, Mask);
                AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, Mask);
                AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0BF16, absMask16Bit, Mask);
                AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1BF16, absMask16Bit, Mask);
                AscendC::Reg::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
                AscendC::Reg::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
            } else {
                AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, absMask16Bit, Mask);
                AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, absMask16Bit, Mask);
            }

            AscendC::Reg::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, Mask);
            AscendC::Reg::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, Mask);

            AscendC::Reg::StoreUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, ureg, elementAfterReduce_);
        }
        AscendC::Reg::StoreUnAlignPost(maxExpAddr, ureg, 0);
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ComputeMaxExpcuBLAS(__ubuf__ T* xAddr, __ubuf__ uint16_t* maxExpAddr,
    uint16_t LoopNum2VF){
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vdExp0;
        AscendC::Reg::RegTensor<T> vdExp1;
        AscendC::Reg::RegTensor<uint16_t> vdMaxExp;

        AscendC::Reg::RegTensor<uint16_t> absMask16Bit;
        AscendC::Reg::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);

        AscendC::Reg::MaskReg Mask = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::UnalignReg ureg;

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            AscendC::Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, xAddr, vfLen16Double);
            AscendC::Reg::And(
                (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0,
                absMask16Bit, Mask);
            AscendC::Reg::And(
                (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1,
                absMask16Bit, Mask);
            AscendC::Reg::Max(
                vdMaxExp, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0,
                (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, Mask);
            AscendC::Reg::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, Mask);
            AscendC::Reg::StoreUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, ureg, elementAfterReduce_);
        }
        AscendC::Reg::StoreUnAlignPost(maxExpAddr, ureg, 0);
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ComputeScaleOCP(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* scaleLocalAddr,
    __ubuf__ uint16_t* recipScaleLocalAddr, uint16_t LoopNum1VF, uint32_t totalScaleNum){
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vdExp0;
        AscendC::Reg::RegTensor<T> vdExp1;
        AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
        AscendC::Reg::RegTensor<uint16_t> sharedExp;
        AscendC::Reg::RegTensor<uint16_t> scaleValue;
        AscendC::Reg::RegTensor<uint16_t> halfScale;
        AscendC::Reg::RegTensor<uint16_t> zeroRegTensor;

        AscendC::Reg::RegTensor<uint16_t> expMask;
        AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_BF16);
        AscendC::Reg::RegTensor<uint16_t> maxExpValue;
        AscendC::Reg::Duplicate(maxExpValue, fpEmax_);
        AscendC::Reg::RegTensor<uint16_t> scaleBias;
        AscendC::Reg::Duplicate(scaleBias, BF16_EXP_BIAS);
        AscendC::Reg::Duplicate(zeroRegTensor, 0);
        AscendC::Reg::RegTensor<uint16_t> nanRegTensor;
        AscendC::Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        AscendC::Reg::RegTensor<uint16_t> specialExpRegTensor;
        AscendC::Reg::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        AscendC::Reg::MaskReg cmpResult;
        AscendC::Reg::MaskReg zeroMask;
        AscendC::Reg::MaskReg invalidDataMask;
        AscendC::Reg::MaskReg specialDataMask;
        AscendC::Reg::MaskReg preMaskScale;

        for (uint16_t i = 0; i < LoopNum1VF; i++) {
            preMaskScale = AscendC::Reg::UpdateMask<uint16_t>(totalScaleNum);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, maxExpAddr, vfLen16);
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale); // INF/NAN
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
            AscendC::Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

            AscendC::Reg::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);
            AscendC::Reg::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
            AscendC::Reg::Select<uint16_t>(scaleValue, sharedExp, expMask, cmpResult);
            AscendC::Reg::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_NORM>(scaleLocalAddr, scaleValue, vfLen16, preMaskScale);

            AscendC::Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            AscendC::Reg::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            AscendC::Reg::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::Reg::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            AscendC::Reg::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_NORM>(recipScaleLocalAddr, halfScale, vfLen16, preMaskScale);
        }
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ComputeScaleDynamicDtypeRange(__ubuf__ uint16_t* maxExpAddr,
    __ubuf__ uint16_t* scaleLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, uint16_t LoopNum1VF, uint32_t totalScaleNum){
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
        AscendC::Reg::RegTensor<uint16_t> vdMaxExpAdd;
        AscendC::Reg::RegTensor<uint16_t> vdMaxExpOnly;
        AscendC::Reg::RegTensor<uint16_t> sharedExp;
        AscendC::Reg::RegTensor<uint16_t> scaleValue;
        AscendC::Reg::RegTensor<uint16_t> halfScale;
        AscendC::Reg::RegTensor<uint16_t> zeroRegTensor;

        AscendC::Reg::RegTensor<uint16_t> expMask;
        AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_BF16);
        AscendC::Reg::RegTensor<uint16_t> addValue;
        AscendC::Reg::Duplicate(addValue, addValueBit);
        AscendC::Reg::RegTensor<uint16_t> maxExpValue;
        AscendC::Reg::Duplicate(maxExpValue, FP4_E2M1_BF16_MAX_EXP);
        AscendC::Reg::RegTensor<uint16_t> scaleBias;
        AscendC::Reg::Duplicate(scaleBias, BF16_EXP_BIAS);
        AscendC::Reg::Duplicate(zeroRegTensor, 0);
        AscendC::Reg::RegTensor<uint16_t> nanRegTensor;
        AscendC::Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        AscendC::Reg::RegTensor<uint16_t> specialExpRegTensor;
        AscendC::Reg::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        AscendC::Reg::MaskReg cmpResult;
        AscendC::Reg::MaskReg zeroMask;
        AscendC::Reg::MaskReg invalidDataMask;
        AscendC::Reg::MaskReg specialDataMask;
        AscendC::Reg::MaskReg preMaskScale;

        for (uint16_t i = 0; i < LoopNum1VF; i++) {
            preMaskScale = AscendC::Reg::UpdateMask<uint16_t>(totalScaleNum);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, maxExpAddr, vfLen16);
            AscendC::Reg::And(vdMaxExpOnly, vdMaxExp, expMask, preMaskScale);        // 提取指数位
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExpOnly, expMask, preMaskScale); // INF/NAN
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExpOnly, zeroRegTensor, preMaskScale);
            AscendC::Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExpOnly, maxExpValue, preMaskScale);

            AscendC::Reg::Add(vdMaxExpAdd, vdMaxExp, addValue, preMaskScale);       // 进位后的结果
            AscendC::Reg::And(vdMaxExpAdd, vdMaxExpAdd, expMask, preMaskScale);     // 进位后的指数位
            AscendC::Reg::Select<uint16_t>(vdMaxExpAdd, maxExpValue, vdMaxExpAdd, invalidDataMask);
            AscendC::Reg::Sub(sharedExp, vdMaxExpAdd, maxExpValue, preMaskScale);
            AscendC::Reg::Select<uint16_t>(scaleValue, sharedExp, expMask, cmpResult);
            AscendC::Reg::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_NORM>(scaleLocalAddr, scaleValue, vfLen16, preMaskScale);

            AscendC::Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            AscendC::Reg::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            AscendC::Reg::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::Reg::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            AscendC::Reg::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_NORM>(recipScaleLocalAddr, halfScale, vfLen16, preMaskScale);
        }
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ComputeScalecuBLAS(__ubuf__ uint16_t* maxExpAddr,
    __ubuf__ uint16_t* scaleLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, uint16_t LoopNumHalfVF,
    uint32_t totalScaleNum){
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> max16;
        AscendC::Reg::RegTensor<uint32_t> max32;
        AscendC::Reg::RegTensor<uint32_t> exp32;
        AscendC::Reg::RegTensor<uint32_t> man32;
        AscendC::Reg::RegTensor<uint32_t> normalExp32;
        AscendC::Reg::RegTensor<uint32_t> expAddOne32;
        AscendC::Reg::RegTensor<uint32_t> extractExp;
        AscendC::Reg::RegTensor<uint16_t> expOut;
        AscendC::Reg::RegTensor<uint32_t> halfScale;
        AscendC::Reg::RegTensor<uint16_t> recExpOut;

        AscendC::Reg::RegTensor<uint32_t> invMax;
        AscendC::Reg::Duplicate(invMax, dtypeMax);
        AscendC::Reg::RegTensor<uint32_t> manMaskFP32;
        AscendC::Reg::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
        AscendC::Reg::RegTensor<uint32_t> expMask;
        AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_FP32);
        AscendC::Reg::RegTensor<uint32_t> zeroRegTensor32;
        AscendC::Reg::Duplicate(zeroRegTensor32, 0);
        AscendC::Reg::RegTensor<uint32_t> scaleBias;
        AscendC::Reg::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
        AscendC::Reg::RegTensor<uint32_t> nanRegTensor;
        AscendC::Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
        AscendC::Reg::RegTensor<uint32_t> fp8NanRegTensor;
        AscendC::Reg::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);

        AscendC::Reg::MaskReg cmpResult;
        AscendC::Reg::MaskReg zeroMask;
        AscendC::Reg::MaskReg p0;
        AscendC::Reg::MaskReg p1;
        AscendC::Reg::MaskReg p2;
        AscendC::Reg::MaskReg preMaskScale;

        static constexpr AscendC::Reg::CastTrait castTraitHalf2Float = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

        for (uint16_t i = 0; i < LoopNumHalfVF; i++) {
            preMaskScale = AscendC::Reg::UpdateMask<uint32_t>(totalScaleNum);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::LoadDist::DIST_UNPACK_B16>(max16, maxExpAddr, vfLen32);

            AscendC::Reg::Cast<float, T, castTraitHalf2Float>(
                (AscendC::Reg::RegTensor<float>&)max32, (AscendC::Reg::RegTensor<T>&)max16, preMaskScale);
            AscendC::Reg::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
            AscendC::Reg::Compare<uint32_t, CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);

            AscendC::Reg::Mul(
                (AscendC::Reg::RegTensor<float>&)max32, (AscendC::Reg::RegTensor<float>&)max32,
                (AscendC::Reg::RegTensor<float>&)invMax, preMaskScale);
            AscendC::Reg::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
            AscendC::Reg::And(man32, max32, manMaskFP32, preMaskScale);

            AscendC::Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, exp32, zeroForAll, preMaskScale);
            AscendC::Reg::CompareScalar<uint32_t, CMPMODE::LT>(p1, exp32, Exp254, preMaskScale);
            AscendC::Reg::CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, zeroForAll, preMaskScale);
            AscendC::Reg::MaskAnd(p0, p0, p1, preMaskScale);
            AscendC::Reg::MaskAnd(p0, p0, p2, preMaskScale);

            AscendC::Reg::CompareScalar<uint32_t, CMPMODE::EQ>(p1, exp32, zeroForAll, preMaskScale);
            AscendC::Reg::CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, halfForMan, preMaskScale);
            AscendC::Reg::MaskAnd(p1, p1, p2, preMaskScale);
            AscendC::Reg::MaskOr(p0, p0, p1, preMaskScale);

            AscendC::Reg::Adds(expAddOne32, exp32, 1, preMaskScale);
            AscendC::Reg::Select(extractExp, expAddOne32, exp32, p0);
            AscendC::Reg::Select<uint32_t>(extractExp, extractExp, fp8NanRegTensor, cmpResult);
            AscendC::Reg::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
            AscendC::Reg::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);

            AscendC::Reg::StoreAlign<
                uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_PACK_B32>(
                scaleLocalAddr, (AscendC::Reg::RegTensor<uint16_t>&)extractExp, vfLen32, preMaskScale);

            AscendC::Reg::Sub(halfScale, scaleBias, extractExp, preMaskScale);
            AscendC::Reg::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::Reg::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);

            AscendC::Reg::StoreAlign<
                uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_PACK_B32>(
                recipScaleLocalAddr, (AscendC::Reg::RegTensor<uint16_t>&)halfScale, vfLen32, preMaskScale);
        }
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ComputeScalecuBLASFP4(__ubuf__ uint16_t* maxExpAddr,
    __ubuf__ uint16_t* scaleLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr, uint16_t LoopNumHalfVF,
    uint32_t totalScaleNum){
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> max16;
        AscendC::Reg::RegTensor<uint32_t> max32;
        AscendC::Reg::RegTensor<uint32_t> exp32;
        AscendC::Reg::RegTensor<uint32_t> man32;
        AscendC::Reg::RegTensor<uint32_t> normalExp32;
        AscendC::Reg::RegTensor<uint32_t> expAddOne32;
        AscendC::Reg::RegTensor<uint32_t> extractExp;
        AscendC::Reg::RegTensor<uint16_t> expOut;
        AscendC::Reg::RegTensor<uint32_t> halfScale;
        AscendC::Reg::RegTensor<uint16_t> recExpOut;

        AscendC::Reg::RegTensor<uint32_t> manMaskFP32;
        AscendC::Reg::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
        AscendC::Reg::RegTensor<uint32_t> expMask;
        AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_FP32);
        AscendC::Reg::RegTensor<uint32_t> zeroRegTensor32;
        AscendC::Reg::Duplicate(zeroRegTensor32, 0);
        AscendC::Reg::RegTensor<uint32_t> scaleBias;
        AscendC::Reg::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
        AscendC::Reg::RegTensor<uint32_t> nanRegTensor;
        AscendC::Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
        AscendC::Reg::RegTensor<uint32_t> fp4NanRegTensor;
        AscendC::Reg::Duplicate(fp4NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);
        AscendC::Reg::RegTensor<float> maxDtype;
        AscendC::Reg::Duplicate(maxDtype, dstTypeMax_);

        AscendC::Reg::MaskReg cmpResult;
        AscendC::Reg::MaskReg zeroMask;
        AscendC::Reg::MaskReg p0;
        AscendC::Reg::MaskReg p1;
        AscendC::Reg::MaskReg p2;
        AscendC::Reg::MaskReg preMaskScale;

        static constexpr AscendC::Reg::DivSpecificMode mode = {
            AscendC::Reg::MaskMergeMode::ZEROING, true};

        static constexpr AscendC::Reg::CastTrait castTraitHalf2Float = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

        for (uint16_t i = 0; i < LoopNumHalfVF; i++) {
            preMaskScale = AscendC::Reg::UpdateMask<uint32_t>(totalScaleNum);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::LoadDist::DIST_UNPACK_B16>(max16, maxExpAddr, vfLen32);

            AscendC::Reg::Cast<float, T, castTraitHalf2Float>(
                (AscendC::Reg::RegTensor<float>&)max32, (AscendC::Reg::RegTensor<T>&)max16, preMaskScale);
            AscendC::Reg::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
            AscendC::Reg::Compare<uint32_t, CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);
         
            AscendC::Reg::Div<float, &mode>(
                (AscendC::Reg::RegTensor<float>&)max32, (AscendC::Reg::RegTensor<float>&)max32,
                maxDtype, preMaskScale);

            AscendC::Reg::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
            AscendC::Reg::And(man32, max32, manMaskFP32, preMaskScale);

            AscendC::Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, exp32, zeroForAll, preMaskScale);
            AscendC::Reg::CompareScalar<uint32_t, CMPMODE::LT>(p1, exp32, Exp254, preMaskScale);
            AscendC::Reg::CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, zeroForAll, preMaskScale);
            AscendC::Reg::MaskAnd(p0, p0, p1, preMaskScale);
            AscendC::Reg::MaskAnd(p0, p0, p2, preMaskScale);

            AscendC::Reg::Adds(expAddOne32, exp32, 1, preMaskScale);
            AscendC::Reg::Select(extractExp, expAddOne32, exp32, p0);
            AscendC::Reg::Select<uint32_t>(extractExp, extractExp, fp4NanRegTensor, cmpResult);
            AscendC::Reg::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
            AscendC::Reg::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);

            AscendC::Reg::StoreAlign<
                uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_PACK_B32>(
                scaleLocalAddr, (AscendC::Reg::RegTensor<uint16_t>&)extractExp, vfLen32, preMaskScale);

            AscendC::Reg::Sub(halfScale, scaleBias, extractExp, preMaskScale);
            AscendC::Reg::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::Reg::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);

            AscendC::Reg::StoreAlign<
                uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_PACK_B32>(
                recipScaleLocalAddr, (AscendC::Reg::RegTensor<uint16_t>&)halfScale, vfLen32, preMaskScale);
        }
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ComputeDataFp4(__ubuf__ T* xAddr, __ubuf__ uint16_t* scaleAddr,
    __ubuf__ uint16_t* recipScaleAddr, __ubuf__ T* yAddr, uint16_t LoopNum2VF, uint32_t totalNum)
{
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vdExp0;
        AscendC::Reg::RegTensor<T> vdExp1;
        // AscendC::Reg::RegTensor<T> vdExp0Convert;
        // AscendC::Reg::RegTensor<T> vdExp1Convert;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16Zero;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16One;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16Zero;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16One;
        AscendC::Reg::RegTensor<float> vdExp0FP32Zero;
        AscendC::Reg::RegTensor<float> vdExp0FP32One;
        AscendC::Reg::RegTensor<float> vdExp1FP32Zero;
        AscendC::Reg::RegTensor<float> vdExp1FP32One;

        // AscendC::Reg::RegTensor<bfloat16_t> vdBF16Exp0FP4;
        // AscendC::Reg::RegTensor<bfloat16_t> vdBF16Exp1FP4;
        AscendC::Reg::RegTensor<U> vdExp0FP4;
        AscendC::Reg::RegTensor<U> vdExp1FP4;
        AscendC::Reg::RegTensor<uint16_t> halfScaleForMul;
        AscendC::Reg::RegTensor<uint32_t> halfScaleForMulFP32;
        AscendC::Reg::RegTensor<uint16_t> scaleForMul;
        AscendC::Reg::RegTensor<uint16_t> yOut0;
        AscendC::Reg::RegTensor<uint16_t> yOut1;

        AscendC::Reg::MaskReg halfMask = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg floatMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg storeMask1;
        AscendC::Reg::MaskReg storeMask2;

        static constexpr AscendC::Reg::CastTrait castTraitBf16ToU = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, roundMode};
        static constexpr AscendC::Reg::CastTrait castTraitUToBf16 = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::Reg::CastTrait castTraitT2Fp32Zero = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::Reg::CastTrait castTraitT2Fp32One = {
            AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::Reg::CastTrait castTraitFp32ToBf16 = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
            AscendC::Reg::MaskMergeMode::ZEROING, roundMode};
        static constexpr AscendC::Reg::CastTrait castTraitBf162Half = {
            AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::NO_SAT,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        // static constexpr AscendC::Reg::CastTrait castTraitHalf2Bf16 = {
        //     AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN,
        //     AscendC::Reg::MaskMergeMode::ZEROING, toBf16RoundMode};     

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            storeMask1 = AscendC::Reg::UpdateMask<uint16_t>(totalNum);
            storeMask2 = AscendC::Reg::UpdateMask<uint16_t>(totalNum);
            Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, xAddr, vfLen16Double); // X
            Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, recipScaleAddr, elementAfterReduce_);  // 1/scale
            Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_E2B_B16>(
                scaleForMul, scaleAddr, elementAfterReduce_);   // scale

            if constexpr (ops::IsSame<T, half>::value) {
                // AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, halfMask);
                // AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, halfMask);
                // AscendC::Reg::Mul(
                //     vdExp0BF16, vdExp0BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul, halfMask);
                // AscendC::Reg::Mul(
                //     vdExp1BF16, vdExp1BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul, halfMask);
                // AscendC::Reg::Cast<U, bfloat16_t, castTraitBf16ToU>(vdExp0FP4, vdExp0BF16, halfMask);
                // AscendC::Reg::Cast<U, bfloat16_t, castTraitBf16ToU>(vdExp1FP4, vdExp1BF16, halfMask);
                // AscendC::Reg::Cast<bfloat16_t, U, castTraitUToBf16>(vdExp0BF16, vdExp0FP4, halfMask);
                // AscendC::Reg::Cast<bfloat16_t, U, castTraitUToBf16>(vdExp1BF16, vdExp1FP4, halfMask);
                // AscendC::Reg::Mul(
                //     vdExp0BF16, vdExp0BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)scaleForMul, halfMask);
                // AscendC::Reg::Mul(
                //     vdExp1BF16, vdExp1BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)scaleForMul, halfMask);
                // AscendC::Reg::Interleave(vdExp0BF16, vdExp1BF16, vdExp0BF16, vdExp1BF16);
                // AscendC::Reg::Cast<T, bfloat16_t, castTraitBf162Half>((AscendC::Reg::RegTensor<T>&)yOut0, vdExp0BF16, halfMask);
                // AscendC::Reg::Cast<T, bfloat16_t, castTraitBf162Half>((AscendC::Reg::RegTensor<T>&)yOut1, vdExp1BF16, halfMask);

                Reg::Cast<float, bfloat16_t, castTraitT2Fp32Zero>((Reg::RegTensor<float>&)halfScaleForMulFP32,
                    (Reg::RegTensor<bfloat16_t>&)halfScaleForMul, halfMask);
                Reg::Cast<float, T, castTraitT2Fp32Zero>(vdExp0FP32Zero, vdExp0, halfMask);
                Reg::Cast<float, T, castTraitT2Fp32One>(vdExp0FP32One, vdExp0, halfMask);
                Reg::Cast<float, T, castTraitT2Fp32Zero>(vdExp1FP32Zero, vdExp1, halfMask);
                Reg::Cast<float, T, castTraitT2Fp32One>(vdExp1FP32One, vdExp1, halfMask);
                
                Reg::Mul(vdExp0FP32Zero, vdExp0FP32Zero, (Reg::RegTensor<float>&)halfScaleForMulFP32, floatMask);
                Reg::Mul(vdExp0FP32One, vdExp0FP32One, (Reg::RegTensor<float>&)halfScaleForMulFP32, floatMask);
                Reg::Mul(vdExp1FP32Zero, vdExp1FP32Zero, (Reg::RegTensor<float>&)halfScaleForMulFP32, floatMask);
                Reg::Mul(vdExp1FP32One, vdExp1FP32One, (Reg::RegTensor<float>&)halfScaleForMulFP32, floatMask);

                ComputeFP4FromHalf<toBf16RoundMode, roundMode>(vdExp0FP32Zero);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode>(vdExp0FP32One);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode>(vdExp1FP32Zero);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode>(vdExp1FP32One);

                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdExp0BF16Zero, vdExp0FP32Zero, floatMask);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdExp0BF16One, vdExp0FP32One, floatMask);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdExp1BF16Zero, vdExp1FP32Zero, floatMask);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdExp1BF16One, vdExp1FP32One, floatMask);

                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                    (Reg::RegTensor<uint16_t>&)vdExp0BF16Zero, (Reg::RegTensor<uint32_t>&)vdExp0BF16Zero);
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                    (Reg::RegTensor<uint16_t>&)vdExp0BF16One, (Reg::RegTensor<uint32_t>&)vdExp0BF16One);
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                    (Reg::RegTensor<uint16_t>&)vdExp1BF16Zero, (Reg::RegTensor<uint32_t>&)vdExp1BF16Zero);
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                    (Reg::RegTensor<uint16_t>&)vdExp1BF16One, (Reg::RegTensor<uint32_t>&)vdExp1BF16One);
                
                Reg::Interleave(vdExp0BF16Zero, vdExp0BF16One, vdExp0BF16Zero, vdExp0BF16One);
                Reg::Interleave(vdExp1BF16Zero, vdExp1BF16One, vdExp1BF16Zero, vdExp1BF16One);
                Reg::Interleave(vdExp0BF16Zero, vdExp1BF16Zero, vdExp0BF16Zero, vdExp1BF16Zero);

                Reg::Cast<U, bfloat16_t, castTraitBf16ToU>(vdExp0FP4, vdExp0BF16Zero, halfMask);
                Reg::Cast<U, bfloat16_t, castTraitBf16ToU>(vdExp1FP4, vdExp1BF16Zero, halfMask);

                Reg::Cast<bfloat16_t, U, castTraitUToBf16>(vdExp0BF16, vdExp0FP4, halfMask);
                Reg::Cast<bfloat16_t, U, castTraitUToBf16>(vdExp1BF16, vdExp1FP4, halfMask);
                Reg::Mul(vdExp0BF16, vdExp0BF16, (Reg::RegTensor<bfloat16_t>&)scaleForMul, halfMask);
                Reg::Mul(vdExp1BF16, vdExp1BF16, (Reg::RegTensor<bfloat16_t>&)scaleForMul, halfMask);
                Reg::Cast<T, bfloat16_t, castTraitBf162Half>((Reg::RegTensor<T>&)yOut0, vdExp0BF16, halfMask);
                Reg::Cast<T, bfloat16_t, castTraitBf162Half>((Reg::RegTensor<T>&)yOut1, vdExp1BF16, halfMask);
            } else {
                Reg::Mul(vdExp0, vdExp0, (Reg::RegTensor<T>&)halfScaleForMul, halfMask);
                Reg::Mul(vdExp1, vdExp1, (Reg::RegTensor<T>&)halfScaleForMul, halfMask);
                Reg::Cast<U, T, castTraitBf16ToU>(vdExp0FP4, vdExp0, halfMask);
                Reg::Cast<U, T, castTraitBf16ToU>(vdExp1FP4, vdExp1, halfMask);
                Reg::Cast<T, U, castTraitUToBf16>(vdExp0BF16, vdExp0FP4, halfMask);
                Reg::Cast<T, U, castTraitUToBf16>(vdExp1BF16, vdExp1FP4, halfMask);
                Reg::Mul(vdExp0BF16, vdExp0BF16, (Reg::RegTensor<bfloat16_t>&)scaleForMul, halfMask);
                Reg::Mul(vdExp1BF16, vdExp1BF16, (Reg::RegTensor<bfloat16_t>&)scaleForMul, halfMask);
                Reg::Interleave(yOut0, yOut1, (Reg::RegTensor<uint16_t>&)vdExp0BF16, (Reg::RegTensor<uint16_t>&)vdExp1BF16);
            }
            AscendC::Reg::StoreAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM>(
                yAddr, (AscendC::Reg::RegTensor<T>&)yOut0, vfLen16, storeMask1);
            AscendC::Reg::StoreAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM>(
                yAddr, (AscendC::Reg::RegTensor<T>&)yOut1, vfLen16, storeMask2);
        }
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ComputeFP4FromHalf(Reg::RegTensor<float>& Reg)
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
        // fp4x2_e2m1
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

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::ComputeDataFp8(__ubuf__ T* xAddr, __ubuf__ uint16_t* scaleAddr,
    __ubuf__ uint16_t* recipScaleAddr, __ubuf__ T* yAddr,uint16_t LoopNum2VF, uint32_t totalNum){
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> halfScaleForMul;
        AscendC::Reg::RegTensor<uint16_t> scaleForMul;
        AscendC::Reg::RegTensor<float> floatHalfScaleForMul;
        AscendC::Reg::RegTensor<T> vdExp0;
        AscendC::Reg::RegTensor<T> vdExp1;
        AscendC::Reg::RegTensor<T> vdExp0Convert;
        AscendC::Reg::RegTensor<T> vdExp1Convert;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16Zero;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16One;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16Zero;
        AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16One;
        AscendC::Reg::RegTensor<float> vdExp0FP32Zero;
        AscendC::Reg::RegTensor<float> vdExp0FP32One;
        AscendC::Reg::RegTensor<float> vdExp1FP32Zero;
        AscendC::Reg::RegTensor<float> vdExp1FP32One;
        AscendC::Reg::RegTensor<U> vdExp0FP8Zero;
        AscendC::Reg::RegTensor<U> vdExp0FP8One;
        AscendC::Reg::RegTensor<U> vdExp1FP8Zero;
        AscendC::Reg::RegTensor<U> vdExp1FP8One;
        AscendC::Reg::RegTensor<uint16_t> vdExp0BF16PackZero;
        AscendC::Reg::RegTensor<uint16_t> vdExp0BF16PackOne;
        AscendC::Reg::RegTensor<uint16_t> vdExp1BF16PackZero;
        AscendC::Reg::RegTensor<uint16_t> vdExp1BF16PackOne;

        AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg maskAll32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg storeMask1;
        AscendC::Reg::MaskReg storeMask2;

        static constexpr AscendC::Reg::CastTrait castTraitZero = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::Reg::CastTrait castTraitOne = {
            AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::Reg::CastTrait castTrait32to8 = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::Reg::CastTrait castTrait8to32 = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::Reg::CastTrait castTraitf32tobf16 = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};   // 确认RoundMode模式
        static constexpr AscendC::Reg::CastTrait castTraitBf162Half = {
            AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::NO_SAT,
            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            storeMask1 = AscendC::Reg::UpdateMask<uint16_t>(totalNum);
            storeMask2 = AscendC::Reg::UpdateMask<uint16_t>(totalNum);
            AscendC::Reg::LoadAlign<
                T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, xAddr, vfLen16Double); // X
            AscendC::Reg::LoadAlign<
                uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, recipScaleAddr, elementAfterReduce_);  // 1/scale
            AscendC::Reg::LoadAlign<
                uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_E2B_B16>(
                scaleForMul, scaleAddr, elementAfterReduce_);   // scale
            if constexpr (ops::IsSame<T, half>::value) {
                AscendC::Reg::Cast<float, bfloat16_t, castTraitZero>(
                    floatHalfScaleForMul, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);

                AscendC::Reg::Cast<float, T, castTraitZero>(vdExp0FP32Zero, vdExp0, maskAll);
                AscendC::Reg::Cast<float, T, castTraitOne>(vdExp0FP32One, vdExp0, maskAll);
                AscendC::Reg::Mul(vdExp0FP32Zero, vdExp0FP32Zero, floatHalfScaleForMul, maskAll);
                AscendC::Reg::Mul(vdExp0FP32One, vdExp0FP32One, floatHalfScaleForMul, maskAll);
                AscendC::Reg::Cast<U, float, castTrait32to8>(vdExp0FP8Zero, vdExp0FP32Zero, maskAll32);
                AscendC::Reg::Cast<U, float, castTrait32to8>(vdExp0FP8One, vdExp0FP32One, maskAll32);
                AscendC::Reg::Cast<float, U, castTrait8to32>(vdExp0FP32Zero, vdExp0FP8Zero, maskAll32);
                AscendC::Reg::Cast<float, U, castTrait8to32>(vdExp0FP32One, vdExp0FP8One, maskAll32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitf32tobf16>(vdExp0BF16Zero, vdExp0FP32Zero, maskAll32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitf32tobf16>(vdExp0BF16One, vdExp0FP32One, maskAll32);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(vdExp0BF16PackZero, (AscendC::Reg::RegTensor<uint32_t>&)vdExp0BF16Zero);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(vdExp0BF16PackOne, (AscendC::Reg::RegTensor<uint32_t>&)vdExp0BF16One);
                AscendC::Reg::Interleave(vdExp0BF16PackZero, vdExp0BF16PackOne, vdExp0BF16PackZero, vdExp0BF16PackOne);
                AscendC::Reg::Mul((AscendC::Reg::RegTensor<bfloat16_t>&)vdExp0BF16PackZero, (AscendC::Reg::RegTensor<bfloat16_t>&)vdExp0BF16PackZero, (AscendC::Reg::RegTensor<bfloat16_t>&)scaleForMul, maskAll);
                AscendC::Reg::Cast<T, bfloat16_t, castTraitBf162Half>((AscendC::Reg::RegTensor<T>&)vdExp0BF16PackZero, (AscendC::Reg::RegTensor<bfloat16_t>&)vdExp0BF16PackZero, maskAll);  //castTraitBf162Half 的参数是什么？

                AscendC::Reg::Cast<float, T, castTraitZero>(vdExp1FP32Zero, vdExp1, maskAll);
                AscendC::Reg::Cast<float, T, castTraitOne>(vdExp1FP32One, vdExp1, maskAll);
                AscendC::Reg::Mul(vdExp1FP32Zero, vdExp1FP32Zero, floatHalfScaleForMul, maskAll);
                AscendC::Reg::Mul(vdExp1FP32One, vdExp1FP32One, floatHalfScaleForMul, maskAll);
                AscendC::Reg::Cast<U, float, castTrait32to8>(vdExp1FP8Zero, vdExp1FP32Zero, maskAll32);
                AscendC::Reg::Cast<U, float, castTrait32to8>(vdExp1FP8One, vdExp1FP32One, maskAll32);
                AscendC::Reg::Cast<float, U, castTrait8to32>(vdExp1FP32Zero, vdExp1FP8Zero, maskAll32);
                AscendC::Reg::Cast<float, U, castTrait8to32>(vdExp1FP32One, vdExp1FP8One, maskAll32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitf32tobf16>(vdExp1BF16Zero, vdExp1FP32Zero, maskAll32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitf32tobf16>(vdExp1BF16One, vdExp1FP32One, maskAll32);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(vdExp1BF16PackZero, (AscendC::Reg::RegTensor<uint32_t>&)vdExp1BF16Zero);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(vdExp1BF16PackOne, (AscendC::Reg::RegTensor<uint32_t>&)vdExp1BF16One);
                AscendC::Reg::Interleave(vdExp1BF16PackZero, vdExp1BF16PackOne, vdExp1BF16PackZero, vdExp1BF16PackOne);
                AscendC::Reg::Mul((AscendC::Reg::RegTensor<bfloat16_t>&)vdExp1BF16PackZero, (AscendC::Reg::RegTensor<bfloat16_t>&)vdExp1BF16PackZero, (AscendC::Reg::RegTensor<bfloat16_t>&)scaleForMul, maskAll);
                AscendC::Reg::Cast<T, bfloat16_t, castTraitBf162Half>((AscendC::Reg::RegTensor<T>&)vdExp1BF16PackZero, (AscendC::Reg::RegTensor<bfloat16_t>&)vdExp1BF16PackZero, maskAll);    //castTraitBf162Half 的参数是什么？

                AscendC::Reg::Interleave(vdExp0BF16PackZero, vdExp1BF16PackZero, vdExp0BF16PackZero, vdExp1BF16PackZero);
            } else {
                AscendC::Reg::Mul(vdExp0, vdExp0, (AscendC::Reg::RegTensor<T>&)halfScaleForMul, maskAll);
                AscendC::Reg::Mul(vdExp1, vdExp1, (AscendC::Reg::RegTensor<T>&)halfScaleForMul, maskAll);

                AscendC::Reg::Cast<float, T, castTraitZero>(vdExp0FP32Zero, vdExp0, maskAll);
                AscendC::Reg::Cast<float, T, castTraitOne>(vdExp0FP32One, vdExp0, maskAll);
                AscendC::Reg::Cast<U, float, castTrait32to8>(vdExp0FP8Zero, vdExp0FP32Zero, maskAll);
                AscendC::Reg::Cast<U, float, castTrait32to8>(vdExp0FP8One, vdExp0FP32One, maskAll);
                AscendC::Reg::Cast<float, U, castTrait8to32>(vdExp0FP32Zero, vdExp0FP8Zero, maskAll32);
                AscendC::Reg::Cast<float, U, castTrait8to32>(vdExp0FP32One, vdExp0FP8One, maskAll32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitf32tobf16>(vdExp0BF16Zero, vdExp0FP32Zero, maskAll32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitf32tobf16>(vdExp0BF16One, vdExp0FP32One, maskAll32);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(vdExp0BF16PackZero, (AscendC::Reg::RegTensor<uint32_t>&)vdExp0BF16Zero);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(vdExp0BF16PackOne, (AscendC::Reg::RegTensor<uint32_t>&)vdExp0BF16One);
                AscendC::Reg::Interleave(vdExp0BF16PackZero, vdExp0BF16PackOne, vdExp0BF16PackZero, vdExp0BF16PackOne);
                AscendC::Reg::Mul((AscendC::Reg::RegTensor<bfloat16_t>&)vdExp0BF16PackZero, (AscendC::Reg::RegTensor<bfloat16_t>&)vdExp0BF16PackZero, (AscendC::Reg::RegTensor<bfloat16_t>&)scaleForMul, maskAll);

                AscendC::Reg::Cast<float, T, castTraitZero>(vdExp1FP32Zero, vdExp1, maskAll);
                AscendC::Reg::Cast<float, T, castTraitOne>(vdExp1FP32One, vdExp1, maskAll);
                AscendC::Reg::Cast<U, float, castTrait32to8>(vdExp1FP8Zero, vdExp1FP32Zero, maskAll);
                AscendC::Reg::Cast<U, float, castTrait32to8>(vdExp1FP8One, vdExp1FP32One, maskAll);
                AscendC::Reg::Cast<float, U, castTrait8to32>(vdExp1FP32Zero, vdExp1FP8Zero, maskAll32);
                AscendC::Reg::Cast<float, U, castTrait8to32>(vdExp1FP32One, vdExp1FP8One, maskAll32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitf32tobf16>(vdExp1BF16Zero, vdExp1FP32Zero, maskAll32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitf32tobf16>(vdExp1BF16One, vdExp1FP32One, maskAll32);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(vdExp1BF16PackZero, (AscendC::Reg::RegTensor<uint32_t>&)vdExp1BF16Zero);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(vdExp1BF16PackOne, (AscendC::Reg::RegTensor<uint32_t>&)vdExp1BF16One);
                AscendC::Reg::Interleave(vdExp1BF16PackZero, vdExp1BF16PackOne, vdExp1BF16PackZero, vdExp1BF16PackOne);
                AscendC::Reg::Mul((AscendC::Reg::RegTensor<bfloat16_t>&)vdExp1BF16PackZero, (AscendC::Reg::RegTensor<bfloat16_t>&)vdExp1BF16PackZero, (AscendC::Reg::RegTensor<bfloat16_t>&)scaleForMul, maskAll);

                AscendC::Reg::Interleave(vdExp0BF16PackZero, vdExp1BF16PackZero, vdExp0BF16PackZero, vdExp1BF16PackZero);
            }
            AscendC::Reg::StoreAlign<
                T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM>(
                yAddr, (AscendC::Reg::RegTensor<T>&)vdExp0BF16PackZero, vfLen16, storeMask1);
            AscendC::Reg::StoreAlign<
                T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM>(
                yAddr, (AscendC::Reg::RegTensor<T>&)vdExp1BF16PackZero, vfLen16, storeMask2);
        }
    }
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::Compute(int64_t ubFactorRowBlockNum, int64_t ubFactorColBlockNum){
    uint32_t totalBlockNum = ubFactorRowBlockNum * ubFactorColBlockNum;             // 当前Ub内总的Block数量 = 当前Ub内总的计算出Scale数量
    uint32_t totalNum = totalBlockNum * blockSize_;

    uint16_t LoopNum2VF = ops::CeilDiv(static_cast<uint16_t>(totalBlockNum), elementAfterReduce_);                // 当前Ub内总的Block数量向上整除8，BlockSize=32，即得到双搬256个X的循环次数
    uint16_t LoopNum1VF = ops::CeilDiv(static_cast<uint16_t>(totalBlockNum), static_cast<uint16_t>(vfLen16));     // 当前Ub内总的Block数量向上整除128，即得到单搬128个max的循环次数
    uint16_t LoopNumHalfVF = ops::CeilDiv(static_cast<uint16_t>(totalBlockNum), static_cast<uint16_t>(vfLen32));  // 当前Ub内总的Block数量向上整除64，即得到单搬64个max的循环次数

    LocalTensor<T> xLocal = inQueue_.DeQue<T>();
    LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();
    LocalTensor<uint16_t> scaleLocal = scaleBuffer_.Get<uint16_t>();
    LocalTensor<uint16_t> recipScaleLocal = recipScaleBuffer_.Get<uint16_t>();
    LocalTensor<T> yLocal = outQueue_.AllocTensor<T>();

    auto xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
    auto maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
    auto scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
    auto recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());
    auto yLocalAddr = reinterpret_cast<__ubuf__ T*>(yLocal.GetPhyAddr());

    if constexpr (ops::IsSame<U, fp4x2_e1m2_t>::value || (ops::IsSame<U, fp4x2_e2m1_t>::value && SCALE_ALG == DIGIT_ZERO)) {
        ComputeMaxExpOCP(xLocalAddr, maxExpLocalAddr, LoopNum2VF);
        maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
        ComputeScaleOCP(maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr, LoopNum1VF, totalBlockNum);
        xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
        scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
        recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());
        if (roundMode_ == MODE_RINT) {
            ComputeDataFp4<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(xLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                yLocalAddr, LoopNum2VF, totalNum);
        } else if (roundMode_ == MODE_ROUND) {
            ComputeDataFp4<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(xLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                yLocalAddr, LoopNum2VF, totalNum);
        } else if (roundMode_ == MODE_FLOOR) {
            ComputeDataFp4<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(xLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                yLocalAddr, LoopNum2VF, totalNum);
        }
    } else if constexpr (ops::IsSame<U, fp4x2_e2m1_t>::value && SCALE_ALG == DIGIT_TWO) {
        if (dstTypeMax_ == DIGIT_ZERO_FLOAT || dstTypeMax_ == DIGIT_SIX_FLOAT || dstTypeMax_ == DIGIT_SEVEN_FLOAT) {
            ComputeMaxExpDynamicDtypeRange(xLocalAddr, maxExpLocalAddr, LoopNum2VF);
            maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
            ComputeScaleDynamicDtypeRange(maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr, LoopNum1VF, totalBlockNum);
            xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
            scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
            recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());
            if (roundMode_ == MODE_RINT) {
                ComputeDataFp4<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(xLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                    yLocalAddr, LoopNum2VF, totalNum);
            } else if (roundMode_ == MODE_ROUND) {
                ComputeDataFp4<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(xLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                    yLocalAddr, LoopNum2VF, totalNum);
            } else if (roundMode_ == MODE_FLOOR) {
                ComputeDataFp4<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(xLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                    yLocalAddr, LoopNum2VF, totalNum);
            }
        } else {
            ComputeMaxExpcuBLAS(xLocalAddr, maxExpLocalAddr, LoopNum2VF);
            maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
            ComputeScalecuBLASFP4(maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr, LoopNumHalfVF, totalBlockNum);
            xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
            scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
            recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());
            if (roundMode_ == MODE_RINT) {
                ComputeDataFp4<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(xLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                    yLocalAddr, LoopNum2VF, totalNum);
            } else if (roundMode_ == MODE_ROUND) {
                ComputeDataFp4<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(xLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                    yLocalAddr, LoopNum2VF, totalNum);
            } else if (roundMode_ == MODE_FLOOR) {
                ComputeDataFp4<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(xLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                    yLocalAddr, LoopNum2VF, totalNum);
            }
        }
    } else {
        if (SCALE_ALG == DIGIT_ZERO) {
            ComputeMaxExpOCP(xLocalAddr, maxExpLocalAddr, LoopNum2VF);
            maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
            ComputeScaleOCP(maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr, LoopNum1VF, totalBlockNum);
        } else if (SCALE_ALG == DIGIT_ONE) {
            ComputeMaxExpcuBLAS(xLocalAddr, maxExpLocalAddr, LoopNum2VF);
            maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
            ComputeScalecuBLAS(maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr, LoopNumHalfVF, totalBlockNum);
        }
        xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
        scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
        recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());
        ComputeDataFp8(xLocalAddr, scaleLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF, totalNum);
    }
    inQueue_.FreeTensor(xLocal);
    outQueue_.EnQue(yLocal);
    return;
}

template <typename T, typename U, int64_t SCALE_ALG>
__aicore__ inline void FakeMxQuantTailAxis<T, U, SCALE_ALG>::Process()
{
    if (coreIdx_ >= usedCoreNum_) {
        return;
    }
    int64_t dim0LoopIdx = 0;
    int64_t dim1LoopIdx = 0;
    for (dim0LoopIdx = 0; dim0LoopIdx < ubFactorRowLoopNum_ - 1; dim0LoopIdx++) {
        for (dim1LoopIdx = 0; dim1LoopIdx < ubFactorColLoopNum_ - 1; dim1LoopIdx++) {
            CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColNormalBlockLen_);
            Compute(ubFactorRowNormalBlockNum_, ubFactorColNormalBlockNum_);
            CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColNormalBlockLen_);
        }
        CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColTailBlockLen_);
        Compute(ubFactorRowNormalBlockNum_, ubFactorColTailBlockNum_);
        CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColTailBlockLen_);
    }
    for (dim1LoopIdx = 0; dim1LoopIdx < ubFactorColLoopNum_ - 1; dim1LoopIdx++) {
        CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColNormalBlockLen_);
        Compute(ubFactorRowTailBlockNum_, ubFactorColNormalBlockNum_);
        CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColNormalBlockLen_);
    }
    CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColTailBlockLen_);
    Compute(ubFactorRowTailBlockNum_, ubFactorColTailBlockNum_);
    CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColTailBlockLen_);
    return;
}
}
#endif // FAKE_MX_QUANT_TAIL_AXIS_H