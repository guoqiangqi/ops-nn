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
 * \file block_epilogue_rotate_quant.h
 * \brief Block epilogue for rotate quantization with MX FP4 support
 */

#pragma once
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "fusion/default_fusion_op.h"
#define FLOAT_OVERFLOW_MODE_CTRL 60

struct RotateQuantShapeInfo {
    int64_t M;
    int64_t N;
    int64_t B;
    int64_t Mceil;
    int64_t Nceil;
};

namespace Cmct {
namespace Gemm {
namespace Block {

template <
    typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_,
    typename FusionOp_ = DefaultFusion<DataTypeOut_, DataTypeIn_>>
class BlockEpilogueRotateQuant {
public:
    using DataTypeIn = DataTypeIn_;
    using DataTypeOut = DataTypeOut_;
    using DataTypeScale = DataTypeScale_;
    using FusionOp = FusionOp_;

    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = Shape<int64_t, int64_t, int64_t, int64_t>;

    struct Arguments {
        GM_ADDR outGmAddr{nullptr};
        GM_ADDR scaleGmAddr{nullptr};
    };

    struct Params {
        GM_ADDR outGmAddr{nullptr};
        GM_ADDR scaleGmAddr{nullptr};
    };

    __aicore__ inline BlockEpilogueRotateQuant() {}

    __aicore__ inline void Init(
        Params const& params, const ProblemShape& problemShape, bfloat16_t alpha, bool needClamp, int64_t axis,
        int64_t roundMode, int64_t scaleAlg, float dstTypeMax, float invDstTypeMax)
    {
        // 饱和模式由单指令设置生效
        SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
        InitGlobalBuffer(params);
        InitProblemShape(problemShape);
        InitQuantParams(alpha, needClamp, axis, roundMode, scaleAlg, dstTypeMax, invDstTypeMax);
        InitLocalBuffer();
        InitEventIds();
    }

    __aicore__ inline void Quant(uint64_t offset, int64_t blkM, int64_t k)
    {
        uint32_t mnSize = blkM * k;
        uint64_t yOffset = offset * static_cast<uint64_t>(k);
        ComputeMxQuant(xTensor_, yTensor_, eMaxTensor_, scaleTensor_, deQuantScaleTensor_, mnSize, needClamp_);

        uint32_t nScaleSize = RotateQuantCeilDiv(shape_.N, GROUP_SIZE);
        uint32_t isOdd = nScaleSize & 1;
        nScaleSize += isOdd;
        if (shape_.B > 1) {
            uint64_t mIdx = offset / shape_.B;
            uint64_t bIdx = offset % shape_.B;
            uint64_t scaleOffset = mIdx * nScaleSize + RotateQuantCeilDiv(bIdx * k, GROUP_SIZE);
            uint16_t scaleBlockN = RotateQuantCeilDiv(k, GROUP_SIZE);
            uint16_t dataSize = scaleBlockN + ((bIdx == shape_.B - 1) ? isOdd : 0);

            Duplicate(scaleBlockTensor_, (int8_t)0, blkM * dataSize);
            ComputeTransLayout(scaleTensor_, scaleBlockTensor_, blkM, scaleBlockN);
            AscendC::SetFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
            AscendC::WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
            CopyOutputFromUbToGm(yOffset, yTensor_, blkM, k, shape_.N);
            CopyScaleFromUbToGm(scaleOffset, scaleBlockTensor_, blkM, dataSize, nScaleSize);
        } else if (isOdd == 1) {
            uint32_t nKRatio = shape_.N / k;
            uint32_t mIdx = offset / nKRatio;
            uint32_t nkIdx = offset % nKRatio;
            uint64_t scaleOffset = mIdx * nScaleSize + nkIdx;
            Duplicate(scaleBlockTensor_, (int8_t)0, blkM * GROUP_SIZE);
            PadScale(scaleTensor_, scaleBlockTensor_, nKRatio, nkIdx, blkM);
            AscendC::SetFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
            AscendC::WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
            CopyOutputFromUbToGm(yOffset, yTensor_, 1, mnSize, 0);
            CopyPadScaleFromUbToGm(scaleOffset, scaleBlockTensor_, nKRatio, nkIdx, blkM);
        } else {
            uint64_t scaleOffset = offset * RotateQuantCeilDiv(k, GROUP_SIZE);
            AscendC::SetFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
            AscendC::WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
            CopyOutputFromUbToGm(yOffset, yTensor_, 1, mnSize, 0);
            uint32_t scaleSize = RotateQuantCeilDiv(mnSize, GROUP_SIZE);
            CopyScaleFromUbToGm(scaleOffset, scaleTensor_, 1, scaleSize, 0);
        }

        AscendC::SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV_);
        AscendC::WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV_);
    }

    __aicore__ inline auto GetTensor() { return ubLocal_; }

    __aicore__ inline void operator()(uint64_t offsetM, int64_t blkM, int64_t k) { Quant(offsetM, blkM, k); }

    __host_aicore__ static Status CanImplement(Arguments const& args) { return Status::success; }

private:
    static constexpr int64_t MODE_RINT = 4;
    static constexpr int64_t MODE_ROUND = 0;
    static constexpr int64_t MODE_FLOOR = 1;

    static constexpr int32_t CEIL_SIZE = 16;
    static constexpr int32_t GROUP_SIZE = 32;
    static constexpr int32_t VEC_N_LEN = 64;
    static constexpr int32_t MN_SIZE = 16 * 1024;
    static constexpr int32_t EMAX_SIZE = 512;
    static constexpr int32_t MXFP_DIVISOR_SIZE = 64;
    static constexpr uint16_t BLOCK_SCALE = 2;

    static constexpr uint16_t MAX_EXP_FOR_BF16 = 0x7f80;
    static constexpr uint16_t MAX_EXP_FOR_FP8 = 0x00ff;
    static constexpr uint16_t BF16_EXP_BIAS = 0x7f00;
    static constexpr int16_t SHR_NUM_FOR_BF16 = 7;
    static constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;
    static constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;
    static constexpr uint16_t FP4_E2M1_MAX_EXP = 0x0100;
    static constexpr uint16_t FP8_E4M3_MAX_EXP = 0x0400;
    static constexpr uint16_t FP8_E5M2_MAX_EXP = 0x0780;
    static constexpr uint16_t ABS_MASK_FOR_16BIT = 0x7fff;
    static constexpr uint16_t SIGN_MASK_FOR_BF16 = 0x8000;
    static constexpr uint16_t ADD_VALUE_FOR_BF16_MAN1 = 0x003f;
    static constexpr uint16_t ADD_VALUE_FOR_BF16_MAN2 = 0x001f;

    static constexpr float ZERO_FLOAT = 0.0f;
    static constexpr float SIX_FLOAT = 6.0f;
    static constexpr float SEVEN_FLOAT = 7.0f;
    static constexpr float TWELVE_FLOAT = 12.0f;
    static constexpr uint32_t STORE_UNALIGN_STRIDE_BYTES = 8;
    static constexpr uint32_t SCALE_STORE_STRIDE = 32;
    static constexpr int16_t SHR_NUM_FOR_FP32 = 23;
    static constexpr uint32_t NUMBER_ZERO = 0x00000000;
    static constexpr uint32_t NUMBER_TWO_FIVE_FOUR = 0x000000fe;
    static constexpr uint32_t NUMBER_HALF = 0x00400000;
    static constexpr uint32_t MAN_MASK_FLOAT = 0x007fffff;
    static constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
    static constexpr uint32_t FP32_EXP_BIAS_CUBLAS = 0x00007f00;
    static constexpr uint32_t NAN_CUSTOMIZATION_PACK = 0x00007f81;
    static constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;
    static constexpr uint32_t FP8_E5M2_MAX = 0x37924925; // 1/57344的float32表示 57334是E5M2所能表示的最大值
    static constexpr uint32_t FP8_E4M3_MAX = 0x3b124925; // 1/448的float32表示 448是E4M3所能表示的最大值

    static constexpr uint32_t vfLen16 = AscendC::GetVecLen() / sizeof(uint16_t);
    static constexpr uint32_t vfLen32 = AscendC::GetVecLen() / sizeof(uint32_t);

    RotateQuantShapeInfo shape_;
    ProblemShape problemShape_;
    TPipe pipe_;

    AscendC::LocalTensor<DataTypeIn> ubLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
    AscendC::GlobalTensor<int8_t> cGlobal_;
    AscendC::GlobalTensor<int8_t> scaleGlobal_;

    TBuf<QuePosition::VECCALC> bufQueue_;
    AscendC::LocalTensor<bfloat16_t> xTensor_;
    AscendC::LocalTensor<int8_t> yTensor_;
    AscendC::LocalTensor<bfloat16_t> maxTensor_;
    AscendC::LocalTensor<uint16_t> eMaxTensor_;
    AscendC::LocalTensor<int8_t> scaleTensor_;
    AscendC::LocalTensor<uint16_t> deQuantScaleTensor_;
    AscendC::LocalTensor<int8_t> scaleBlockTensor_;

    event_t eventIdVToMte3_;
    event_t eventIdMte3ToV_;

    int64_t alignM_ = 0;
    bfloat16_t alpha_ = 0.0f;
    bool needClamp_ = false;
    int64_t axis_ = 0;
    int64_t roundMode_ = 0;
    int64_t scaleAlg_ = 0;
    float dstTypeMax_ = 0.0f;
    float invDstTypeMax_ = 0.0f;
    uint16_t addValueBit_ = 0;
    uint16_t maxExpValue_ = 0;
    uint32_t dtypeMax_ = 0;

    template <typename T1, typename T2>
    __aicore__ inline auto RotateQuantCeilDiv(T1 a, T2 b) -> decltype(a + b)
    {
        return (b == 0) ? 0 : (a + b - 1) / b;
    }

    template <typename T1, typename T2>
    __aicore__ inline auto RotateQuantAlign(T1 a, T2 b) -> decltype(a + b)
    {
        return (b == 0) ? 0 : ((a + b - 1) / b) * b;
    }

    __aicore__ inline void InitGlobalBuffer(Params const& params)
    {
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.outGmAddr));
        scaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.scaleGmAddr));
    }

    __aicore__ inline void InitProblemShape(const ProblemShape& problemShape)
    {
        problemShape_ = problemShape;
        shape_.M = Get<MNK_M>(problemShape_);
        shape_.N = Get<MNK_N>(problemShape_);
        shape_.B = Get<MNK_B>(problemShape_);
        shape_.Mceil = RotateQuantAlign(shape_.M, CEIL_SIZE);
        shape_.Nceil = VEC_N_LEN;
        alignM_ = RotateQuantCeilDiv(shape_.M * shape_.N, VEC_N_LEN);
    }

    __aicore__ inline void InitQuantParams(
        bfloat16_t alpha, bool needClamp, int64_t axis, int64_t roundMode, int64_t scaleAlg, float dstTypeMax,
        float invDstTypeMax)
    {
        alpha_ = alpha;
        needClamp_ = needClamp;
        axis_ = axis;
        roundMode_ = roundMode;
        scaleAlg_ = scaleAlg;
        dstTypeMax_ = dstTypeMax;
        invDstTypeMax_ = invDstTypeMax;

        if (dstTypeMax_ == SIX_FLOAT) {
            addValueBit_ = ADD_VALUE_FOR_BF16_MAN1;
        } else if (dstTypeMax_ == SEVEN_FLOAT) {
            addValueBit_ = ADD_VALUE_FOR_BF16_MAN2;
        }

        if constexpr (IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
            maxExpValue_ = FP4_E2M1_MAX_EXP;
        } else if constexpr (IsSameType<DataTypeOut, fp8_e4m3fn_t>::value) {
            maxExpValue_ = FP8_E4M3_MAX_EXP;
            dtypeMax_ = FP8_E4M3_MAX;
        } else if constexpr (IsSameType<DataTypeOut, fp8_e5m2_t>::value) {
            maxExpValue_ = FP8_E5M2_MAX_EXP;
            dtypeMax_ = FP8_E5M2_MAX;
        }
    }

    __aicore__ inline void InitLocalBuffer()
    {
        pipe_.InitBuffer(bufQueue_, AscendC::TOTAL_UB_SIZE);
        xTensor_ = bufQueue_.Get<bfloat16_t>();
        yTensor_ = xTensor_[MN_SIZE].template ReinterpretCast<int8_t>();
        maxTensor_ = yTensor_[MN_SIZE].template ReinterpretCast<bfloat16_t>();
        eMaxTensor_ = maxTensor_[EMAX_SIZE].template ReinterpretCast<uint16_t>();
        deQuantScaleTensor_ = eMaxTensor_[EMAX_SIZE];
        scaleTensor_ = deQuantScaleTensor_[EMAX_SIZE].template ReinterpretCast<int8_t>();
        scaleBlockTensor_ = scaleTensor_[EMAX_SIZE];
    }

    __aicore__ inline void InitEventIds()
    {
        eventIdVToMte3_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
        eventIdMte3ToV_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_V));
    }

    __aicore__ inline void CopyOutputFromUbToGm(
        uint64_t offset, AscendC::LocalTensor<int8_t>& src, uint16_t blockCount, uint32_t dataSize, uint32_t dstStride)
    {
        if constexpr (IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
            offset = offset >> 1;
            dataSize = dataSize >> 1;
            dstStride = dstStride >> 1;
        }
        copy_ubuf_to_gm_align_v2(
            cGlobal_[offset].GetPhyAddr(), (__ubuf__ void*)src.GetPhyAddr(), 0, blockCount, dataSize, 0, dstStride,
            dataSize);
    }

    __aicore__ inline void CopyScaleFromUbToGm(
        uint64_t offset, AscendC::LocalTensor<int8_t>& src, uint16_t blockCount, uint32_t dataSize, uint32_t dstStride)
    {
        copy_ubuf_to_gm_align_v2(
            scaleGlobal_[offset].GetPhyAddr(), (__ubuf__ void*)src.GetPhyAddr(), 0, blockCount, dataSize, 0, dstStride,
            32);
    }

    __aicore__ inline void CopyPadScaleFromUbToGm(
        uint64_t offset, AscendC::LocalTensor<int8_t>& src, uint32_t nKRatio, uint32_t nkIdx, uint32_t blkM)
    {
        uint16_t firstNum = (nKRatio - nkIdx <= blkM) ? nKRatio - nkIdx : blkM;
        uint16_t rowLoopNum = 0;
        uint16_t lastNum = 0;
        if (firstNum < blkM) {
            rowLoopNum = (blkM - firstNum) / nKRatio;
            lastNum = (blkM - firstNum) % nKRatio;
        }

        uint32_t dataSize = firstNum + ((nkIdx + firstNum == nKRatio) ? 1 : 0);
        copy_ubuf_to_gm_align_v2(
            scaleGlobal_[offset].GetPhyAddr(), (__ubuf__ void*)src.GetPhyAddr(), 0, 1, dataSize, 0, 0, 0);
        offset += dataSize;
        uint32_t srcOffset = (firstNum + 1 + 31) / 32 * 32;

        if (rowLoopNum > 0) {
            dataSize = nKRatio + 1;
            uint32_t srcStride = (dataSize + 31) / 32 * 32;
            copy_ubuf_to_gm_align_v2(
                scaleGlobal_[offset].GetPhyAddr(), (__ubuf__ void*)src[srcOffset].GetPhyAddr(), 0, rowLoopNum, dataSize,
                0, dataSize, srcStride);
            offset += rowLoopNum * dataSize;
            srcOffset += rowLoopNum * srcStride;
        }

        if (lastNum > 0) {
            copy_ubuf_to_gm_align_v2(
                scaleGlobal_[offset].GetPhyAddr(), (__ubuf__ void*)src[srcOffset].GetPhyAddr(), 0, 1, lastNum, 0, 0, 0);
        }
    }

    __aicore__ inline void ComputeMxQuant(
        LocalTensor<bfloat16_t>& xTensor, LocalTensor<int8_t>& yTensor, LocalTensor<uint16_t>& eMaxTensor,
        LocalTensor<int8_t>& scaleTensor, LocalTensor<uint16_t>& deQuantScaleTensor, uint32_t totalDataInUB,
        bool needClamp)
    {
        uint32_t oneRepeatSize = AscendC::GetVecLen() / sizeof(DataTypeIn);
        uint16_t repeatCount = static_cast<uint16_t>(RotateQuantCeilDiv(totalDataInUB, oneRepeatSize * 2));
        uint16_t scaleNum = static_cast<uint16_t>(RotateQuantCeilDiv(totalDataInUB, GROUP_SIZE));
        uint16_t repeatScaleCount = static_cast<uint16_t>(RotateQuantCeilDiv(scaleNum, oneRepeatSize));
        uint16_t repeatScaleHalfCount = static_cast<uint16_t>(RotateQuantCeilDiv(scaleNum, oneRepeatSize / 2));

        __ubuf__ bfloat16_t* xAddr = (__ubuf__ bfloat16_t*)xTensor.GetPhyAddr();
        __ubuf__ bfloat16_t* maxAddr = (__ubuf__ bfloat16_t*)maxTensor_.GetPhyAddr();
        __ubuf__ uint16_t* maxExpAddr = (__ubuf__ uint16_t*)eMaxTensor.GetPhyAddr();
        ComputeExpMax(maxExpAddr, maxAddr, xAddr, totalDataInUB, repeatCount, oneRepeatSize, needClamp);

        __ubuf__ uint16_t* deScaleAddr = (__ubuf__ uint16_t*)deQuantScaleTensor.GetPhyAddr();
        __ubuf__ uint16_t* scaleAddr = (__ubuf__ uint16_t*)scaleTensor.GetPhyAddr();

        ComputeScale(scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleCount, repeatScaleHalfCount);

        __ubuf__ int8_t* yAddr = (__ubuf__ int8_t*)yTensor.GetPhyAddr();
        if (needClamp) {
            ComputeQuantData<true>(yAddr, maxAddr, xAddr, deScaleAddr, totalDataInUB, repeatCount);
        } else {
            ComputeQuantData<false>(yAddr, maxAddr, xAddr, deScaleAddr, totalDataInUB, repeatCount);
        }
    }

    __aicore__ inline void ComputeExpMax(
        __ubuf__ uint16_t* maxExpAddr, __ubuf__ bfloat16_t* maxAddr, __ubuf__ bfloat16_t* xAddr, uint32_t totalDataInUB,
        uint16_t repeatCount, uint32_t oneRepeatSize, bool needClamp)
    {
        if (needClamp) {
            if (IsCuBLASMode()) {
                AscendC::VF_CALL<ClampExpMaxVfcuBLAS>(
                    maxExpAddr, maxAddr, xAddr, totalDataInUB, alpha_, repeatCount, oneRepeatSize);
            } else {
                AscendC::VF_CALL<ClampExpMaxVf>(
                    maxExpAddr, maxAddr, xAddr, totalDataInUB, alpha_, repeatCount, oneRepeatSize);
            }
        } else {
            if (IsCuBLASMode()) {
                AscendC::VF_CALL<ExpMaxVfcuBLAS>(maxExpAddr, xAddr, totalDataInUB, repeatCount, oneRepeatSize);
            } else {
                AscendC::VF_CALL<ExpMaxVf>(maxExpAddr, xAddr, totalDataInUB, repeatCount, oneRepeatSize);
            }
        }
    }

    __aicore__ inline bool IsCuBLASMode() const
    {
        return (scaleAlg_ == 1) || (scaleAlg_ == 2 && dstTypeMax_ >= SIX_FLOAT && dstTypeMax_ <= TWELVE_FLOAT);
    }

    __aicore__ inline void ComputeScale(
        __ubuf__ uint16_t* scaleAddr, __ubuf__ uint16_t* deScaleAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t scaleNum,
        uint16_t repeatScaleCount, uint16_t repeatScaleHalfCount)
    {
        if (scaleAlg_ == 1) {
            AscendC::VF_CALL<ScaleVfcuBLASFP8>(
                scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleHalfCount, dtypeMax_);
        } else if (scaleAlg_ == 0 || dstTypeMax_ == ZERO_FLOAT) {
            AscendC::VF_CALL<ScaleVf>(scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleCount, maxExpValue_);
        } else if (dstTypeMax_ == SIX_FLOAT || dstTypeMax_ == SEVEN_FLOAT) {
            AscendC::VF_CALL<ScaleVfDynamic>(
                scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleCount, addValueBit_, maxExpValue_);
        } else {
            AscendC::VF_CALL<ScaleVfcuBLAS>(
                scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleHalfCount, invDstTypeMax_);
        }
    }

    template <bool needClamp>
    __aicore__ inline void ComputeQuantData(
        __ubuf__ int8_t* yAddr, __ubuf__ bfloat16_t* maxAddr, __ubuf__ bfloat16_t* xAddr,
        __ubuf__ uint16_t* deScaleAddr, uint32_t totalDataInUB, uint16_t repeatCount)
    {
        __ubuf__ bfloat16_t* srcAddr = xAddr;

        if constexpr (IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
            if (roundMode_ == MODE_RINT) {
                AscendC::VF_CALL<QuantVfFP4<AscendC::RoundMode::CAST_RINT, needClamp>>(
                    yAddr, srcAddr, deScaleAddr, maxAddr, totalDataInUB, repeatCount);
            } else if (roundMode_ == MODE_ROUND) {
                AscendC::VF_CALL<QuantVfFP4<AscendC::RoundMode::CAST_ROUND, needClamp>>(
                    yAddr, srcAddr, deScaleAddr, maxAddr, totalDataInUB, repeatCount);
            } else if (roundMode_ == MODE_FLOOR) {
                AscendC::VF_CALL<QuantVfFP4<AscendC::RoundMode::CAST_FLOOR, needClamp>>(
                    yAddr, srcAddr, deScaleAddr, maxAddr, totalDataInUB, repeatCount);
            }
        } else if constexpr (IsSameType<DataTypeOut, fp8_e4m3fn_t>::value) {
            AscendC::VF_CALL<QuantVfFP8<fp8_e4m3fn_t, needClamp>>(
                yAddr, srcAddr, deScaleAddr, maxAddr, totalDataInUB, repeatCount);
        } else if constexpr (IsSameType<DataTypeOut, fp8_e5m2_t>::value) {
            AscendC::VF_CALL<QuantVfFP8<fp8_e5m2_t, needClamp>>(
                yAddr, srcAddr, deScaleAddr, maxAddr, totalDataInUB, repeatCount);
        }
    }

    __aicore__ inline void ComputeTransLayout(
        LocalTensor<int8_t>& scaleTensor, LocalTensor<int8_t>& scaleBlockTensor, uint16_t M, uint16_t scaleBlockN)
    {
        __ubuf__ int8_t* qscaleAddr = (__ubuf__ int8_t*)scaleTensor.GetPhyAddr();
        __ubuf__ int8_t* qscaleBlkAddr = (__ubuf__ int8_t*)scaleBlockTensor.GetPhyAddr();
        AscendC::VF_CALL<TransLayoutVf>(qscaleAddr, qscaleBlkAddr, M, scaleBlockN);
    }

    __aicore__ inline void PadScale(
        LocalTensor<int8_t>& scaleTensor, LocalTensor<int8_t>& scaleBlockTensor, uint32_t nKRatio, uint32_t nkIdx,
        uint32_t blkM)
    {
        uint16_t firstNum = (nKRatio - nkIdx <= blkM) ? nKRatio - nkIdx : blkM;
        uint16_t rowLoopNum = 0;
        uint16_t lastNum = 0;
        if (firstNum < blkM) {
            rowLoopNum = (blkM - firstNum) / nKRatio;
            lastNum = (blkM - firstNum) % nKRatio;
        }
        __ubuf__ int8_t* qscaleAddr = (__ubuf__ int8_t*)scaleTensor.GetPhyAddr();
        __ubuf__ int8_t* qscaleBlkAddr = (__ubuf__ int8_t*)scaleBlockTensor.GetPhyAddr();
        AscendC::VF_CALL<PadScaleVf>(qscaleAddr, qscaleBlkAddr, nkIdx, nKRatio, firstNum, lastNum, rowLoopNum);
    }

    static __simd_vf__ inline void ClampExpMaxVf(
        __ubuf__ uint16_t* dstPtr, __ubuf__ bfloat16_t* dst2Ptr, __ubuf__ bfloat16_t* srcPtr, uint32_t count,
        bfloat16_t alpha, uint16_t repeatTimes, uint32_t oneRepeatSize)
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> vSrcReg0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vSrcReg1;
        AscendC::MicroAPI::RegTensor<uint16_t> vAbsReg0;
        AscendC::MicroAPI::RegTensor<uint16_t> vAbsReg1;
        AscendC::MicroAPI::RegTensor<uint16_t> vmaxValueReg;
        AscendC::MicroAPI::RegTensor<uint16_t> vcgMaxReg;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vLimitReg;
        AscendC::MicroAPI::RegTensor<uint16_t> vExpExtract;
        AscendC::MicroAPI::RegTensor<uint16_t> expMaskBF16;
        AscendC::MicroAPI::RegTensor<uint16_t> absMask16Bit;
        AscendC::MicroAPI::RegTensor<bfloat16_t> alphaReg;

        AscendC::MicroAPI::Duplicate(alphaReg, alpha);
        AscendC::MicroAPI::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
        AscendC::MicroAPI::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
        AscendC::MicroAPI::MaskReg maskReg;
        AscendC::MicroAPI::UnalignReg u1;
        AscendC::MicroAPI::UnalignReg u2;
        AscendC::MicroAPI::AddrReg aReg;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = AscendC::MicroAPI::CreateAddrReg<uint32_t>(i, oneRepeatSize);
            maskReg = AscendC::MicroAPI::UpdateMask<bfloat16_t>(count);

            AscendC::MicroAPI::LoadAlign<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vSrcReg0, vSrcReg1, srcPtr, aReg);
            AscendC::MicroAPI::And(vAbsReg0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg0, absMask16Bit, maskReg);
            AscendC::MicroAPI::And(vAbsReg1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg1, absMask16Bit, maskReg);
            AscendC::MicroAPI::Max(vmaxValueReg, vAbsReg0, vAbsReg1, maskReg);
            AscendC::MicroAPI::ReduceDataBlock<AscendC::MicroAPI::ReduceType::MAX>(vcgMaxReg, vmaxValueReg, maskReg);
            AscendC::MicroAPI::Mul(vLimitReg, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)vcgMaxReg, alphaReg, maskReg);
            AscendC::MicroAPI::And(
                vExpExtract, (AscendC::MicroAPI::RegTensor<uint16_t>&)vLimitReg, expMaskBF16, maskReg);
            AscendC::MicroAPI::StoreUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dstPtr, vExpExtract, u1, STORE_UNALIGN_STRIDE_BYTES);
            AscendC::MicroAPI::StoreUnAlign<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dst2Ptr, vLimitReg, u2, STORE_UNALIGN_STRIDE_BYTES);
        }
        AscendC::MicroAPI::StoreUnAlignPost(dstPtr, u1, 0);
        AscendC::MicroAPI::StoreUnAlignPost(dst2Ptr, u2, 0);
    }

    static __simd_vf__ inline void ExpMaxVf(
        __ubuf__ uint16_t* dstPtr, __ubuf__ bfloat16_t* srcPtr, uint32_t count, uint16_t repeatTimes,
        uint32_t oneRepeatSize)
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> vSrcReg0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vSrcReg1;
        AscendC::MicroAPI::RegTensor<uint16_t> vExpExtract0;
        AscendC::MicroAPI::RegTensor<uint16_t> vExpExtract1;
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
        AscendC::MicroAPI::RegTensor<uint16_t> expMaskBF16;

        AscendC::MicroAPI::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
        AscendC::MicroAPI::MaskReg maskReg;
        AscendC::MicroAPI::UnalignReg u1;
        AscendC::MicroAPI::AddrReg aReg;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = AscendC::MicroAPI::CreateAddrReg<uint32_t>(i, oneRepeatSize);
            maskReg = AscendC::MicroAPI::UpdateMask<bfloat16_t>(count);

            AscendC::MicroAPI::LoadAlign<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vSrcReg0, vSrcReg1, srcPtr, aReg);
            AscendC::MicroAPI::And(
                vExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg0, expMaskBF16, maskReg);
            AscendC::MicroAPI::And(
                vExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg1, expMaskBF16, maskReg);
            AscendC::MicroAPI::Max(vdMaxExp, vExpExtract0, vExpExtract1, maskReg);
            AscendC::MicroAPI::ReduceDataBlock<AscendC::MicroAPI::ReduceType::MAX>(vdMaxExp, vdMaxExp, maskReg);
            AscendC::MicroAPI::StoreUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dstPtr, vdMaxExp, u1, STORE_UNALIGN_STRIDE_BYTES);
        }
        AscendC::MicroAPI::StoreUnAlignPost(dstPtr, u1, 0);
    }

    static __simd_vf__ inline void ClampExpMaxVfcuBLAS(
        __ubuf__ uint16_t* dstPtr, __ubuf__ bfloat16_t* dst2Ptr, __ubuf__ bfloat16_t* srcPtr, uint32_t count,
        bfloat16_t alpha, uint16_t repeatTimes, uint32_t oneRepeatSize)
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> vSrcReg0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vSrcReg1;
        AscendC::MicroAPI::RegTensor<uint16_t> vAbsReg0;
        AscendC::MicroAPI::RegTensor<uint16_t> vAbsReg1;
        AscendC::MicroAPI::RegTensor<uint16_t> vmaxValueReg;
        AscendC::MicroAPI::RegTensor<uint16_t> vcgMaxReg;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vLimitReg;
        AscendC::MicroAPI::RegTensor<uint16_t> vExpExtract;
        AscendC::MicroAPI::RegTensor<uint16_t> absMask16Bit;
        AscendC::MicroAPI::RegTensor<bfloat16_t> alphaReg;

        AscendC::MicroAPI::Duplicate(alphaReg, alpha);
        AscendC::MicroAPI::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
        AscendC::MicroAPI::MaskReg maskReg;
        AscendC::MicroAPI::UnalignReg u1;
        AscendC::MicroAPI::UnalignReg u2;
        AscendC::MicroAPI::AddrReg aReg;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = AscendC::MicroAPI::CreateAddrReg<uint32_t>(i, oneRepeatSize);
            maskReg = AscendC::MicroAPI::UpdateMask<bfloat16_t>(count);

            AscendC::MicroAPI::LoadAlign<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vSrcReg0, vSrcReg1, srcPtr, aReg);
            AscendC::MicroAPI::And(vAbsReg0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg0, absMask16Bit, maskReg);
            AscendC::MicroAPI::And(vAbsReg1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg1, absMask16Bit, maskReg);
            AscendC::MicroAPI::Max(vmaxValueReg, vAbsReg0, vAbsReg1, maskReg);
            AscendC::MicroAPI::ReduceDataBlock<AscendC::MicroAPI::ReduceType::MAX>(vcgMaxReg, vmaxValueReg, maskReg);
            AscendC::MicroAPI::Mul(vLimitReg, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)vcgMaxReg, alphaReg, maskReg);
            AscendC::MicroAPI::StoreUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dstPtr, (AscendC::MicroAPI::RegTensor<uint16_t>&)vLimitReg, u1, STORE_UNALIGN_STRIDE_BYTES);
            AscendC::MicroAPI::StoreUnAlign<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dst2Ptr, vLimitReg, u2, STORE_UNALIGN_STRIDE_BYTES);
        }
        AscendC::MicroAPI::StoreUnAlignPost(dstPtr, u1, 0);
        AscendC::MicroAPI::StoreUnAlignPost(dst2Ptr, u2, 0);
    }

    static __simd_vf__ inline void ExpMaxVfcuBLAS(
        __ubuf__ uint16_t* dstPtr, __ubuf__ bfloat16_t* srcPtr, uint32_t count, uint16_t repeatTimes,
        uint32_t oneRepeatSize)
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> vSrcReg0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vSrcReg1;
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
        AscendC::MicroAPI::RegTensor<uint16_t> absMask16Bit;

        AscendC::MicroAPI::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
        AscendC::MicroAPI::MaskReg maskReg;
        AscendC::MicroAPI::UnalignReg u1;
        AscendC::MicroAPI::AddrReg aReg;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = AscendC::MicroAPI::CreateAddrReg<uint32_t>(i, oneRepeatSize);
            maskReg = AscendC::MicroAPI::UpdateMask<bfloat16_t>(count);

            AscendC::MicroAPI::LoadAlign<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vSrcReg0, vSrcReg1, srcPtr, aReg);
            AscendC::MicroAPI::And(
                (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg0,
                absMask16Bit, maskReg);
            AscendC::MicroAPI::And(
                (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg1,
                absMask16Bit, maskReg);
            AscendC::MicroAPI::Max(
                vdMaxExp, (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg0,
                (AscendC::MicroAPI::RegTensor<uint16_t>&)vSrcReg1, maskReg);
            AscendC::MicroAPI::ReduceDataBlock<AscendC::MicroAPI::ReduceType::MAX>(vdMaxExp, vdMaxExp, maskReg);
            AscendC::MicroAPI::StoreUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dstPtr, vdMaxExp, u1, STORE_UNALIGN_STRIDE_BYTES);
        }
        AscendC::MicroAPI::StoreUnAlignPost(dstPtr, u1, 0);
    }

    static __simd_vf__ inline void ScaleVf(
        __ubuf__ uint16_t* dstPtr, __ubuf__ uint16_t* dst2Ptr, __ubuf__ uint16_t* srcPtr, uint32_t scaleNum,
        uint16_t repeatTimes, uint16_t maxExpValue_)
    {
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
        AscendC::MicroAPI::RegTensor<uint16_t> expMask;
        AscendC::MicroAPI::RegTensor<uint16_t> sharedExp;
        AscendC::MicroAPI::RegTensor<uint16_t> scaleValue;
        AscendC::MicroAPI::RegTensor<uint16_t> halfScale;
        AscendC::MicroAPI::RegTensor<uint16_t> maxExpValue;
        AscendC::MicroAPI::RegTensor<uint16_t> scaleBias;
        AscendC::MicroAPI::RegTensor<uint16_t> zeroRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> nanRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> specialExpRegTensor;

        AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_BF16);
        AscendC::MicroAPI::Duplicate(maxExpValue, maxExpValue_);
        AscendC::MicroAPI::Duplicate(scaleBias, BF16_EXP_BIAS);
        AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        AscendC::MicroAPI::Duplicate(zeroRegTensor, 0);
        AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        AscendC::MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        AscendC::MicroAPI::MaskReg cmpResult;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg invalidDataMask;
        AscendC::MicroAPI::MaskReg specialDataMask;
        AscendC::MicroAPI::MaskReg preMaskScale;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(scaleNum);
            AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, srcPtr, vfLen16);

            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);
            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::LE>(
                invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

            AscendC::MicroAPI::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);
            AscendC::MicroAPI::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
            AscendC::MicroAPI::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);
            AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            AscendC::MicroAPI::StoreAlign<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(dstPtr, scaleValue, vfLen32, preMaskScale);

            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::EQ>(
                specialDataMask, sharedExp, scaleBias, preMaskScale);
            AscendC::MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            AscendC::MicroAPI::StoreAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dst2Ptr, halfScale, vfLen16, preMaskScale);
        }
    }

    static __simd_vf__ inline void ScaleVfDynamic(
        __ubuf__ uint16_t* dstPtr, __ubuf__ uint16_t* dst2Ptr, __ubuf__ uint16_t* srcPtr, uint32_t scaleNum,
        uint16_t repeatTimes, uint16_t addValueBit, uint16_t maxExpValue_)
    {
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExpAdd;
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExpOnly;
        AscendC::MicroAPI::RegTensor<uint16_t> sharedExp;
        AscendC::MicroAPI::RegTensor<uint16_t> scaleValue;
        AscendC::MicroAPI::RegTensor<uint16_t> halfScale;
        AscendC::MicroAPI::RegTensor<uint16_t> expMask;
        AscendC::MicroAPI::RegTensor<uint16_t> addValue;
        AscendC::MicroAPI::RegTensor<uint16_t> maxExpValue;
        AscendC::MicroAPI::RegTensor<uint16_t> scaleBias;
        AscendC::MicroAPI::RegTensor<uint16_t> zeroRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> nanRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> specialExpRegTensor;

        AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_BF16);
        AscendC::MicroAPI::Duplicate(addValue, addValueBit);
        AscendC::MicroAPI::Duplicate(maxExpValue, maxExpValue_);
        AscendC::MicroAPI::Duplicate(scaleBias, BF16_EXP_BIAS);
        AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        AscendC::MicroAPI::Duplicate(zeroRegTensor, 0);
        AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        AscendC::MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        AscendC::MicroAPI::MaskReg cmpResult;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg invalidDataMask;
        AscendC::MicroAPI::MaskReg specialDataMask;
        AscendC::MicroAPI::MaskReg preMaskScale;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(scaleNum);
            AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, srcPtr, vfLen16);

            AscendC::MicroAPI::And(vdMaxExpOnly, vdMaxExp, expMask, preMaskScale);
            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::NE>(cmpResult, vdMaxExpOnly, expMask, preMaskScale);
            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::NE>(
                zeroMask, vdMaxExpOnly, zeroRegTensor, preMaskScale);
            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::LT>(
                invalidDataMask, vdMaxExpOnly, maxExpValue, preMaskScale);

            AscendC::MicroAPI::Add(vdMaxExpAdd, vdMaxExp, addValue, preMaskScale);
            AscendC::MicroAPI::And(vdMaxExpAdd, vdMaxExpAdd, expMask, preMaskScale);
            AscendC::MicroAPI::Select<uint16_t>(vdMaxExpAdd, maxExpValue, vdMaxExpAdd, invalidDataMask);
            AscendC::MicroAPI::Sub(sharedExp, vdMaxExpAdd, maxExpValue, preMaskScale);

            AscendC::MicroAPI::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);
            AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            AscendC::MicroAPI::StoreAlign<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(dstPtr, scaleValue, vfLen32, preMaskScale);

            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::EQ>(
                specialDataMask, sharedExp, scaleBias, preMaskScale);
            AscendC::MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            AscendC::MicroAPI::StoreAlign<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                dst2Ptr, halfScale, vfLen16, preMaskScale);
        }
    }

    static __simd_vf__ inline void ScaleVfcuBLAS(
        __ubuf__ uint16_t* dstPtr, __ubuf__ uint16_t* dst2Ptr, __ubuf__ uint16_t* srcPtr, uint32_t scaleNum,
        uint16_t repeatTimes, float invDstTypeMax)
    {
        AscendC::MicroAPI::RegTensor<uint16_t> max16;
        AscendC::MicroAPI::RegTensor<uint32_t> max32;
        AscendC::MicroAPI::RegTensor<uint32_t> exp32;
        AscendC::MicroAPI::RegTensor<uint32_t> man32;
        AscendC::MicroAPI::RegTensor<uint32_t> expAddOne32;
        AscendC::MicroAPI::RegTensor<uint32_t> extractExp;
        AscendC::MicroAPI::RegTensor<uint16_t> expOut;
        AscendC::MicroAPI::RegTensor<uint32_t> halfScale;
        AscendC::MicroAPI::RegTensor<uint16_t> recExpOut;
        AscendC::MicroAPI::RegTensor<uint32_t> manMaskFP32;
        AscendC::MicroAPI::RegTensor<uint32_t> expMask;
        AscendC::MicroAPI::RegTensor<uint32_t> zeroRegTensor32;
        AscendC::MicroAPI::RegTensor<uint32_t> scaleBias;
        AscendC::MicroAPI::RegTensor<uint32_t> nanRegTensor;
        AscendC::MicroAPI::RegTensor<uint32_t> fp4NanRegTensor;
        AscendC::MicroAPI::RegTensor<float> invMax;

        AscendC::MicroAPI::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
        AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_FP32);
        AscendC::MicroAPI::Duplicate(zeroRegTensor32, 0);
        AscendC::MicroAPI::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
        AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
        AscendC::MicroAPI::Duplicate(fp4NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);
        AscendC::MicroAPI::Duplicate(invMax, invDstTypeMax);

        AscendC::MicroAPI::MaskReg cmpResult;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg p0;
        AscendC::MicroAPI::MaskReg p1;
        AscendC::MicroAPI::MaskReg p2;
        AscendC::MicroAPI::MaskReg preMaskScale;
        uint32_t SixtyFour = 64;
        AscendC::MicroAPI::MaskReg dataMaskB16Half = AscendC::MicroAPI::UpdateMask<uint16_t>(SixtyFour);

        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Float = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

        for (uint16_t i = 0; i < repeatTimes; i++) {
            preMaskScale = AscendC::MicroAPI::UpdateMask<uint32_t>(scaleNum);
            AscendC::MicroAPI::LoadAlign<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(max16, srcPtr, vfLen32);

            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitHalf2Float>(
                (AscendC::MicroAPI::RegTensor<float>&)max32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)max16,
                preMaskScale);
            AscendC::MicroAPI::Compare<uint32_t, AscendC::CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
            AscendC::MicroAPI::Compare<uint32_t, AscendC::CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);

            AscendC::MicroAPI::Mul(
                (AscendC::MicroAPI::RegTensor<float>&)max32, (AscendC::MicroAPI::RegTensor<float>&)max32, invMax,
                preMaskScale);
            AscendC::MicroAPI::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
            AscendC::MicroAPI::And(man32, max32, manMaskFP32, preMaskScale);

            AscendC::MicroAPI::CompareScalar<uint32_t, AscendC::CMPMODE::GT>(p0, exp32, NUMBER_ZERO, preMaskScale);
            AscendC::MicroAPI::CompareScalar<uint32_t, AscendC::CMPMODE::LT>(
                p1, exp32, NUMBER_TWO_FIVE_FOUR, preMaskScale);
            AscendC::MicroAPI::CompareScalar<uint32_t, AscendC::CMPMODE::GT>(p2, man32, NUMBER_ZERO, preMaskScale);
            AscendC::MicroAPI::MaskAnd(p0, p0, p1, preMaskScale);
            AscendC::MicroAPI::MaskAnd(p0, p0, p2, preMaskScale);

            AscendC::MicroAPI::Adds(expAddOne32, exp32, 1, preMaskScale);
            AscendC::MicroAPI::Select(extractExp, expAddOne32, exp32, p0);
            AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, fp4NanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
            AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(expOut, extractExp);

            AscendC::MicroAPI::StoreAlign<uint16_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                dstPtr + i * SCALE_STORE_STRIDE, expOut, dataMaskB16Half);

            AscendC::MicroAPI::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
            AscendC::MicroAPI::Sub(halfScale, scaleBias, extractExp, preMaskScale);
            AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
            AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(recExpOut, halfScale);

            AscendC::MicroAPI::StoreAlign<uint16_t>(dst2Ptr + i * vfLen32, recExpOut, dataMaskB16Half);
        }
    }

    static __simd_vf__ inline void ScaleVfcuBLASFP8(
        __ubuf__ uint16_t* dstPtr, __ubuf__ uint16_t* dst2Ptr, __ubuf__ uint16_t* srcPtr, uint32_t scaleNum,
        uint16_t repeatTimes, uint32_t dtypeMax)
    {
        AscendC::MicroAPI::RegTensor<uint16_t> max16;
        AscendC::MicroAPI::RegTensor<uint32_t> max32;
        AscendC::MicroAPI::RegTensor<uint32_t> exp32;
        AscendC::MicroAPI::RegTensor<uint32_t> man32;
        AscendC::MicroAPI::RegTensor<uint32_t> expAddOne32;
        AscendC::MicroAPI::RegTensor<uint32_t> extractExp;
        AscendC::MicroAPI::RegTensor<uint16_t> expOut;
        AscendC::MicroAPI::RegTensor<uint32_t> halfScale;
        AscendC::MicroAPI::RegTensor<uint16_t> recExpOut;
        AscendC::MicroAPI::RegTensor<uint32_t> manMaskFP32;
        AscendC::MicroAPI::RegTensor<uint32_t> expMask;
        AscendC::MicroAPI::RegTensor<uint32_t> zeroRegTensor32;
        AscendC::MicroAPI::RegTensor<uint32_t> scaleBias;
        AscendC::MicroAPI::RegTensor<uint32_t> nanRegTensor;
        AscendC::MicroAPI::RegTensor<uint32_t> fp4NanRegTensor;
        AscendC::MicroAPI::RegTensor<uint32_t> invMax;

        AscendC::MicroAPI::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
        AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_FP32);
        AscendC::MicroAPI::Duplicate(zeroRegTensor32, 0);
        AscendC::MicroAPI::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
        AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
        AscendC::MicroAPI::Duplicate(fp4NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);
        AscendC::MicroAPI::Duplicate(invMax, dtypeMax);

        AscendC::MicroAPI::MaskReg cmpResult;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg p0;
        AscendC::MicroAPI::MaskReg p1;
        AscendC::MicroAPI::MaskReg p2;
        AscendC::MicroAPI::MaskReg preMaskScale;
        uint32_t SixtyFour = 64;
        AscendC::MicroAPI::MaskReg dataMaskB16Half = AscendC::MicroAPI::UpdateMask<uint16_t>(SixtyFour);

        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Float = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

        for (uint16_t i = 0; i < repeatTimes; i++) {
            preMaskScale = AscendC::MicroAPI::UpdateMask<uint32_t>(scaleNum);
            AscendC::MicroAPI::LoadAlign<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(max16, srcPtr, vfLen32);

            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitHalf2Float>(
                (AscendC::MicroAPI::RegTensor<float>&)max32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)max16,
                preMaskScale);
            AscendC::MicroAPI::Compare<uint32_t, AscendC::CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
            AscendC::MicroAPI::Compare<uint32_t, AscendC::CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);

            AscendC::MicroAPI::Mul(
                (AscendC::MicroAPI::RegTensor<float>&)max32, (AscendC::MicroAPI::RegTensor<float>&)max32,
                (AscendC::MicroAPI::RegTensor<float>&)invMax, preMaskScale);
            AscendC::MicroAPI::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
            AscendC::MicroAPI::And(man32, max32, manMaskFP32, preMaskScale);

            AscendC::MicroAPI::CompareScalar<uint32_t, AscendC::CMPMODE::GT>(p0, exp32, NUMBER_ZERO, preMaskScale);
            AscendC::MicroAPI::CompareScalar<uint32_t, AscendC::CMPMODE::LT>(
                p1, exp32, NUMBER_TWO_FIVE_FOUR, preMaskScale);
            AscendC::MicroAPI::CompareScalar<uint32_t, AscendC::CMPMODE::GT>(p2, man32, NUMBER_ZERO, preMaskScale);
            AscendC::MicroAPI::MaskAnd(p0, p0, p1, preMaskScale);
            AscendC::MicroAPI::MaskAnd(p0, p0, p2, preMaskScale);

            Reg::CompareScalar<uint32_t, CMPMODE::EQ>(p1, exp32, NUMBER_ZERO, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, NUMBER_HALF, preMaskScale);
            Reg::MaskAnd(p1, p1, p2, preMaskScale);
            Reg::MaskOr(p0, p0, p1, preMaskScale);

            AscendC::MicroAPI::Adds(expAddOne32, exp32, 1, preMaskScale);
            AscendC::MicroAPI::Select(extractExp, expAddOne32, exp32, p0);
            AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, fp4NanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
            AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(expOut, extractExp);

            AscendC::MicroAPI::StoreAlign<uint16_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                dstPtr + i * SCALE_STORE_STRIDE, expOut, dataMaskB16Half);

            AscendC::MicroAPI::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
            AscendC::MicroAPI::Sub(halfScale, scaleBias, extractExp, preMaskScale);
            AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
            AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(recExpOut, halfScale);

            AscendC::MicroAPI::StoreAlign<uint16_t>(dst2Ptr + i * vfLen32, recExpOut, dataMaskB16Half);
        }
    }

    template <AscendC::RoundMode roundMode, bool needClamp>
    static __simd_vf__ inline void QuantVfFP4(
        __ubuf__ int8_t* dstPtr, __ubuf__ bfloat16_t* srcPtr, __ubuf__ uint16_t* src2Ptr, __ubuf__ bfloat16_t* src3Ptr,
        uint32_t oneRepeatSize, uint16_t repeatTimes)
    {
        AscendC::MicroAPI::MaskReg dataMask1;
        AscendC::MicroAPI::MaskReg dataMask2;
        AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;
        AscendC::MicroAPI::RegTensor<fp4x2_e2m1_t> vdExp0FP4;
        AscendC::MicroAPI::RegTensor<fp4x2_e2m1_t> vdExp1FP4;
        AscendC::MicroAPI::RegTensor<uint16_t> signMaskBF16;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vLimitReg;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vnegLimitReg;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vclampReg0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vclampReg1;
        AscendC::MicroAPI::AddrReg aReg;

        static constexpr AscendC::MicroAPI::CastTrait castTrait = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};

        AscendC::MicroAPI::Duplicate(signMaskBF16, SIGN_MASK_FOR_BF16);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = AscendC::MicroAPI::CreateAddrReg<uint16_t>(i, oneRepeatSize);
            dataMask1 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(oneRepeatSize);
            dataMask2 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(oneRepeatSize);

            AscendC::MicroAPI::DataCopy<
                bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcPtr, 128 * 2);
            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, src2Ptr, 8);

            if constexpr (needClamp) {
                AscendC::MicroAPI::DataCopy<
                    bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(vLimitReg, src3Ptr, 8);
                AscendC::MicroAPI::Xor(
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)vnegLimitReg,
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)vLimitReg, signMaskBF16, dataMask1);
                AscendC::MicroAPI::Max(vclampReg0, vdExp0, vnegLimitReg, dataMask1);
                AscendC::MicroAPI::Min(vdExp0, vclampReg0, vLimitReg, dataMask1);
                AscendC::MicroAPI::Max(vclampReg1, vdExp1, vnegLimitReg, dataMask1);
                AscendC::MicroAPI::Min(vdExp1, vclampReg1, vLimitReg, dataMask1);
            }

            AscendC::MicroAPI::Mul(
                vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            AscendC::MicroAPI::Mul(
                vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
            AscendC::MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTrait>(vdExp0FP4, vdExp0, dataMask1);
            AscendC::MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTrait>(vdExp1FP4, vdExp1, dataMask2);

            AscendC::MicroAPI::DataCopy<
                int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                dstPtr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP4, 64, dataMask1);
            AscendC::MicroAPI::DataCopy<
                int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                dstPtr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP4, 64, dataMask2);
        }
    }

    template <typename FP8Type, bool needClamp>
    static __simd_vf__ inline void QuantVfFP8(
        __ubuf__ int8_t* dstPtr, __ubuf__ bfloat16_t* srcPtr, __ubuf__ uint16_t* src2Ptr, __ubuf__ bfloat16_t* src3Ptr,
        uint32_t oneRepeatSize, uint16_t repeatTimes)
    {
        AscendC::MicroAPI::MaskReg dataMaskB16;
        AscendC::MicroAPI::MaskReg dataMaskB8;
        AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;
        AscendC::MicroAPI::RegTensor<float> vdExp0FP32Zero;
        AscendC::MicroAPI::RegTensor<float> vdExp0FP32One;
        AscendC::MicroAPI::RegTensor<float> vdExp1FP32Zero;
        AscendC::MicroAPI::RegTensor<float> vdExp1FP32One;
        AscendC::MicroAPI::RegTensor<FP8Type> vdExp0FP8Zero;
        AscendC::MicroAPI::RegTensor<FP8Type> vdExp0FP8One;
        AscendC::MicroAPI::RegTensor<FP8Type> vdExp1FP8Zero;
        AscendC::MicroAPI::RegTensor<FP8Type> vdExp1FP8One;
        AscendC::MicroAPI::RegTensor<uint16_t> signMaskBF16;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vLimitReg;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vnegLimitReg;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vclampReg0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vclampReg1;
        AscendC::MicroAPI::AddrReg aReg;

        static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to80 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to81 = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to82 = {
            AscendC::MicroAPI::RegLayout::TWO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to83 = {
            AscendC::MicroAPI::RegLayout::THREE, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

        dataMaskB8 = AscendC::MicroAPI::CreateMask<FP8Type>();
        dataMaskB16 = AscendC::MicroAPI::CreateMask<bfloat16_t>();
        AscendC::MicroAPI::Duplicate(signMaskBF16, SIGN_MASK_FOR_BF16);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = AscendC::MicroAPI::CreateAddrReg<uint16_t>(i, oneRepeatSize);

            AscendC::MicroAPI::DataCopy<
                bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcPtr, 128 * 2);
            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, src2Ptr, 8);

            if constexpr (needClamp) {
                AscendC::MicroAPI::DataCopy<
                    bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(vLimitReg, src3Ptr, 8);
                AscendC::MicroAPI::Xor(
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)vnegLimitReg,
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)vLimitReg, signMaskBF16, dataMaskB16);
                AscendC::MicroAPI::Max(vclampReg0, vdExp0, vnegLimitReg, dataMaskB16);
                AscendC::MicroAPI::Min(vdExp0, vclampReg0, vLimitReg, dataMaskB16);
                AscendC::MicroAPI::Max(vclampReg1, vdExp1, vnegLimitReg, dataMaskB16);
                AscendC::MicroAPI::Min(vdExp1, vclampReg1, vLimitReg, dataMaskB16);
            }

            AscendC::MicroAPI::Mul(
                vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMaskB16);
            AscendC::MicroAPI::Mul(
                vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMaskB16);

            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMaskB16);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(vdExp0FP32One, vdExp0, dataMaskB16);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMaskB16);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(vdExp1FP32One, vdExp1, dataMaskB16);

            Reg::Cast<FP8Type, float, castTrait32to80>(vdExp0FP8Zero, vdExp0FP32Zero, dataMaskB16);
            Reg::Cast<FP8Type, float, castTrait32to82>(vdExp0FP8One, vdExp0FP32One, dataMaskB16);
            Reg::Cast<FP8Type, float, castTrait32to81>(vdExp1FP8Zero, vdExp1FP32Zero, dataMaskB16);
            Reg::Cast<FP8Type, float, castTrait32to83>(vdExp1FP8One, vdExp1FP32One, dataMaskB16);

            Reg::Add(
                (Reg::RegTensor<uint8_t>&)vdExp0FP8Zero, (Reg::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (Reg::RegTensor<uint8_t>&)vdExp0FP8One, dataMaskB8);
            Reg::Add(
                (Reg::RegTensor<uint8_t>&)vdExp1FP8Zero, (Reg::RegTensor<uint8_t>&)vdExp1FP8Zero,
                (Reg::RegTensor<uint8_t>&)vdExp1FP8One, dataMaskB8);
            Reg::Add(
                (Reg::RegTensor<uint8_t>&)vdExp0FP8Zero, (Reg::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (Reg::RegTensor<uint8_t>&)vdExp1FP8Zero, dataMaskB8);

            AscendC::MicroAPI::DataCopy<
                int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                dstPtr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP8Zero, 128 * 2, dataMaskB8);
        }
    }

    static __simd_vf__ inline void TransLayoutVf(
        __ubuf__ int8_t* scaleAddr, __ubuf__ int8_t* scaleBlkAddr, uint16_t mSize, uint16_t scaleBlockN)
    {
        for (uint16_t mIdx = 0; mIdx < mSize; ++mIdx) {
            uint32_t eleNum = scaleBlockN;
            AscendC::MicroAPI::MaskReg maskScaleN = AscendC::MicroAPI::UpdateMask<int8_t>(eleNum);
            AscendC::MicroAPI::RegTensor<int8_t> vReg0;
            AscendC::MicroAPI::UnalignReg u0;
            auto srcUb = scaleAddr + mIdx * scaleBlockN;
            auto dstUb = scaleBlkAddr + mIdx * 32;

            AscendC::MicroAPI::DataCopyUnAlignPre(u0, srcUb);
            AscendC::MicroAPI::DataCopyUnAlign(vReg0, u0, srcUb);
            AscendC::MicroAPI::DataCopy<int8_t, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(dstUb, vReg0, maskScaleN);
        }
    }

    static __simd_vf__ inline void PadScaleVf(
        __ubuf__ int8_t* scaleAddr, __ubuf__ int8_t* scaleBlkAddr, uint32_t nkIdx, uint32_t nKRatio, uint16_t firstNum,
        uint16_t lastNum, uint16_t rowLoopNum)
    {
        uint32_t eleNum = firstNum;
        AscendC::MicroAPI::MaskReg maskScaleN = AscendC::MicroAPI::UpdateMask<int8_t>(eleNum);
        AscendC::MicroAPI::RegTensor<int8_t> vReg0;
        AscendC::MicroAPI::UnalignReg u0;
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, scaleAddr);
        AscendC::MicroAPI::DataCopyUnAlign(vReg0, u0, scaleAddr);
        AscendC::MicroAPI::DataCopy<int8_t, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
            scaleBlkAddr, vReg0, maskScaleN);
        scaleAddr += firstNum;
        scaleBlkAddr += (firstNum + 1 + 31) / 32 * 32;

        for (uint16_t mIdx = 0; mIdx < rowLoopNum; ++mIdx) {
            eleNum = nKRatio;
            maskScaleN = AscendC::MicroAPI::UpdateMask<int8_t>(eleNum);
            auto srcUb = scaleAddr + mIdx * nKRatio;
            AscendC::MicroAPI::DataCopyUnAlignPre(u0, srcUb);
            AscendC::MicroAPI::DataCopyUnAlign(vReg0, u0, srcUb);
            AscendC::MicroAPI::DataCopy<int8_t, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                scaleBlkAddr, vReg0, maskScaleN);
            scaleBlkAddr += (nKRatio + 1 + 31) / 32 * 32;
        }

        if (lastNum > 0) {
            eleNum = lastNum;
            maskScaleN = AscendC::MicroAPI::UpdateMask<int8_t>(eleNum);
            auto srcUb = scaleAddr + rowLoopNum * nKRatio;
            AscendC::MicroAPI::DataCopyUnAlignPre(u0, srcUb);
            AscendC::MicroAPI::DataCopyUnAlign(vReg0, u0, srcUb);
            AscendC::MicroAPI::DataCopy<int8_t, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                scaleBlkAddr, vReg0, maskScaleN);
        }
    }
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
#endif // __NPU_ARCH__ == 3510