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

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "fusion/default_fusion_op.h"

struct RotateQuantShapeInfo {
    int64_t M;
    int64_t N;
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
        Params const& params, const ProblemShape& problemShape, float alpha, int64_t axis, int64_t roundMode,
        int64_t scaleAlg, float dstTypeMax, float invDstTypeMax)
    {
        InitGlobalBuffer(params);
        InitProblemShape(problemShape);
        InitQuantParams(alpha, axis, roundMode, scaleAlg, dstTypeMax, invDstTypeMax);
        InitLocalBuffer();
        InitEventIds();
    }

    __aicore__ inline void Quant(uint64_t offset, int64_t blkM, int64_t k)
    {
        int64_t mnSize = blkM * k;
        uint64_t yOffset = offset * static_cast<uint64_t>(mnSize);
        uint64_t scaleOffset = offset * RotateQuantCeilDiv(mnSize, MXFP_DIVISOR_SIZE) * BLOCK_SCALE;
        uint32_t totalDataInUB = static_cast<uint32_t>(mnSize);
        uint64_t inputOffset = totalDataInUB;

        uint16_t alignSize = static_cast<uint16_t>(RotateQuantCeilDiv(mnSize, VEC_N_LEN));
        uint16_t vecNLen = static_cast<uint16_t>(VEC_N_LEN);

        ComputeMxQuant(xTensor_, yTensor_, eMaxTensor_, scaleTensor_, deQuantScaleTensor_,
                       totalDataInUB, inputOffset);
        ComputeTransLayout(scaleTensor_, scaleBlockTensor_, alignSize, vecNLen);

        AscendC::SetFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
        AscendC::WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3_);

        CopyOutputFromUbToGm(yOffset, yTensor_, mnSize);
        CopyScaleFromUbToGm(scaleOffset, scaleBlockTensor_, alignSize);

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
    static constexpr int32_t MN_SIZE = 64 * 1024;
    static constexpr int32_t OUT_SIZE = 32 * 1024;
    static constexpr int32_t EMAX_SIZE = 2 * 1024;
    static constexpr int32_t MXFP_DIVISOR_SIZE = 64;
    static constexpr uint16_t BLOCK_SCALE = 2;

    static constexpr uint16_t MAX_EXP_FOR_BF16 = 0x7f80;
    static constexpr uint16_t MAX_EXP_FOR_FP8 = 0x00ff;
    static constexpr uint16_t BF16_EXP_BIAS = 0x7f00;
    static constexpr int16_t SHR_NUM_FOR_BF16 = 7;
    static constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;
    static constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;
    static constexpr uint16_t FP4_E2M1_MAX_EXP = 0x0100;
    static constexpr uint16_t ABS_MASK_FOR_16BIT = 0x7fff;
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
    static constexpr uint32_t MAN_MASK_FLOAT = 0x007fffff;
    static constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
    static constexpr uint32_t FP32_EXP_BIAS_CUBLAS = 0x00007f00;
    static constexpr uint32_t NAN_CUSTOMIZATION_PACK = 0x00007f81;
    static constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;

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
    AscendC::LocalTensor<bfloat16_t> xClampTensor_;
    AscendC::LocalTensor<int8_t> yTensor_;
    AscendC::LocalTensor<uint16_t> eMaxTensor_;
    AscendC::LocalTensor<int8_t> scaleTensor_;
    AscendC::LocalTensor<uint16_t> deQuantScaleTensor_;
    AscendC::LocalTensor<int8_t> scaleBlockTensor_;

    event_t eventIdVToMte3_;
    event_t eventIdMte3ToV_;

    int64_t alignM_ = 0;
    float alpha_ = 0.0f;
    int64_t axis_ = 0;
    int64_t roundMode_ = 0;
    int64_t scaleAlg_ = 0;
    float dstTypeMax_ = 0.0f;
    float invDstTypeMax_ = 0.0f;
    uint16_t addValueBit_ = 0;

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
        shape_.Mceil = RotateQuantAlign(shape_.M, CEIL_SIZE);
        shape_.Nceil = VEC_N_LEN;
        alignM_ = RotateQuantCeilDiv(shape_.M * shape_.N, VEC_N_LEN);
    }

    __aicore__ inline void InitQuantParams(
        float alpha, int64_t axis, int64_t roundMode, int64_t scaleAlg, float dstTypeMax, float invDstTypeMax)
    {
        if (alpha > 0.0) {
            alpha_ = alpha;
        }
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
    }

    __aicore__ inline void InitLocalBuffer()
    {
        pipe_.InitBuffer(bufQueue_, AscendC::TOTAL_UB_SIZE);
        xTensor_ = bufQueue_.Get<bfloat16_t>();
        xClampTensor_ = xTensor_[MN_SIZE];
        yTensor_ = xClampTensor_[MN_SIZE].template ReinterpretCast<int8_t>();
        eMaxTensor_ = yTensor_[OUT_SIZE].template ReinterpretCast<uint16_t>();
        deQuantScaleTensor_ = eMaxTensor_[EMAX_SIZE];
        scaleTensor_ = deQuantScaleTensor_[EMAX_SIZE].template ReinterpretCast<int8_t>();
        scaleBlockTensor_ = scaleTensor_[EMAX_SIZE];
    }

    __aicore__ inline void InitEventIds()
    {
        eventIdVToMte3_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
        eventIdMte3ToV_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_V));
    }

    __aicore__ inline void CopyOutputFromUbToGm(uint64_t offset, AscendC::LocalTensor<int8_t>& src, int64_t dataSize)
    {
        uint64_t alignedOffset = offset >> 1;
        copy_ubuf_to_gm_align_v2(
            cGlobal_[alignedOffset].GetPhyAddr(),
            (__ubuf__ void*)src.GetPhyAddr(),
            0, 1,
            static_cast<uint32_t>((dataSize * sizeof(int8_t)) >> 1),
            0, 0, 0);
    }

    __aicore__ inline void CopyScaleFromUbToGm(uint64_t offset, AscendC::LocalTensor<int8_t>& src, uint16_t alignSize)
    { 
        uint32_t blockCount = static_cast<uint32_t>(RotateQuantCeilDiv(alignSize * VEC_N_LEN, MXFP_DIVISOR_SIZE));
        copy_ubuf_to_gm_align_v2(
            scaleGlobal_[offset].GetPhyAddr(),
            (__ubuf__ void*)src.GetPhyAddr(),
            0, blockCount, BLOCK_SCALE, 0, BLOCK_SCALE, 32);
    }

    __aicore__ inline void ComputeMxQuant(
        LocalTensor<bfloat16_t>& xTensor, LocalTensor<int8_t>& yTensor, LocalTensor<uint16_t>& eMaxTensor,
        LocalTensor<int8_t>& scaleTensor, LocalTensor<uint16_t>& deQuantScaleTensor, uint32_t totalDataInUB,
        uint64_t inputOffset)
    {
        uint32_t oneRepeatSize = AscendC::GetVecLen() / sizeof(DataTypeIn);
        uint16_t repeatCount = static_cast<uint16_t>(RotateQuantCeilDiv(totalDataInUB, oneRepeatSize * 2));
        uint16_t scaleNum = static_cast<uint16_t>(RotateQuantCeilDiv(totalDataInUB, GROUP_SIZE));
        uint16_t repeatScaleCount = static_cast<uint16_t>(RotateQuantCeilDiv(scaleNum, oneRepeatSize));
        uint16_t repeatScaleHalfCount = static_cast<uint16_t>(RotateQuantCeilDiv(scaleNum, oneRepeatSize / 2));

        __ubuf__ bfloat16_t* xAddr = (__ubuf__ bfloat16_t*)xTensor.GetPhyAddr() + inputOffset;
        __ubuf__ uint16_t* maxExpAddr = (__ubuf__ uint16_t*)eMaxTensor.GetPhyAddr();
        __ubuf__ bfloat16_t* xClampAddr = (__ubuf__ bfloat16_t*)xClampTensor_.GetPhyAddr();

        ComputeExpMax(maxExpAddr, xClampAddr, xAddr, totalDataInUB, repeatCount, oneRepeatSize);

        __ubuf__ uint16_t* deScaleAddr = (__ubuf__ uint16_t*)deQuantScaleTensor.GetPhyAddr();
        __ubuf__ uint16_t* scaleAddr = (__ubuf__ uint16_t*)scaleTensor.GetPhyAddr();

        ComputeScale(scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleCount, repeatScaleHalfCount);

        __ubuf__ int8_t* yAddr = (__ubuf__ int8_t*)yTensor.GetPhyAddr();
        ComputeQuantData(yAddr, xClampAddr, xAddr, deScaleAddr, totalDataInUB, repeatCount);
    }

    __aicore__ inline void ComputeExpMax(
        __ubuf__ uint16_t* maxExpAddr, __ubuf__ bfloat16_t* xClampAddr, __ubuf__ bfloat16_t* xAddr,
        uint32_t totalDataInUB, uint16_t repeatCount, uint32_t oneRepeatSize)
    {
        if (alpha_ > 0.0) {
            if (IsCuBLASMode()) {
                AscendC::VF_CALL<ClampExpMaxVfcuBLAS>(
                    maxExpAddr, xClampAddr, xAddr, totalDataInUB, alpha_, repeatCount, oneRepeatSize);
            } else {
                AscendC::VF_CALL<ClampExpMaxVf>(
                    maxExpAddr, xClampAddr, xAddr, totalDataInUB, alpha_, repeatCount, oneRepeatSize);
            }
        } else {
            if (IsCuBLASMode()) {
                AscendC::VF_CALL<ExpMaxVfcuBLAS>(maxExpAddr, xAddr, totalDataInUB, repeatCount, oneRepeatSize);
            } else {
                AscendC::VF_CALL<ExpMaxVf>(maxExpAddr, xAddr, totalDataInUB, repeatCount, oneRepeatSize);
            }
        }
    }

    __aicore__ inline bool IsCuBLASMode() const { return dstTypeMax_ >= SIX_FLOAT && dstTypeMax_ <= TWELVE_FLOAT; }

    __aicore__ inline void ComputeScale(
        __ubuf__ uint16_t* scaleAddr, __ubuf__ uint16_t* deScaleAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t scaleNum,
        uint16_t repeatScaleCount, uint16_t repeatScaleHalfCount)
    {
        if (dstTypeMax_ == ZERO_FLOAT) {
            AscendC::VF_CALL<ScaleVf>(scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleCount);
        } else if (dstTypeMax_ == SIX_FLOAT || dstTypeMax_ == SEVEN_FLOAT) {
            AscendC::VF_CALL<ScaleVfDynamic>(
                scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleCount, addValueBit_);
        } else {
            AscendC::VF_CALL<ScaleVfcuBLAS>(
                scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleHalfCount, invDstTypeMax_);
        }
    }

    __aicore__ inline void ComputeQuantData(
        __ubuf__ int8_t* yAddr, __ubuf__ bfloat16_t* xClampAddr, __ubuf__ bfloat16_t* xAddr,
        __ubuf__ uint16_t* deScaleAddr, uint32_t totalDataInUB, uint16_t repeatCount)
    {
        __ubuf__ bfloat16_t* srcAddr = (alpha_ > 0.0) ? xClampAddr : xAddr;

        if (roundMode_ == MODE_RINT) {
            AscendC::VF_CALL<QuantVf<AscendC::MicroAPI::RoundMode::CAST_RINT>>(
                yAddr, srcAddr, deScaleAddr, totalDataInUB, repeatCount);
        } else if (roundMode_ == MODE_ROUND) {
            AscendC::VF_CALL<QuantVf<AscendC::MicroAPI::RoundMode::CAST_ROUND>>(
                yAddr, srcAddr, deScaleAddr, totalDataInUB, repeatCount);
        } else if (roundMode_ == MODE_FLOOR) {
            AscendC::VF_CALL<QuantVf<AscendC::MicroAPI::RoundMode::CAST_FLOOR>>(
                yAddr, srcAddr, deScaleAddr, totalDataInUB, repeatCount);
        }
    }

    __aicore__ inline void ComputeTransLayout(
        LocalTensor<int8_t>& scaleTensor, LocalTensor<int8_t>& scaleBlockTensor, uint16_t M, uint16_t N)
    {
        uint16_t scaleBlockN = RotateQuantCeilDiv(N, MXFP_DIVISOR_SIZE) * BLOCK_SCALE;
        __ubuf__ int8_t* qscaleAddr = (__ubuf__ int8_t*)scaleTensor.GetPhyAddr();
        __ubuf__ int8_t* qscaleBlkAddr = (__ubuf__ int8_t*)scaleBlockTensor.GetPhyAddr();
        AscendC::VF_CALL<TransLayoutVf>(qscaleAddr, qscaleBlkAddr, M, scaleBlockN);
    }

    static __simd_vf__ inline void ClampExpMaxVf(
        __ubuf__ uint16_t* dstPtr, __ubuf__ bfloat16_t* dst2Ptr, __ubuf__ bfloat16_t* srcPtr, uint32_t count,
        float alpha, uint16_t repeatTimes, uint32_t oneRepeatSize)
    {
        using MicroAPI = AscendC::MicroAPI;

        MicroAPI::RegTensor<bfloat16_t> vSrcReg0;
        MicroAPI::RegTensor<bfloat16_t> vSrcReg1;
        MicroAPI::RegTensor<bfloat16_t> vAbsReg0;
        MicroAPI::RegTensor<bfloat16_t> vAbsReg1;
        MicroAPI::RegTensor<bfloat16_t> vmaxValueReg;
        MicroAPI::RegTensor<bfloat16_t> vcgMaxReg;
        MicroAPI::RegTensor<bfloat16_t> vLimitReg;
        MicroAPI::RegTensor<bfloat16_t> vnegLimitReg;
        MicroAPI::RegTensor<bfloat16_t> vclampReg0;
        MicroAPI::RegTensor<bfloat16_t> vclampReg1;
        MicroAPI::RegTensor<uint16_t> vExpExtract;
        MicroAPI::RegTensor<uint16_t> expMaskBF16;

        MicroAPI::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
        MicroAPI::MaskReg maskReg;
        MicroAPI::UnalignReg u1;
        MicroAPI::AddrReg aReg;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = MicroAPI::CreateAddrReg<uint32_t>(i, oneRepeatSize);
            maskReg = MicroAPI::UpdateMask<bfloat16_t>(count);

            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_DINTLV_B16>(vSrcReg0, vSrcReg1, srcPtr, aReg);
            MicroAPI::Abs(vAbsReg0, vSrcReg0, maskReg);
            MicroAPI::Abs(vAbsReg1, vSrcReg1, maskReg);
            MicroAPI::Max(vmaxValueReg, vAbsReg0, vAbsReg1, maskReg);
            MicroAPI::ReduceDataBlock<MicroAPI::ReduceType::MAX>(vcgMaxReg, vmaxValueReg, maskReg);
            MicroAPI::Muls(vLimitReg, vcgMaxReg, alpha, maskReg);
            MicroAPI::And(vExpExtract, (MicroAPI::RegTensor<uint16_t>&)vLimitReg, expMaskBF16, maskReg);
            MicroAPI::StoreUnAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dstPtr, vExpExtract, u1, STORE_UNALIGN_STRIDE_BYTES);

            MicroAPI::Neg(vnegLimitReg, vLimitReg, maskReg);
            MicroAPI::Max(vclampReg0, vSrcReg0, vnegLimitReg, maskReg);
            MicroAPI::Min(vclampReg0, vclampReg0, vLimitReg, maskReg);
            MicroAPI::Max(vclampReg1, vSrcReg1, vnegLimitReg, maskReg);
            MicroAPI::Min(vclampReg1, vclampReg1, vLimitReg, maskReg);
            MicroAPI::StoreUnAlign<bfloat16_t, MicroAPI::StoreDist::DIST_NORM_B16>(
                dst2Ptr, vclampReg0, vclampReg1, aReg, maskReg);
        }
        MicroAPI::StoreUnAlignPost(dstPtr, u1, 0);
        MicroAPI::StoreUnAlignPost(dst2Ptr, u1, 0);
    }

    static __simd_vf__ inline void ClampExpMaxVfcuBLAS(
        __ubuf__ uint16_t* dstPtr, __ubuf__ bfloat16_t* dst2Ptr, __ubuf__ bfloat16_t* srcPtr, uint32_t count,
        float alpha, uint16_t repeatTimes, uint32_t oneRepeatSize)
    {
        using MicroAPI = AscendC::MicroAPI;

        MicroAPI::RegTensor<bfloat16_t> vSrcReg0;
        MicroAPI::RegTensor<bfloat16_t> vSrcReg1;
        MicroAPI::RegTensor<bfloat16_t> vAbsReg0;
        MicroAPI::RegTensor<bfloat16_t> vAbsReg1;
        MicroAPI::RegTensor<bfloat16_t> vcgMaxReg;
        MicroAPI::RegTensor<bfloat16_t> vLimitReg;
        MicroAPI::RegTensor<bfloat16_t> vnegLimitReg;
        MicroAPI::RegTensor<bfloat16_t> vclampReg0;
        MicroAPI::RegTensor<bfloat16_t> vclampReg1;
        MicroAPI::RegTensor<uint16_t> vdMaxExp;
        MicroAPI::RegTensor<uint16_t> absMask16Bit;

        MicroAPI::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
        MicroAPI::MaskReg maskReg;
        MicroAPI::UnalignReg u1;
        MicroAPI::AddrReg aReg;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = MicroAPI::CreateAddrReg<uint32_t>(i, oneRepeatSize);
            maskReg = MicroAPI::UpdateMask<bfloat16_t>(count);

            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_DINTLV_B16>(vSrcReg0, vSrcReg1, srcPtr, aReg);
            MicroAPI::And(
                (MicroAPI::RegTensor<uint16_t>&)vAbsReg0, (MicroAPI::RegTensor<uint16_t>&)vSrcReg0, absMask16Bit,
                maskReg);
            MicroAPI::And(
                (MicroAPI::RegTensor<uint16_t>&)vAbsReg1, (MicroAPI::RegTensor<uint16_t>&)vSrcReg1, absMask16Bit,
                maskReg);
            MicroAPI::Max(
                vdMaxExp, (MicroAPI::RegTensor<uint16_t>&)vAbsReg0, (MicroAPI::RegTensor<uint16_t>&)vAbsReg1, maskReg);
            MicroAPI::ReduceDataBlock<MicroAPI::ReduceType::MAX>(
                vcgMaxReg, (MicroAPI::RegTensor<bfloat16_t>&)vdMaxExp, maskReg);
            MicroAPI::Muls(vLimitReg, vcgMaxReg, alpha, maskReg);
            MicroAPI::StoreUnAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dstPtr, (MicroAPI::RegTensor<uint16_t>&)vLimitReg, u1, STORE_UNALIGN_STRIDE_BYTES);

            MicroAPI::Neg(vnegLimitReg, vLimitReg, maskReg);
            MicroAPI::Max(vclampReg0, vSrcReg0, vnegLimitReg, maskReg);
            MicroAPI::Min(vclampReg0, vclampReg0, vLimitReg, maskReg);
            MicroAPI::Max(vclampReg1, vSrcReg1, vnegLimitReg, maskReg);
            MicroAPI::Min(vclampReg1, vclampReg1, vLimitReg, maskReg);
            MicroAPI::StoreUnAlign<bfloat16_t, MicroAPI::StoreDist::DIST_NORM_B16>(
                dst2Ptr, vclampReg0, vclampReg1, aReg, maskReg);
        }
        MicroAPI::StoreUnAlignPost(dstPtr, u1, 0);
        MicroAPI::StoreUnAlignPost(dst2Ptr, u1, 0);
    }

    static __simd_vf__ inline void ExpMaxVf(
        __ubuf__ uint16_t* dstPtr, __ubuf__ bfloat16_t* srcPtr, uint32_t count, uint16_t repeatTimes,
        uint32_t oneRepeatSize)
    {
        using MicroAPI = AscendC::MicroAPI;

        MicroAPI::RegTensor<bfloat16_t> vSrcReg0;
        MicroAPI::RegTensor<bfloat16_t> vSrcReg1;
        MicroAPI::RegTensor<uint16_t> vExpExtract0;
        MicroAPI::RegTensor<uint16_t> vExpExtract1;
        MicroAPI::RegTensor<uint16_t> vdMaxExp;
        MicroAPI::RegTensor<uint16_t> expMaskBF16;

        MicroAPI::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
        MicroAPI::MaskReg maskReg;
        MicroAPI::UnalignReg u1;
        MicroAPI::AddrReg aReg;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = MicroAPI::CreateAddrReg<uint32_t>(i, oneRepeatSize);
            maskReg = MicroAPI::UpdateMask<bfloat16_t>(count);

            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_DINTLV_B16>(vSrcReg0, vSrcReg1, srcPtr, aReg);
            MicroAPI::And(vExpExtract0, (MicroAPI::RegTensor<uint16_t>&)vSrcReg0, expMaskBF16, maskReg);
            MicroAPI::And(vExpExtract1, (MicroAPI::RegTensor<uint16_t>&)vSrcReg1, expMaskBF16, maskReg);
            MicroAPI::Max(vdMaxExp, vExpExtract0, vExpExtract1, maskReg);
            MicroAPI::ReduceDataBlock<MicroAPI::ReduceType::MAX>(vdMaxExp, vdMaxExp, maskReg);
            MicroAPI::StoreUnAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dstPtr, vdMaxExp, u1, STORE_UNALIGN_STRIDE_BYTES);
        }
        MicroAPI::StoreUnAlignPost(dstPtr, u1, 0);
    }

    static __simd_vf__ inline void ExpMaxVfcuBLAS(
        __ubuf__ uint16_t* dstPtr, __ubuf__ bfloat16_t* srcPtr, uint32_t count, uint16_t repeatTimes,
        uint32_t oneRepeatSize)
    {
        using MicroAPI = AscendC::MicroAPI;

        MicroAPI::RegTensor<bfloat16_t> vSrcReg0;
        MicroAPI::RegTensor<bfloat16_t> vSrcReg1;
        MicroAPI::RegTensor<uint16_t> vdMaxExp;
        MicroAPI::RegTensor<uint16_t> absMask16Bit;

        MicroAPI::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
        MicroAPI::MaskReg maskReg;
        MicroAPI::UnalignReg u1;
        MicroAPI::AddrReg aReg;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = MicroAPI::CreateAddrReg<uint32_t>(i, oneRepeatSize);
            maskReg = MicroAPI::UpdateMask<bfloat16_t>(count);

            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_DINTLV_B16>(vSrcReg0, vSrcReg1, srcPtr, aReg);
            MicroAPI::And(
                (MicroAPI::RegTensor<uint16_t>&)vSrcReg0, (MicroAPI::RegTensor<uint16_t>&)vSrcReg0, absMask16Bit,
                maskReg);
            MicroAPI::And(
                (MicroAPI::RegTensor<uint16_t>&)vSrcReg1, (MicroAPI::RegTensor<uint16_t>&)vSrcReg1, absMask16Bit,
                maskReg);
            MicroAPI::Max(
                vdMaxExp, (MicroAPI::RegTensor<uint16_t>&)vSrcReg0, (MicroAPI::RegTensor<uint16_t>&)vSrcReg1, maskReg);
            MicroAPI::ReduceDataBlock<MicroAPI::ReduceType::MAX>(vdMaxExp, vdMaxExp, maskReg);
            MicroAPI::StoreUnAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dstPtr, vdMaxExp, u1, STORE_UNALIGN_STRIDE_BYTES);
        }
        MicroAPI::StoreUnAlignPost(dstPtr, u1, 0);
    }

    static __simd_vf__ inline void ScaleVf(
        __ubuf__ uint16_t* dstPtr, __ubuf__ uint16_t* dst2Ptr, __ubuf__ uint16_t* srcPtr, uint32_t scaleNum,
        uint16_t repeatTimes)
    {
        using MicroAPI = AscendC::MicroAPI;

        MicroAPI::RegTensor<uint16_t> vdMaxExp;
        MicroAPI::RegTensor<uint16_t> expMask;
        MicroAPI::RegTensor<uint16_t> sharedExp;
        MicroAPI::RegTensor<uint16_t> scaleValue;
        MicroAPI::RegTensor<uint16_t> halfScale;
        MicroAPI::RegTensor<uint16_t> maxExpValue;
        MicroAPI::RegTensor<uint16_t> scaleBias;
        MicroAPI::RegTensor<uint16_t> zeroRegTensor;
        MicroAPI::RegTensor<uint16_t> nanRegTensor;
        MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;
        MicroAPI::RegTensor<uint16_t> specialExpRegTensor;

        MicroAPI::Duplicate(expMask, MAX_EXP_FOR_BF16);
        MicroAPI::Duplicate(maxExpValue, FP4_E2M1_MAX_EXP);
        MicroAPI::Duplicate(scaleBias, BF16_EXP_BIAS);
        MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        MicroAPI::Duplicate(zeroRegTensor, 0);
        MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        MicroAPI::MaskReg cmpResult;
        MicroAPI::MaskReg zeroMask;
        MicroAPI::MaskReg invalidDataMask;
        MicroAPI::MaskReg specialDataMask;
        MicroAPI::MaskReg preMaskScale;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            preMaskScale = MicroAPI::UpdateMask<uint16_t>(scaleNum);
            MicroAPI::LoadAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(vdMaxExp, srcPtr, vfLen16);

            MicroAPI::Compare<uint16_t, MicroAPI::CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);
            MicroAPI::Compare<uint16_t, MicroAPI::CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
            MicroAPI::Compare<uint16_t, MicroAPI::CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

            MicroAPI::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);
            MicroAPI::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
            MicroAPI::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);
            MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
            MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            MicroAPI::StoreAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK_B16>(
                dstPtr, scaleValue, vfLen32, preMaskScale);

            MicroAPI::Compare<uint16_t, MicroAPI::CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            MicroAPI::StoreAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dst2Ptr, halfScale, vfLen16, preMaskScale);
        }
    }

    static __simd_vf__ inline void ScaleVfDynamic(
        __ubuf__ uint16_t* dstPtr, __ubuf__ uint16_t* dst2Ptr, __ubuf__ uint16_t* srcPtr, uint32_t scaleNum,
        uint16_t repeatTimes, uint16_t addValueBit)
    {
        using MicroAPI = AscendC::MicroAPI;

        MicroAPI::RegTensor<uint16_t> vdMaxExp;
        MicroAPI::RegTensor<uint16_t> vdMaxExpAdd;
        MicroAPI::RegTensor<uint16_t> vdMaxExpOnly;
        MicroAPI::RegTensor<uint16_t> sharedExp;
        MicroAPI::RegTensor<uint16_t> scaleValue;
        MicroAPI::RegTensor<uint16_t> halfScale;
        MicroAPI::RegTensor<uint16_t> expMask;
        MicroAPI::RegTensor<uint16_t> addValue;
        MicroAPI::RegTensor<uint16_t> maxExpValue;
        MicroAPI::RegTensor<uint16_t> scaleBias;
        MicroAPI::RegTensor<uint16_t> zeroRegTensor;
        MicroAPI::RegTensor<uint16_t> nanRegTensor;
        MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;
        MicroAPI::RegTensor<uint16_t> specialExpRegTensor;

        MicroAPI::Duplicate(expMask, MAX_EXP_FOR_BF16);
        MicroAPI::Duplicate(addValue, addValueBit);
        MicroAPI::Duplicate(maxExpValue, FP4_E2M1_MAX_EXP);
        MicroAPI::Duplicate(scaleBias, BF16_EXP_BIAS);
        MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        MicroAPI::Duplicate(zeroRegTensor, 0);
        MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        MicroAPI::MaskReg cmpResult;
        MicroAPI::MaskReg zeroMask;
        MicroAPI::MaskReg invalidDataMask;
        MicroAPI::MaskReg specialDataMask;
        MicroAPI::MaskReg preMaskScale;

        for (uint16_t i = 0; i < repeatTimes; i++) {
            preMaskScale = MicroAPI::UpdateMask<uint16_t>(scaleNum);
            MicroAPI::LoadAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(vdMaxExp, srcPtr, vfLen16);

            MicroAPI::And(vdMaxExpOnly, vdMaxExp, expMask, preMaskScale);
            MicroAPI::Compare<uint16_t, MicroAPI::CMPMODE::NE>(cmpResult, vdMaxExpOnly, expMask, preMaskScale);
            MicroAPI::Compare<uint16_t, MicroAPI::CMPMODE::NE>(zeroMask, vdMaxExpOnly, zeroRegTensor, preMaskScale);
            MicroAPI::Compare<uint16_t, MicroAPI::CMPMODE::LT>(
                invalidDataMask, vdMaxExpOnly, maxExpValue, preMaskScale);

            MicroAPI::Add(vdMaxExpAdd, vdMaxExp, addValue, preMaskScale);
            MicroAPI::And(vdMaxExpAdd, vdMaxExpAdd, expMask, preMaskScale);
            MicroAPI::Select<uint16_t>(vdMaxExpAdd, maxExpValue, vdMaxExpAdd, invalidDataMask);
            MicroAPI::Sub(sharedExp, vdMaxExpAdd, maxExpValue, preMaskScale);

            MicroAPI::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);
            MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
            MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            MicroAPI::StoreAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK_B16>(
                dstPtr, scaleValue, vfLen32, preMaskScale);

            MicroAPI::Compare<uint16_t, MicroAPI::CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            MicroAPI::StoreAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_NORM>(
                dst2Ptr, halfScale, vfLen16, preMaskScale);
        }
    }

    static __simd_vf__ inline void ScaleVfcuBLAS(
        __ubuf__ uint16_t* dstPtr, __ubuf__ uint16_t* dst2Ptr, __ubuf__ uint16_t* srcPtr, uint32_t scaleNum,
        uint16_t repeatTimes, float invDstTypeMax)
    {
        using MicroAPI = AscendC::MicroAPI;

        MicroAPI::RegTensor<uint16_t> max16;
        MicroAPI::RegTensor<uint32_t> max32;
        MicroAPI::RegTensor<uint32_t> exp32;
        MicroAPI::RegTensor<uint32_t> man32;
        MicroAPI::RegTensor<uint32_t> expAddOne32;
        MicroAPI::RegTensor<uint32_t> extractExp;
        MicroAPI::RegTensor<uint16_t> expOut;
        MicroAPI::RegTensor<uint32_t> halfScale;
        MicroAPI::RegTensor<uint16_t> recExpOut;
        MicroAPI::RegTensor<uint32_t> manMaskFP32;
        MicroAPI::RegTensor<uint32_t> expMask;
        MicroAPI::RegTensor<uint32_t> zeroRegTensor32;
        MicroAPI::RegTensor<uint32_t> scaleBias;
        MicroAPI::RegTensor<uint32_t> nanRegTensor;
        MicroAPI::RegTensor<uint32_t> fp4NanRegTensor;
        MicroAPI::RegTensor<float> invMax;

        MicroAPI::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
        MicroAPI::Duplicate(expMask, MAX_EXP_FOR_FP32);
        MicroAPI::Duplicate(zeroRegTensor32, 0);
        MicroAPI::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
        MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
        MicroAPI::Duplicate(fp4NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);
        MicroAPI::Duplicate(invMax, invDstTypeMax);

        MicroAPI::MaskReg cmpResult;
        MicroAPI::MaskReg zeroMask;
        MicroAPI::MaskReg p0;
        MicroAPI::MaskReg p1;
        MicroAPI::MaskReg p2;
        MicroAPI::MaskReg preMaskScale;
        MicroAPI::MaskReg dataMaskB16Half = MicroAPI::UpdateMask<uint16_t>(64);

        static constexpr MicroAPI::CastTrait castTraitHalf2Float = {
            MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
            MicroAPI::RoundMode::UNKNOWN};

        for (uint16_t i = 0; i < repeatTimes; i++) {
            preMaskScale = MicroAPI::UpdateMask<uint32_t>(scaleNum);
            MicroAPI::LoadAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                max16, srcPtr, vfLen32);

            MicroAPI::Cast<float, bfloat16_t, castTraitHalf2Float>(
                (MicroAPI::RegTensor<float>&)max32, (MicroAPI::RegTensor<bfloat16_t>&)max16, preMaskScale);
            MicroAPI::Compare<uint32_t, MicroAPI::CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
            MicroAPI::Compare<uint32_t, MicroAPI::CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);

            MicroAPI::Mul((MicroAPI::RegTensor<float>&)max32, (MicroAPI::RegTensor<float>&)max32, invMax, preMaskScale);
            MicroAPI::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
            MicroAPI::And(man32, max32, manMaskFP32, preMaskScale);

            MicroAPI::CompareScalar<uint32_t, MicroAPI::CMPMODE::GT>(p0, exp32, NUMBER_ZERO, preMaskScale);
            MicroAPI::CompareScalar<uint32_t, MicroAPI::CMPMODE::LT>(p1, exp32, NUMBER_TWO_FIVE_FOUR, preMaskScale);
            MicroAPI::CompareScalar<uint32_t, MicroAPI::CMPMODE::GT>(p2, man32, NUMBER_ZERO, preMaskScale);
            MicroAPI::MaskAnd(p0, p0, p1, preMaskScale);
            MicroAPI::MaskAnd(p0, p0, p2, preMaskScale);

            MicroAPI::Adds(expAddOne32, exp32, 1, preMaskScale);
            MicroAPI::Select(extractExp, expAddOne32, exp32, p0);
            MicroAPI::Select<uint32_t>(extractExp, extractExp, fp4NanRegTensor, cmpResult);
            MicroAPI::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
            MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(expOut, extractExp);

            MicroAPI::StoreAlign<uint16_t, MicroAPI::StoreDist::DIST_PACK_B16>(
                dstPtr + i * SCALE_STORE_STRIDE, expOut, dataMaskB16Half);

            MicroAPI::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
            MicroAPI::Sub(halfScale, scaleBias, extractExp, preMaskScale);
            MicroAPI::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            MicroAPI::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
            MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(recExpOut, halfScale);

            MicroAPI::StoreAlign<uint16_t>(dst2Ptr + i * vfLen32, recExpOut, dataMaskB16Half);
        }
    }

    template <AscendC::MicroAPI::RoundMode roundMode>
    static __simd_vf__ inline void QuantVf(
        __ubuf__ int8_t* dstPtr, __ubuf__ bfloat16_t* srcPtr, __ubuf__ uint16_t* src2Ptr, uint32_t oneRepeatSize,
        uint16_t repeatTimes)
    {
        using MicroAPI = AscendC::MicroAPI;

        MicroAPI::MaskReg dataMask1;
        MicroAPI::MaskReg dataMask2;
        MicroAPI::RegTensor<uint16_t> halfScaleForMul;
        MicroAPI::RegTensor<bfloat16_t> vdExp0;
        MicroAPI::RegTensor<bfloat16_t> vdExp1;
        MicroAPI::RegTensor<fp4x2_e2m1_t> vdExp0FP4;
        MicroAPI::RegTensor<fp4x2_e2m1_t> vdExp1FP4;
        MicroAPI::AddrReg aReg;

        static constexpr MicroAPI::CastTrait castTrait = {
            MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, roundMode};

        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = MicroAPI::CreateAddrReg<uint16_t>(i, oneRepeatSize);
            dataMask1 = MicroAPI::UpdateMask<bfloat16_t>(oneRepeatSize);
            dataMask2 = MicroAPI::UpdateMask<bfloat16_t>(oneRepeatSize);

            MicroAPI::DataCopy<
                bfloat16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcPtr, 128 * 2);
            MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, src2Ptr, 8);

            MicroAPI::Mul(vdExp0, vdExp0, (MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            MicroAPI::Mul(vdExp1, vdExp1, (MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
            MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTrait>(vdExp0FP4, vdExp0, dataMask1);
            MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTrait>(vdExp1FP4, vdExp1, dataMask2);

            MicroAPI::DataCopy<int8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK4_B32>(
                dstPtr, (MicroAPI::RegTensor<int8_t>&)vdExp0FP4, 64, dataMask1);
            MicroAPI::DataCopy<int8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK4_B32>(
                dstPtr, (MicroAPI::RegTensor<int8_t>&)vdExp1FP4, 64, dataMask2);
        }
    }

    static __simd_vf__ inline void TransLayoutVf(
        __ubuf__ int8_t* scaleAddr, __ubuf__ int8_t* scaleBlkAddr, uint16_t mSize, uint16_t scaleBlockN)
    {
        using MicroAPI = AscendC::MicroAPI;

        for (uint16_t mIdx = 0; mIdx < mSize; ++mIdx) {
            MicroAPI::MaskReg maskScaleN = MicroAPI::UpdateMask<int8_t>(scaleBlockN);
            MicroAPI::RegTensor<int8_t> vReg0;
            MicroAPI::UnalignReg u0;
            auto srcUb = scaleAddr + mIdx * scaleBlockN;
            auto dstUb = scaleBlkAddr + mIdx * 32;

            MicroAPI::DataCopyUnAlignPre(u0, srcUb);
            MicroAPI::DataCopyUnAlign(vReg0, u0, srcUb);
            MicroAPI::DataCopy<int8_t, MicroAPI::StoreDist::DIST_NORM_B8>(dstUb, vReg0, maskScaleN);
        }
    }
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
#endif // CMCT_INCLUDE_EPILOGUE_BLOCK_EPILOGUE_ROTATE_QUANT_H