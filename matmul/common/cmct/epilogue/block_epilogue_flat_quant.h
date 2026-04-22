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
 * \file block_epilogue_flat_quant.h
 * \brief
 */

#ifndef CMCT_INCLUDE_EPILOGUE_BLOCK_EPILOGUE_FLAT_QUANT_H
#define CMCT_INCLUDE_EPILOGUE_BLOCK_EPILOGUE_FLAT_QUANT_H
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "fusion/default_fusion_op.h"
namespace Cmct {
namespace Gemm {
namespace Block {
constexpr int32_t M_SPLIT_COUNT = 2;
constexpr int32_t CEIL_SIZE = 16;
constexpr int32_t GROUP_SIZE = 32;
constexpr int32_t VEC_N_LEN = 64;
constexpr int32_t DOUBLE_VEC_N_LEN = 128;
constexpr int32_t MN_SIZE = 64 * 1024;
constexpr int32_t OUT_SIZE = 32 * 1024;
constexpr int32_t EMAX_SIZE = 2 * 1024;
constexpr int32_t MXFP_DIVISOR_SIZE = 64;
constexpr uint16_t MAX_EXP_FOR_BF16 = 0x7f80;
constexpr uint16_t MAX_EXP_FOR_FP8 = 0x00ff;
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;
constexpr uint16_t FP4_E2M1_MAX_EXP = 0x0100;
constexpr uint16_t BLOCK_SCALE = 2;
template <
    typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_,
    typename FusionOp_ = DefaultFusion<DataTypeOut_, DataTypeIn_>>
class BlockEpilogueFlatQuant {
public:
    __aicore__ inline BlockEpilogueFlatQuant()
    {}

    struct Arguments {
        GM_ADDR outGmAddr{nullptr};
        GM_ADDR scaleGmAddr{nullptr};
    };

    struct Params {
        GM_ADDR outGmAddr{nullptr};
        GM_ADDR scaleGmAddr{nullptr};
    };

    using DataTypeIn = DataTypeIn_;
    using DataTypeOut = DataTypeOut_;
    using DataTypeScale = DataTypeScale_;
    using FusionOp = FusionOp_;

    // block shape
    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    TPipe pipe;

    // input ub tensor and output global tensor
    AscendC::LocalTensor<DataTypeIn> ubLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
    AscendC::GlobalTensor<int8_t> cGlobal_;
    AscendC::GlobalTensor<int8_t> scaleGlobal_;

    // attribute
    ProblemShape problemShape_;

    __aicore__ inline void Init(Params const& params, ProblemShape& problemShape)
    {
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.outGmAddr));
        scaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.scaleGmAddr));
        problemShape_ = problemShape;

        shape.M = Get<MNK_M>(problemShape_);
        shape.N = Get<MNK_N>(problemShape_);
        shape.K = Get<MNK_B>(problemShape_);

        shape.Mceil = (shape.M + CEIL_SIZE - 1) / CEIL_SIZE * CEIL_SIZE;
        shape.Nceil = VEC_N_LEN;
        AlignM = (shape.M * shape.N + VEC_N_LEN-1)/VEC_N_LEN;

        pipe.InitBuffer(bufQueue, AscendC::TOTAL_UB_SIZE);
        yTensor = xTensor[MN_SIZE].template ReinterpretCast<int8_t>();
        emaxTensor = yTensor[OUT_SIZE].template ReinterpretCast<uint16_t>();
        deqscaleTensor = emaxTensor[EMAX_SIZE];
        qscaleTensor = deqscaleTensor[EMAX_SIZE].template ReinterpretCast<int8_t>();
        qscaleBlockTensor = qscaleTensor[EMAX_SIZE];

        eventIdVToS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
        eventIdVToMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        eventIdMte3ToV = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
        eventIdMte3ToS = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
    }

    __aicore__ inline void Quant(int64_t batchIdx, int64_t batch)
    {
        uint64_t yOffset = batchIdx * shape.M * shape.N;
        uint64_t scaleOffset = batchIdx * ((shape.M * shape.N+MXFP_DIVISOR_SIZE-1 )/MXFP_DIVISOR_SIZE) * 2;
        int64_t totalDataInUB = shape.M * shape.N;
        computeMxQuant(
            xTensor, yTensor, emaxTensor, qscaleTensor, deqscaleTensor, totalDataInUB, batch * totalDataInUB);
        computeTransLayout(qscaleTensor, qscaleBlockTensor, AlignM, shape.Nceil);
        AscendC::SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        AscendC::WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);

        CopyOutputFromUb2Gm(shape.M, yOffset, yTensor);
        CopyScaleFromUb2Gm(AlignM, scaleOffset, qscaleBlockTensor);
        AscendC::SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        AscendC::WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    }

    __aicore__ inline void CopyOutputFromUb2Gm(uint64_t M, uint64_t offset, AscendC::LocalTensor<int8_t>& src)
    {
        offset = offset >> 1;
        copy_ubuf_to_gm_align_v2(
            cGlobal_[offset].GetPhyAddr(), (__ubuf__ void*)src.GetPhyAddr(), 0, 1, (M * shape.N * sizeof(int8_t)) >> 1,
            0, 0, 0);
    }

    __aicore__ inline void CopyScaleFromUb2Gm(uint64_t M, uint64_t offset, AscendC::LocalTensor<int8_t>& src)
    {
        uint32_t blockCount = (M * shape.Nceil + MXFP_DIVISOR_SIZE -1)/MXFP_DIVISOR_SIZE;
        uint32_t blockLen = BLOCK_SCALE;
        copy_ubuf_to_gm_align_v2(
            scaleGlobal_[offset].GetPhyAddr(), (__ubuf__ void*)src.GetPhyAddr(), 0, blockCount, blockLen, 0, BLOCK_SCALE,
            32);
    }

    __aicore__ inline void computeMxQuant(
        LocalTensor<bfloat16_t>& xTensor, LocalTensor<int8_t>& yTensor, LocalTensor<uint16_t>& emaxTensor,
        LocalTensor<int8_t>& qscaleTensor, LocalTensor<uint16_t>& deqscaleTensor, int64_t totalDataInUB, int64_t offset)
    {
        uint32_t MNCeil = totalDataInUB;
        uint32_t oneRepeateSize = AscendC::GetVecLen() / sizeof(DataTypeIn);
        uint16_t repeatCount = (MNCeil + oneRepeateSize * 2 - 1) / (oneRepeateSize * 2);
        uint32_t scaleNum = (MNCeil + GROUP_SIZE - 1) / GROUP_SIZE;
        uint16_t repeateScaleCount = (scaleNum + oneRepeateSize - 1) / oneRepeateSize;

        __ubuf__ bfloat16_t* xAddr = (__ubuf__ bfloat16_t*)xTensor.GetPhyAddr() + offset;
        __ubuf__ uint16_t* maxExpAddr = (__ubuf__ uint16_t*)emaxTensor.GetPhyAddr();
        AscendC::VF_CALL<ExpMaxVf>(maxExpAddr, xAddr, MNCeil, repeatCount, oneRepeateSize);

        __ubuf__ uint16_t* deScaleAddr = (__ubuf__ uint16_t*)deqscaleTensor.GetPhyAddr();
        __ubuf__ uint16_t* scaleAddr = (__ubuf__ uint16_t*)qscaleTensor.GetPhyAddr();
        AscendC::VF_CALL<ScaleVf>(scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeateScaleCount);

        __ubuf__ int8_t* yAddr = (__ubuf__ int8_t*)yTensor.GetPhyAddr();
        AscendC::VF_CALL<QuantVf>(yAddr, xAddr, deScaleAddr, MNCeil, repeatCount);
    }

    __aicore__ inline void computeTransLayout(
        LocalTensor<int8_t>& qscaleTensor, LocalTensor<int8_t>& qscaleBlockTensor, uint64_t M, uint64_t N)
    {
        uint16_t mSize = static_cast<uint16_t>(M);
        uint16_t scaleBlockN = static_cast<uint32_t>(AscendC::CeilDiv(N, MXFP_DIVISOR_SIZE) * 2);

        __ubuf__ int8_t* qscaleAddr = (__ubuf__ int8_t*)qscaleTensor.GetPhyAddr();
        __ubuf__ int8_t* qscaleBlkAddr = (__ubuf__ int8_t*)qscaleBlockTensor.GetPhyAddr();
        AscendC::VF_CALL<TransLayoutVf>(qscaleAddr, qscaleBlkAddr, mSize, scaleBlockN);
    }

    __aicore__ inline void ClearTensor()
    {
        Duplicate<bfloat16_t>(xTensor, (bfloat16_t)0, MN_SIZE);
        Duplicate<uint16_t>(emaxTensor, (uint16_t)0, EMAX_SIZE);
        Duplicate<int8_t>(qscaleTensor, (int8_t)0, EMAX_SIZE);
        Duplicate<uint16_t>(deqscaleTensor, (uint16_t)0, EMAX_SIZE);
        Duplicate<int8_t>(qscaleBlockTensor, (int8_t)0, EMAX_SIZE);
        PipeBarrier<PIPE_V>();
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
                dstPtr, vdMaxExp, u1, 8);
        }
        AscendC::MicroAPI::StoreUnAlignPost(dstPtr, u1, 0);
    }

    static __simd_vf__ inline void ScaleVf(
        __ubuf__ uint16_t* dstPtr, __ubuf__ uint16_t* dst2Ptr, __ubuf__ uint16_t* srcPtr, uint32_t scaleNum,
        uint16_t repeatTimes)
    {
        AscendC::MicroAPI::RegTensor<uint16_t> expMask, sharedExp, scaleValue, scaleBias, halfScale, fp8NanRegTensor;
        AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_BF16);
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0, vdExp1;
        AscendC::MicroAPI::MaskReg cmpResult, zeroMask, cmpResultSub, preMaskScale;
        AscendC::MicroAPI::RegTensor<uint16_t> maxExpValue, zeroRegTensor, nanRegTensor, specialExpRegTensor;
        AscendC::MicroAPI::Duplicate(maxExpValue, FP4_E2M1_MAX_EXP);
        AscendC::MicroAPI::Duplicate(scaleBias, BF16_EXP_BIAS);
        AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        AscendC::MicroAPI::Duplicate(zeroRegTensor, 0);
        AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);

        AscendC::MicroAPI::MaskReg invalidDataMask, specialDataMask;
        AscendC::MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(scaleNum);
            AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, srcPtr, 128);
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
                AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(dstPtr, scaleValue, 64, preMaskScale);
            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::EQ>(
                specialDataMask, sharedExp, scaleBias, preMaskScale);

            AscendC::MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);
            AscendC::MicroAPI::StoreAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dst2Ptr, halfScale, 128, preMaskScale);
        }
    }

    static __simd_vf__ inline void QuantVf(
        __ubuf__ int8_t* dstPtr, __ubuf__ bfloat16_t* srcPtr, __ubuf__ uint16_t* src2Ptr, uint32_t oneRepeatSize,
        uint16_t repeatTimes)
    {
        AscendC::MicroAPI::MaskReg dataMask1;
        AscendC::MicroAPI::MaskReg dataMask2;
        AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0Convert;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1Convert;

        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1Bf16;

        AscendC::MicroAPI::RegTensor<fp4x2_e2m1_t> vdExp0FP4;
        AscendC::MicroAPI::RegTensor<fp4x2_e2m1_t> vdExp1FP4;

        AscendC::MicroAPI::RegTensor<bfloat16_t> vdBf16Exp0FP4;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdBf16Exp1FP4;

        AscendC::MicroAPI::AddrReg aReg;
        static constexpr AscendC::MicroAPI::CastTrait castTrait = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        for (uint16_t i = 0; i < repeatTimes; i++) {
            aReg = AscendC::MicroAPI::CreateAddrReg<uint16_t>(i, oneRepeatSize);
            dataMask1 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(oneRepeatSize);
            dataMask2 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(oneRepeatSize);

            AscendC::MicroAPI::DataCopy<
                bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcPtr, 128 * 2); // copy two chunks from srcAddr to regbase
            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, src2Ptr, 8);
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

    static __simd_vf__ inline void TransLayoutVf(
        __ubuf__ int8_t* scaleAddr, __ubuf__ int8_t* scaleBlkAddr, uint16_t mSize, uint16_t scaleBlockN)
    {
        for (uint16_t mIdx = 0; mIdx < mSize; ++mIdx) {
            uint32_t eleNum = scaleBlockN;
            AscendC::MicroAPI::MaskReg maskScaleN = AscendC::MicroAPI::UpdateMask<int8_t>(eleNum);
            AscendC::MicroAPI::RegTensor<int8_t> vReg0;
            AscendC::MicroAPI::UnalignReg u0, u1;
            auto srcUb = scaleAddr + mIdx * scaleBlockN;
            AscendC::MicroAPI::DataCopyUnAlignPre(u0, srcUb);
            AscendC::MicroAPI::DataCopyUnAlign(vReg0, u0, srcUb);
            auto dstUb = scaleBlkAddr + mIdx * 32;
            AscendC::MicroAPI::DataCopy<int8_t, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(dstUb, vReg0, maskScaleN);
        }
    }

    __aicore__ inline auto GetTensor()
    {
        return ubLocal_;
    }

    __aicore__ inline void operator()(int64_t batchIdx, uint64_t iterBatch)
    {
        for (int batch = 0; batch < iterBatch; batch++) {
            Quant(batchIdx, batch);
            batchIdx++;
        }
    }

    __host_aicore__ static Status CanImplement(Arguments const& args)
    {
        return Status::success;
    }

private:
    FlatQuantNS::FlatQuantShapeInfo shape;
    TBuf<QuePosition::VECCALC> bufQueue;
    AscendC::LocalTensor<bfloat16_t> xTensor;
    AscendC::LocalTensor<int8_t> yTensor;
    AscendC::LocalTensor<uint16_t> emaxTensor;
    AscendC::LocalTensor<int8_t> qscaleTensor;
    AscendC::LocalTensor<uint16_t> deqscaleTensor;
    AscendC::LocalTensor<int8_t> qscaleBlockTensor;

    event_t eventIdVToS;
    event_t eventIdVToMte3;
    event_t eventIdMte3ToV;
    event_t eventIdMte3ToS;

    int64_t AlignM = 0;
    int64_t aivNum = 0;
    int64_t useAivNum = 0;
    int64_t x1Offset = 0;
    int64_t x2Offset = 0;
    int64_t iterBatch_ = 0;
    uint32_t oneRepeatSize = 0;
    uint32_t vfForB16Number = 0;
    uint16_t elementAfterReduce = 0;
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
#endif // CMCT_INCLUDE_EPILOGUE_BLOCK_EPILOGUE_FLAT_QUANT_H
#endif