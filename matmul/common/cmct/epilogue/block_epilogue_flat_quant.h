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

#pragma once
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "fusion/default_fusion_op.h"
#include "../../../flat_quant/tensor_utils.h"
#include "../../../flat_quant/arch35/tensor_utils_v2.h"
#include "../../../flat_quant/arch35/flat_quant_high_v2.h"
namespace Cmct {
namespace Gemm {
namespace Block {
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
    using FlatQuantHelper = FlatQuantNS::FlatQuantHighV2<DataTypeIn>;

    // block shape
    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    TPipe pipe_;

    // input ub tensor and output global tensor
    AscendC::LocalTensor<DataTypeIn> ubLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
    AscendC::GlobalTensor<int8_t> cGlobal_;
    AscendC::GlobalTensor<int8_t> scaleGlobal_;

    // attribute
    ProblemShape problemShape_;

    __aicore__ inline void Init(Params const& params, ProblemShape& problemShape,float dstTypeMax,float invDstTypeMax)
    {
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.outGmAddr));
        scaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.scaleGmAddr));
        problemShape_ = problemShape;

        shape_.M = Get<MNK_M>(problemShape_);
        shape_.N = Get<MNK_N>(problemShape_);
        shape_.K = Get<MNK_B>(problemShape_);
        //接收dstTypeMax_，invDstTypeMax_参数用于typeMax计算
        dstTypeMax_ = dstTypeMax;
        invDstTypeMax_ = invDstTypeMax;

        shape_.Mceil = FlatQuantAlign(shape_.M, CEIL_SIZE);
        shape_.Nceil = FlatQuantNS::VEC_N_LEN;
        alignM_ = FlatQuantCeilDiv(shape_.M * shape_.N, FlatQuantNS::VEC_N_LEN);

        pipe_.InitBuffer(bufQueue_, AscendC::TOTAL_UB_SIZE);
        xTensor_ = bufQueue_.Get<bfloat16_t>();
        yTensor_ = xTensor_[MN_SIZE].template ReinterpretCast<int8_t>();
        eMaxTensor_ = yTensor_[OUT_SIZE].template ReinterpretCast<uint16_t>();
        deQuantScaleTensor_ = eMaxTensor_[EMAX_SIZE];
        scaleTensor_ = deQuantScaleTensor_[EMAX_SIZE].template ReinterpretCast<int8_t>();
        scaleBlockTensor_ = scaleTensor_[EMAX_SIZE];

        eventIdVToMte3_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
        eventIdMte3ToV_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_V));
    }

    __aicore__ inline void Quant(uint64_t batchIdx, uint64_t iterIdx)
    {
        int64_t mnSize = shape_.M * shape_.N;
        uint64_t yOffset = batchIdx * static_cast<uint64_t>(mnSize);
        uint64_t scaleOffset = batchIdx * FlatQuantCeilDiv(mnSize, FlatQuantNS::MXFP_DIVISOR_SIZE) * 2;
        uint32_t totalDataInUB = static_cast<uint32_t>(mnSize);
        uint64_t inputOffset = iterIdx * totalDataInUB;

        ComputeMxQuant(xTensor_, yTensor_, eMaxTensor_, scaleTensor_, deQuantScaleTensor_, totalDataInUB, inputOffset);
        ComputeTransLayout(
            scaleTensor_, scaleBlockTensor_, static_cast<uint16_t>(alignM_), static_cast<uint16_t>(shape_.Nceil));
        AscendC::SetFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
        AscendC::WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3_);

        CopyOutputFromUbToGm(yOffset, yTensor_);
        CopyScaleFromUbToGm(scaleOffset, scaleBlockTensor_);
        AscendC::SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV_);
        AscendC::WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV_);
    }

    __aicore__ inline void CopyOutputFromUbToGm(uint64_t offset, AscendC::LocalTensor<int8_t>& src)
    {
        uint64_t alignedOffset = offset >> 1;
        copy_ubuf_to_gm_align_v2(
            cGlobal_[alignedOffset].GetPhyAddr(), (__ubuf__ void*)src.GetPhyAddr(), 0, 1,
            static_cast<uint32_t>((shape_.M * shape_.N * sizeof(int8_t)) >> 1), 0, 0,
            0); // (dstAddr,srcAddr,SID,blockCount,blockLen,l2Cache, dstGap,srcGap)
    }

    __aicore__ inline void CopyScaleFromUbToGm(uint64_t offset, AscendC::LocalTensor<int8_t>& src)
    {
        uint32_t blockCount = static_cast<uint32_t>(FlatQuantCeilDiv(alignM_ * shape_.Nceil, FlatQuantNS::MXFP_DIVISOR_SIZE));
        copy_ubuf_to_gm_align_v2(
            scaleGlobal_[offset].GetPhyAddr(), (__ubuf__ void*)src.GetPhyAddr(), 0, blockCount, BLOCK_SCALE, 0,
            BLOCK_SCALE, 32); // (dstAddr,srcAddr,SID,blockCount,blockLen,l2Cache, dstGap,srcGap)
    }

    __aicore__ inline void ComputeMxQuant(
        LocalTensor<bfloat16_t>& xTensor, LocalTensor<int8_t>& yTensor, LocalTensor<uint16_t>& eMaxTensor,
        LocalTensor<int8_t>& scaleTensor, LocalTensor<uint16_t>& deQuantScaleTensor, uint32_t totalDataInUB,
        uint64_t inputOffset)
    {
        uint32_t oneRepeatSize = AscendC::GetVecLen() / sizeof(DataTypeIn);
        uint16_t repeatCount = static_cast<uint16_t>(FlatQuantCeilDiv(totalDataInUB, oneRepeatSize * 2));
        uint16_t scaleNum = static_cast<uint16_t>(FlatQuantCeilDiv(totalDataInUB, FlatQuantNS::GROUP_SIZE));
        uint16_t repeatScaleCount = static_cast<uint16_t>(FlatQuantCeilDiv(scaleNum, oneRepeatSize));
        uint16_t repeatScaleHalfCount = static_cast<uint16_t>(FlatQuantCeilDiv(scaleNum, oneRepeatSize / 2));

        __ubuf__ bfloat16_t* xAddr = (__ubuf__ bfloat16_t*)xTensor.GetPhyAddr() + inputOffset;
        __ubuf__ uint16_t* maxExpAddr = (__ubuf__ uint16_t*)eMaxTensor.GetPhyAddr();

        if (dstTypeMax_ >= SIX_FLOAT && dstTypeMax_ <= TWELVE_FLOAT) {
            AscendC::VF_CALL<FlatQuantHelper::ExpMaxVfcuBLAS>(maxExpAddr, xAddr, totalDataInUB, repeatCount, oneRepeatSize);
        } else {
            AscendC::VF_CALL<FlatQuantHelper::ExpMaxVf>(maxExpAddr, xAddr, totalDataInUB, repeatCount, oneRepeatSize);
        }

        __ubuf__ uint16_t* deScaleAddr = (__ubuf__ uint16_t*)deQuantScaleTensor.GetPhyAddr();
        __ubuf__ uint16_t* scaleAddr = (__ubuf__ uint16_t*)scaleTensor.GetPhyAddr();

        if (dstTypeMax_ == ZERO_FLOAT) {
            AscendC::VF_CALL<FlatQuantHelper::ScaleVf>(scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleCount);
        } else if (dstTypeMax_ == SIX_FLOAT || dstTypeMax_ == SEVEN_FLOAT) {
            uint16_t addValueBit = (dstTypeMax_ == SIX_FLOAT) ? ADD_VALUE_FOR_BF16_MAN1 : ADD_VALUE_FOR_BF16_MAN2;
            AscendC::VF_CALL<FlatQuantHelper::ScaleVfDynamic>(scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleCount, addValueBit);
        } else {
            AscendC::VF_CALL<FlatQuantHelper::ScaleVfcuBLAS>(scaleAddr, deScaleAddr, maxExpAddr, scaleNum, repeatScaleHalfCount, invDstTypeMax_);
        }

        __ubuf__ int8_t* yAddr = (__ubuf__ int8_t*)yTensor.GetPhyAddr();
        AscendC::VF_CALL<FlatQuantHelper::QuantVf>(yAddr, xAddr, deScaleAddr, totalDataInUB, repeatCount);
    }

    __aicore__ inline void ComputeTransLayout(
        LocalTensor<int8_t>& scaleTensor, LocalTensor<int8_t>& scaleBlockTensor, uint16_t M, uint16_t N)
    {
        uint16_t scaleBlockN = FlatQuantCeilDiv(N, FlatQuantNS::MXFP_DIVISOR_SIZE) * 2;

        __ubuf__ int8_t* qscaleAddr = (__ubuf__ int8_t*)scaleTensor.GetPhyAddr();
        __ubuf__ int8_t* qscaleBlkAddr = (__ubuf__ int8_t*)scaleBlockTensor.GetPhyAddr();
        AscendC::VF_CALL<FlatQuantHelper::TransLayoutVf>(qscaleAddr, qscaleBlkAddr, M, scaleBlockN);
    }

    __aicore__ inline auto GetTensor()
    {
        return ubLocal_;
    }
    __aicore__ inline void operator()(uint64_t startBatchIdx, uint64_t iterBatch)
    {
        for (uint64_t iter = 0; iter < iterBatch; ++iter) {
            Quant(startBatchIdx + iter, iter);
        }
    }
    template <typename T1, typename T2>
    __aicore__ inline auto FlatQuantCeilDiv(T1 a, T2 b) -> decltype(a + b)
    {
        if (b == 0) {
            return 0;
        }
        return (a + b - 1) / b;
    }
    template <typename T1, typename T2>
    __aicore__ inline auto FlatQuantAlign(T1 a, T2 b) -> decltype(a + b)
    {
        if (b == 0) {
            return 0;
        }
        return ((a + b - 1) / b) * b;
    }

    __host_aicore__ static Status CanImplement(Arguments const& args)
    {
        return Status::success;
    }

private:
    FlatQuantNS::FlatQuantShapeInfo shape_;
    TBuf<QuePosition::VECCALC> bufQueue_;
    AscendC::LocalTensor<bfloat16_t> xTensor_;
    AscendC::LocalTensor<int8_t> yTensor_;
    AscendC::LocalTensor<uint16_t> eMaxTensor_;
    AscendC::LocalTensor<int8_t> scaleTensor_;
    AscendC::LocalTensor<uint16_t> deQuantScaleTensor_;
    AscendC::LocalTensor<int8_t> scaleBlockTensor_;

    event_t eventIdVToMte3_;
    event_t eventIdMte3ToV_;

    int64_t alignM_ = 0;
    float dstTypeMax_ = 0.0f;
    float invDstTypeMax_ = 0.0f;

    static constexpr int32_t CEIL_SIZE = 16;
    static constexpr int32_t MN_SIZE = 64 * 1024;
    static constexpr int32_t OUT_SIZE = 32 * 1024;
    static constexpr int32_t EMAX_SIZE = 2 * 1024;
    static constexpr uint16_t BLOCK_SCALE = 2;

    static constexpr float ZERO_FLOAT = 0.0f;
    static constexpr float SIX_FLOAT = 6.0f;
    static constexpr float SEVEN_FLOAT = 7.0f;
    static constexpr float TWELVE_FLOAT = 12.0f;
    static constexpr uint16_t ADD_VALUE_FOR_BF16_MAN1 = 0x003f;
    static constexpr uint16_t ADD_VALUE_FOR_BF16_MAN2 = 0x001f;
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
#endif // CMCT_INCLUDE_EPILOGUE_BLOCK_EPILOGUE_FLAT_QUANT_H