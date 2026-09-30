/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_epilogue_pertile_4_ub_bank_9201.h
 * \brief DAV_9201/9202(960DT/960PR) 专用 perblock(pertile) epilogue：
 *        9201 的 UB 为 4-bank 交错布局且 AIV:AIC 为 1:1，累加/搬出按 4-bank stride 组织，
 *        单 AIV 承接完整 baseM（与 DAV_3510 的 BlockEpiloguePertile 双子块切分不同）。
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../utils/common_utils.h"
#include "../utils/layout_utils.h"
#include "../utils/quant_batch_matmul_constant.h"
#include "../utils/tensor_utils.h"
#include "block_epilogue_pertile.h"

namespace Cmct {
namespace Gemm {
namespace Block {

using namespace Cmct::Gemm::QuantBatchMatmul;

namespace {
// 与 common/inc/op_kernel/platform.h 的 platform::GetVRegSize 语义保持一致；
// cmct 公共头不依赖算子侧 include 路径，此处内联实现。
__aicore__ inline uint32_t GetVRegSizeLocal()
{
#if __CCE_AICORE__ == 310
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}
} // namespace

struct PerBlockUBParam9201 {
    bool CopyOutWithSplitN = false;
    uint16_t ndNum;
    uint64_t singleM;
    uint64_t singleN;
    uint64_t validM;
    uint32_t validN;
    uint64_t offsetScaleM;
    uint64_t offsetScaleN;
    uint64_t offsetY;
};

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
class BlockEpiloguePerTile4UbBank9201 {
public:
    __aicore__ inline BlockEpiloguePerTile4UbBank9201()
    {
        if ASCEND_IS_AIV {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        }
    }

    __aicore__ inline ~BlockEpiloguePerTile4UbBank9201()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
    }

    struct Arguments {
        GM_ADDR outGmAddr{nullptr};
        GM_ADDR x2ScaleGmAddr{nullptr};
        GM_ADDR x1ScaleGmAddr{nullptr};
        GM_ADDR biasGmAddr{nullptr};
        uint32_t baseM;
        uint32_t baseN;
        uint32_t baseK;
        uint32_t groupSizeM = 1U;
        uint32_t groupSizeN = 128U;
        uint32_t groupSizeK = 128U;
        uint32_t isBias = 0;
        Arguments() = default;
    };

    // params
    using Params = Arguments;

    using YType = DataTypeOut_;
    using CType = DataTypeIn_;
    using BiasType = DataTypeBias_;
    using X2ScaleType = DataTypeX2Scale_;
    using X1ScaleType = DataTypeX1Scale_;
    using LayoutX1Scale = LayoutX1Scale_;
    using LayoutX2Scale = LayoutX2Scale_;

    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>; // m,n,k
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;

    static constexpr bool transA = TagToTrans<LayoutX1Scale>::value;
    static constexpr bool transB = TagToTrans<LayoutX2Scale>::value;

public:
    __aicore__ inline void Init(const Params* params);
    __aicore__ inline void operator()(const TupleShape& actualSingleShape, const BlockCoord& blockCoord);
    __aicore__ inline void UpdateGlobalAddr(const BlockCoord& baseOffset);
    __aicore__ inline void UpdateParamsForNextProblem(const TupleShape& problemShape);
    __aicore__ inline auto GetL0c2UbPingTensor();
    __aicore__ inline auto GetL0c2UbPongTensor();

private:
    __aicore__ inline void ProcessAivSingleKPerTile(int64_t x1ScaleOffset,
                                                    __gm__ X2ScaleType* x2ScaleAddr);

    __aicore__ inline void ProcessAivSingleKPerBlock(int64_t x1ScaleOffset,
                                                     __gm__ X2ScaleType* x2ScaleAddr);
    template <class T>
    __aicore__ inline __ubuf__ T* CopyInX1Scale(uint64_t srcOffset, uint64_t m, uint64_t k);
    template <class T>
    __aicore__ inline T CopyInX1ScalePerblock(__gm__ T* src, uint64_t offset);
    template <class T>
    __aicore__ inline T CopyInX2Scale(__gm__ T* src, uint64_t offset);
    template <class T>
    __aicore__ inline __ubuf__ T* GetX1ScaleUbAddrPerGroup(int64_t x1ScaleOffset, uint64_t kOffset, uint64_t kElem);
    template <bool isFirstKLoop, uint32_t ndNum>
    __aicore__ inline void AivPerTensor(__ubuf__ CType *accCur, __ubuf__ CType *accIntial,
                                        __ubuf__ CType *l0cOut, float scaleScalar, uint16_t mSize, uint16_t nSize,
                                        uint32_t nSrcUbAligned);
    template <bool isFirstKLoop, uint32_t ndNum>
    __aicore__ inline void AivPerTensor(__ubuf__ CType *accRes, __ubuf__ CType *accIntial,
                                        __ubuf__ CType *l0cOut, __ubuf__ X1ScaleType *x1scale, X2ScaleType x2scale,
                                        uint16_t mSize, uint16_t nSize, uint32_t nSrcUbAligned, uint64_t kSize,
                                        uint64_t x1ScaleKIdxInCache);
    __aicore__ inline void AivPostProcess(const AscendC::LocalTensor<CType>& mmAddUb);
    __aicore__ inline void CopyB32Out(const AscendC::LocalTensor<CType> &mmAddUb);
    template <uint32_t ndNum>
    __aicore__ inline void CastToB16AndCopyOut(const AscendC::LocalTensor<CType> &mmAddUb);
    __aicore__ inline void CopyOut(const AscendC::LocalTensor<YType>& ubRes, uint16_t blkCount,
                                   uint32_t blkLen, uint32_t srcStride, uint32_t dstStride, uint64_t yOffset);
    __aicore__ inline void UpdatePerBlockUBValidMN();
    __aicore__ inline void UpdatePerBlockUBParam();
    __aicore__ inline void WaitForCube(uint16_t crossPingPongID)
    {
        AscendC::CrossCoreWaitFlag<QBMM_AIC_SYNC_AIV_MODE, PIPE_V>(QBMM_AIV_SYNC_AIC_FLAG + crossPingPongID);
    }
    __aicore__ inline void NotifyCube(uint16_t crossPingPongID)
    {
        AscendC::CrossCoreSetFlag<QBMM_AIC_SYNC_AIV_MODE, PIPE_V>(QBMM_AIV_SYNC_AIC_FLAG + crossPingPongID);
    }
    __aicore__ inline void NotifyV2Mte3(uint16_t id)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIdV2Mte3[id]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIdV2Mte3[id]);
    }

    AscendC::GlobalTensor<YType> cGlobal_;
    AscendC::GlobalTensor<X1ScaleType> x1ScaleGlobal_;
    __gm__ X1ScaleType* x1ScaleGlobalPerblock_;
    __gm__ X2ScaleType* x2ScaleGlobal_;
    AscendC::LocalTensor<CType> mmResPing_;
    AscendC::LocalTensor<CType> mmResPong_;
    AscendC::LocalTensor<YType> ubResPing_;
    AscendC::LocalTensor<YType> ubResPong_;
    AscendC::LocalTensor<CType> mmAddUbPing_;
    AscendC::LocalTensor<CType> mmAddUbPong_;
    AscendC::LocalTensor<X1ScaleType> x1ScaleUbPing_;
    AscendC::LocalTensor<X1ScaleType> x1ScaleUbPong_;

private:
    const Params* params_;
    PerBlockUBParam9201 ubParams_;
    TupleShape problemShape_{};
    TupleShape actualSingleShape_{};
    BlockCoord baseOffset_{0, 0, 0, 0};
    BlockCoord blockCoord_{0, 0, 0, 0};

    uint64_t scaleM_ = 0;
    uint64_t scaleN_ = 0;
    uint64_t scaleK_ = 0;
    uint32_t subBlockIdx_;
    uint16_t crossPingPongID_ = 0;
    uint16_t x1ScalePingPongID_ = 0;
    uint64_t kCopySizeX1Scale_ = 0;
    bool isPertile_ = false;
    uint64_t fp32NumPerVfLen_ = GetVRegSizeLocal() / sizeof(CType);

    event_t eventIdV2Mte2[2] = {EVENT_ID0, EVENT_ID1};
    event_t eventIdV2Mte3[2] = {EVENT_ID0, EVENT_ID1};
    event_t eventIdMTE32V_ = EVENT_ID0;
};

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::Init(const Params* params)
{
    if ASCEND_IS_AIC {
        return;
    }

    params_ = params;
    subBlockIdx_ = AscendC::GetSubBlockIdx();
    (void)GetL0c2UbPingTensor();
    (void)GetL0c2UbPongTensor();
    uint32_t elems = params_->baseM * params_->baseN;
    mmAddUbPing_ = AscendC::LocalTensor<CType>(AscendC::TPosition::VECCALC, UB_BANK2_START_ADRR,
                                               elems * UB_SUB_BANK_NUM - UB_BANK2_START_ADRR / sizeof(CType));
    mmAddUbPong_ = AscendC::LocalTensor<CType>(AscendC::TPosition::VECCALC, UB_BANK1_START_ADRR,
                                               elems * UB_SUB_BANK_NUM - UB_BANK1_START_ADRR / sizeof(CType));

    kCopySizeX1Scale_ = 64;  // 64: 9201 UB 较大，一次搬64个基本块对应的x1scale 的数据量
    uint32_t afterAddOffset = elems * 4 * sizeof(CType) + UB_BANK3_START_ADRR; // 4: UB bank 数
    if constexpr (!AscendC::IsSameType<CType, YType>::value) {
        ubResPing_ = AscendC::LocalTensor<YType>(AscendC::TPosition::VECCALC, afterAddOffset, elems);
        ubResPong_ = ubResPing_[elems / QBMM_BUFFER_NUM];
    }

    isPertile_ = params_->groupSizeM == 1;
    if (isPertile_) {
        uint32_t x1ScaleElems = params_->baseM * kCopySizeX1Scale_;
        uint32_t x1ScaleUbOffset =
            (AscendC::IsSameType<CType, YType>::value) ? afterAddOffset : afterAddOffset + elems * sizeof(YType);
        x1ScaleUbPing_ = AscendC::LocalTensor<X1ScaleType>(AscendC::TPosition::VECCALC, x1ScaleUbOffset, x1ScaleElems);
        x1ScaleUbPong_ = AscendC::LocalTensor<X1ScaleType>(
            AscendC::TPosition::VECCALC, x1ScaleUbOffset + x1ScaleElems * sizeof(X1ScaleType), x1ScaleElems);
    }
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline auto BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::GetL0c2UbPingTensor()
{
    uint32_t elems = params_->baseM * params_->baseN;
    mmResPing_ = AscendC::LocalTensor<CType>(AscendC::TPosition::VECCALC, 0, elems * UB_SUB_BANK_NUM);
    return mmResPing_;
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline auto BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::GetL0c2UbPongTensor()
{
    uint32_t elems = params_->baseM * params_->baseN;
    mmResPong_ = AscendC::LocalTensor<CType>(AscendC::TPosition::VECCALC, UB_BANK3_START_ADRR,
                                             elems * UB_SUB_BANK_NUM - UB_BANK3_START_ADRR / sizeof(CType)); // 64 stride for fp32 DB
    return mmResPong_;
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void
BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::UpdateParamsForNextProblem(const TupleShape& problemShape)
{
    problemShape_ = problemShape;

    scaleM_ = Cmct::Gemm::CeilDiv(Get<MNK_M>(problemShape_), params_->groupSizeM);
    scaleN_ = Cmct::Gemm::CeilDiv(Get<MNK_N>(problemShape_), params_->groupSizeN);
    scaleK_ = Cmct::Gemm::CeilDiv(Get<MNK_K>(problemShape_), params_->groupSizeK);
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void
BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::UpdateGlobalAddr(const BlockCoord& baseOffset)
{
    if ASCEND_IS_AIV {
        x1ScaleGlobal_.SetGlobalBuffer((__gm__ X1ScaleType*)params_->x1ScaleGmAddr + Get<X1SCALE_IDX>(baseOffset));
        x1ScaleGlobalPerblock_ = (__gm__ X1ScaleType*)params_->x1ScaleGmAddr + Get<X1SCALE_IDX>(baseOffset);
        x2ScaleGlobal_ = (__gm__ X2ScaleType*)params_->x2ScaleGmAddr + Get<X2SCALE_IDX>(baseOffset);
        cGlobal_.SetGlobalBuffer((__gm__ YType*)params_->outGmAddr + Get<Y_IDX>(baseOffset));
    }
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
template <class T>
__aicore__ inline __ubuf__ T*
BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::CopyInX1Scale(uint64_t srcOffset, uint64_t m, uint64_t k)
{
    AscendC::DataCopyExtParams x1ScaleGm2UbParams;
    AscendC::DataCopyPadExtParams<X1ScaleType> padParams;
    if constexpr (transA) {
        x1ScaleGm2UbParams.blockCount = k;
        x1ScaleGm2UbParams.blockLen = m * sizeof(T);
        x1ScaleGm2UbParams.srcStride = (scaleM_ - m) * sizeof(T);
    } else {
        x1ScaleGm2UbParams.blockCount = m;
        x1ScaleGm2UbParams.blockLen = k * sizeof(T);
        x1ScaleGm2UbParams.srcStride = (scaleK_ - k) * sizeof(T);
    }
    auto x1ScaleUb = x1ScalePingPongID_ == 0 ? &x1ScaleUbPing_ : &x1ScaleUbPong_;
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(x1ScalePingPongID_);
    AscendC::DataCopyPad(*x1ScaleUb, x1ScaleGlobal_[srcOffset], x1ScaleGm2UbParams, padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(x1ScalePingPongID_);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(x1ScalePingPongID_);
    return reinterpret_cast<__ubuf__ T*>(x1ScaleUb->GetPhyAddr());
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
template <class T>
__aicore__ inline T BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::CopyInX1ScalePerblock(__gm__ T* src,
                                                                                                                  uint64_t offset)
{
    if constexpr (transA) {
        return src[offset * scaleM_];
    } else {
        return src[offset];
    }
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
template <class T>
__aicore__ inline T BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::CopyInX2Scale(__gm__ T* src,
                                                                                                          uint64_t offset)
{
    if constexpr (transB) {
        return src[offset];
    } else {
        return src[offset * scaleN_];
    }
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::UpdatePerBlockUBValidMN()
{
    int64_t actualN = Get<MNK_N>(actualSingleShape_);
    ubParams_.validM = ubParams_.singleM;
    ubParams_.validN = Min(ubParams_.singleN, static_cast<uint64_t>(actualN));
    ubParams_.ndNum = CeilDiv(ubParams_.validN, fp32NumPerVfLen_);
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::UpdatePerBlockUBParam()
{
    ubParams_.singleN = Align(Get<MNK_N>(actualSingleShape_), static_cast<uint64_t>(AscendC::BLOCK_CUBE));
    ubParams_.singleM = CeilDiv(Get<MNK_M>(actualSingleShape_), AscendC::GetTaskRation());
    UpdatePerBlockUBValidMN();
    ubParams_.offsetY = Get<Y_IDX>(blockCoord_);
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void
BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::operator()(const TupleShape& actualSingleShape,
                                                                                       const BlockCoord& blockCoord)
{
    actualSingleShape_ = actualSingleShape;
    blockCoord_ = blockCoord;
    UpdatePerBlockUBParam();
    int64_t x1ScaleOffset = Get<X1SCALE_IDX>(blockCoord_);
    int64_t x2ScaleOffset = Get<X2SCALE_IDX>(blockCoord_);
    __gm__ X2ScaleType* x2ScaleAddr = x2ScaleGlobal_ + x2ScaleOffset;
    if (isPertile_) {
        ProcessAivSingleKPerTile(x1ScaleOffset, x2ScaleAddr);
    } else {
        ProcessAivSingleKPerBlock(x1ScaleOffset, x2ScaleAddr);
    }
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
template <class T>
__aicore__ inline __ubuf__ T*
BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::GetX1ScaleUbAddrPerGroup(int64_t x1ScaleOffset,
                                                                                                uint64_t kOffset, uint64_t kElem)
{
    uint64_t scaleX1GmOffset;
    if constexpr (transA) {
        scaleX1GmOffset = x1ScaleOffset + kOffset * scaleM_;
    } else {
        scaleX1GmOffset = x1ScaleOffset + kOffset;
    }
    return CopyInX1Scale<X1ScaleType>(scaleX1GmOffset, ubParams_.validM, kElem);
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::ProcessAivSingleKPerTile(
    int64_t x1ScaleOffset, __gm__ X2ScaleType* x2ScaleAddr)
{
    const uint16_t x1ScaleKElem = Min(kCopySizeX1Scale_, scaleK_);
    uint64_t kElem;
    __ubuf__ X1ScaleType* x1ScaleUbAddr;
    X2ScaleType x2Scale;
    for (uint64_t kb = 0, kOffset = 0; kb < Get<MNK_K>(problemShape_); kb += params_->baseK, kOffset++) {
        x2Scale = CopyInX2Scale<X2ScaleType>(x2ScaleAddr, kOffset);
        uint64_t x1ScaleKRem = kOffset % x1ScaleKElem;
        if (x1ScaleKRem == 0) {
            kElem = Min(static_cast<uint64_t>(x1ScaleKElem), scaleK_ - kOffset);
            x1ScaleUbAddr = GetX1ScaleUbAddrPerGroup<X1ScaleType>(x1ScaleOffset, kOffset, kElem);
        }
        WaitForCube(crossPingPongID_);
        uint64_t mmAccUBInitialAdrr = crossPingPongID_ == 0 ? reinterpret_cast<uint64_t>(mmAddUbPong_.GetPhyAddr()) :
                                                              reinterpret_cast<uint64_t>(mmAddUbPing_.GetPhyAddr());
        uint64_t mmAccUBCurResAdrr = crossPingPongID_ == 0 ? reinterpret_cast<uint64_t>(mmAddUbPing_.GetPhyAddr()) :
                                                             reinterpret_cast<uint64_t>(mmAddUbPong_.GetPhyAddr());
        uint64_t mmUbInputAddr = crossPingPongID_ == 0 ? reinterpret_cast<uint64_t>(mmResPing_.GetPhyAddr()) :
                                                         reinterpret_cast<uint64_t>(mmResPong_.GetPhyAddr());
        if (kb == 0) {
            if (ubParams_.ndNum == 1) {
                AivPerTensor<true, 1U>((__ubuf__ CType *)mmAccUBCurResAdrr, (__ubuf__ CType *)mmAccUBInitialAdrr,
                                       (__ubuf__ CType *)mmUbInputAddr, (__ubuf__ X1ScaleType *)x1ScaleUbAddr, x2Scale,
                                       ubParams_.validM, ubParams_.validN, ubParams_.singleN, kElem,
                                       x1ScaleKRem);
            } else {
                AivPerTensor<true, 2U>((__ubuf__ CType *)mmAccUBCurResAdrr, (__ubuf__ CType *)mmAccUBInitialAdrr,
                                       (__ubuf__ CType *)mmUbInputAddr, (__ubuf__ X1ScaleType *)x1ScaleUbAddr, x2Scale,
                                       ubParams_.validM, ubParams_.validN, ubParams_.singleN, kElem,
                                       x1ScaleKRem);
            }
        } else {
            if (ubParams_.ndNum == 1) {
                AivPerTensor<false, 1U>((__ubuf__ CType *)mmAccUBCurResAdrr, (__ubuf__ CType *)mmAccUBInitialAdrr,
                                        (__ubuf__ CType *)mmUbInputAddr, (__ubuf__ X1ScaleType *)x1ScaleUbAddr, x2Scale,
                                        ubParams_.validM, ubParams_.validN, ubParams_.singleN, kElem,
                                        x1ScaleKRem);
            } else {
                AivPerTensor<false, 2U>((__ubuf__ CType *)mmAccUBCurResAdrr, (__ubuf__ CType *)mmAccUBInitialAdrr,
                                        (__ubuf__ CType *)mmUbInputAddr, (__ubuf__ X1ScaleType *)x1ScaleUbAddr, x2Scale,
                                        ubParams_.validM, ubParams_.validN, ubParams_.singleN, kElem,
                                        x1ScaleKRem);
            }
        }
        if (x1ScaleKRem == x1ScaleKElem - 1 || kOffset == scaleK_ - 1) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(x1ScalePingPongID_);
            x1ScalePingPongID_ = (x1ScalePingPongID_ + 1) & 1;
        }
        NotifyCube(crossPingPongID_);
        crossPingPongID_ = (crossPingPongID_ + 1) & 1;
    }
    AivPostProcess(crossPingPongID_ == 0 ? mmAddUbPong_ : mmAddUbPing_);
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::ProcessAivSingleKPerBlock(
    int64_t x1ScaleOffset, __gm__ X2ScaleType* x2ScaleAddr)
{
    auto x1ScaleAddr = x1ScaleGlobalPerblock_ + x1ScaleOffset;
    X2ScaleType x2Scale;
    for (uint64_t kb = 0, kOffset = 0; kb < Get<MNK_K>(problemShape_); kb += params_->baseK, kOffset++) {
        x2Scale = CopyInX2Scale<X2ScaleType>(x2ScaleAddr, kOffset);
        X1ScaleType x1Scale = CopyInX1ScalePerblock(x1ScaleAddr, kOffset);
        X1ScaleType scaleMul = x1Scale * x2Scale;
        WaitForCube(crossPingPongID_);
        uint64_t mmAccUBInitialAdrr = crossPingPongID_ == 0 ? reinterpret_cast<uint64_t>(mmAddUbPong_.GetPhyAddr()) :
                                                              reinterpret_cast<uint64_t>(mmAddUbPing_.GetPhyAddr());
        uint64_t mmAccUBCurResAdrr = crossPingPongID_ == 0 ? reinterpret_cast<uint64_t>(mmAddUbPing_.GetPhyAddr()) :
                                                             reinterpret_cast<uint64_t>(mmAddUbPong_.GetPhyAddr());
        uint64_t mmUbInputAddr = crossPingPongID_ == 0 ? reinterpret_cast<uint64_t>(mmResPing_.GetPhyAddr()) :
                                                         reinterpret_cast<uint64_t>(mmResPong_.GetPhyAddr());
        AscendC::PipeBarrier<PIPE_V>();

        if (kb == 0) {
            if (ubParams_.ndNum == 1) {
                AivPerTensor<true, 1U>((__ubuf__ CType *)mmAccUBCurResAdrr, (__ubuf__ CType *)mmAccUBInitialAdrr,
                                       (__ubuf__ CType *)mmUbInputAddr, scaleMul, ubParams_.validM,
                                       ubParams_.validN, ubParams_.singleN);
            } else {
                AivPerTensor<true, 2U>((__ubuf__ CType *)mmAccUBCurResAdrr, (__ubuf__ CType *)mmAccUBInitialAdrr,
                                       (__ubuf__ CType *)mmUbInputAddr, scaleMul, ubParams_.validM,
                                       ubParams_.validN, ubParams_.singleN);
            }
        } else {
            if (ubParams_.ndNum == 1) {
                AivPerTensor<false, 1U>((__ubuf__ CType *)mmAccUBCurResAdrr, (__ubuf__ CType *)mmAccUBInitialAdrr,
                                        (__ubuf__ CType *)mmUbInputAddr, scaleMul, ubParams_.validM,
                                        ubParams_.validN, ubParams_.singleN);
            } else {
                AivPerTensor<false, 2U>((__ubuf__ CType *)mmAccUBCurResAdrr, (__ubuf__ CType *)mmAccUBInitialAdrr,
                                        (__ubuf__ CType *)mmUbInputAddr, scaleMul, ubParams_.validM,
                                        ubParams_.validN, ubParams_.singleN);
            }
        }
        NotifyCube(crossPingPongID_);
        crossPingPongID_ = (crossPingPongID_ + 1) & 1;
    }
    AivPostProcess(crossPingPongID_ == 0 ? mmAddUbPong_ : mmAddUbPing_);
}


QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
template <bool isFirstKLoop, uint32_t ndNum>
__aicore__ inline void BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::AivPerTensor(
    __ubuf__ CType *accCur, __ubuf__ CType *accIntial, __ubuf__ CType *l0cOut,
    float scaleScalar, uint16_t mSize, uint16_t nSize, uint32_t nSrcUbAligned)
{
    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg maskN = AscendC::Reg::CreateMask<CType, AscendC::Reg::MaskPattern::ALL>();
        uint32_t floatStride = UB_FOUR_BANK_STRIDE / sizeof(CType);

        // for m 循环内部的for n循环被展开，最多执行两次，这基于假设：tiling设置时，baseN最大为128.
        for (uint16_t mIdx = 0; mIdx < mSize; mIdx++) {
            AscendC::Reg::RegTensor<CType> l0cOutReg;
            AscendC::Reg::RegTensor<CType> accReg;

            // 从UB 读取数据的stride, 1KB
            AscendC::Reg::AddrReg mmResAddrReg = AscendC::Reg::CreateAddrReg<float>(mIdx, floatStride);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(l0cOutReg, l0cOut, mmResAddrReg);
            AscendC::Reg::Muls(accReg, l0cOutReg, scaleScalar, maskN);

            // 2:将结果写到UB的stride为2KB, CreateAddrReg<float>(mIdx, floatStride) 表示1KB
            AscendC::Reg::AddrReg accResAddrReg = AscendC::Reg::CreateAddrReg<float>(mIdx, floatStride * 2);
            if constexpr (isFirstKLoop) {
                AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(accCur, accReg,
                                                                                        accResAddrReg, maskN);
            } else {
                AscendC::Reg::RegTensor<CType> accInitReg;
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(accInitReg, accIntial, accResAddrReg);
                AscendC::Reg::Add(accReg, accInitReg, accReg, maskN);
                AscendC::Reg::StoreAlign<CType, AscendC::Reg::StoreDist::DIST_NORM_B32>(
                    accCur, accReg, accResAddrReg, maskN);
            }

            if constexpr (ndNum == 1) {
                continue;
            }

            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(l0cOutReg, l0cOut + mSize * floatStride,
                                                                              mmResAddrReg);
            AscendC::Reg::Muls(accReg, l0cOutReg, scaleScalar, maskN);
            if constexpr (isFirstKLoop) {
                AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(accCur + floatStride, accReg,
                                                                                        accResAddrReg, maskN);
            } else {
                AscendC::Reg::RegTensor<CType> accInitReg;
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(accInitReg,
                                                                                  accIntial + floatStride, accResAddrReg);
                AscendC::Reg::Add(accReg, accInitReg, accReg, maskN);
                AscendC::Reg::StoreAlign<CType, AscendC::Reg::StoreDist::DIST_NORM_B32>(
                    accCur + floatStride, accReg, accResAddrReg, maskN);
            }
        }
    }
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
template <bool isFirstKLoop, uint32_t ndNum>
__aicore__ inline void BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::AivPerTensor(
    __ubuf__ CType *accRes, __ubuf__ CType *accIntial, __ubuf__ CType *l0cOut, __ubuf__ X1ScaleType *x1scale,
    X2ScaleType x2scale, uint16_t mSize, uint16_t nSize, uint32_t nSrcUbAligned, uint64_t kSize,
    uint64_t x1ScaleKIdxInCache)
{
    uint16_t alignX1scaleM = CeilAlign(mSize, UB_ALIGN_SIZE / sizeof(X1ScaleType));
    uint16_t alignX1scaleK = CeilAlign(kSize, UB_ALIGN_SIZE / sizeof(X1ScaleType));

    uint32_t floatStride = UB_FOUR_BANK_STRIDE / sizeof(CType);
    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg maskN = AscendC::Reg::CreateMask<CType, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t mIdx = 0; mIdx < mSize; mIdx++) {
            AscendC::Reg::RegTensor<X1ScaleType> x1scaleReg, muledScaleReg;
            // 更新x1Scale
            if constexpr (transA) {
                AscendC::Reg::DataCopy<X1ScaleType, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                    x1scaleReg, x1scale + alignX1scaleM * x1ScaleKIdxInCache + mIdx);
            } else {
                AscendC::Reg::DataCopy<X1ScaleType, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                    x1scaleReg, x1scale + alignX1scaleK * mIdx + x1ScaleKIdxInCache);
            }
            AscendC::Reg::Muls(muledScaleReg, x1scaleReg, x2scale, maskN);

            AscendC::Reg::RegTensor<CType> l0cOutReg;
            AscendC::Reg::RegTensor<CType> accReg;

            // 加载从l0c 搬入UB 的数据到 RegTensor， 搬运的数据长度为VL， vector core一次可处理的数据长度，即256B；
            AscendC::Reg::AddrReg mmResAddrReg = AscendC::Reg::CreateAddrReg<float>(mIdx, floatStride);
            AscendC::Reg::AddrReg accResAddeReg = AscendC::Reg::CreateAddrReg<float>(mIdx, floatStride * 2);  // 每次间隔2KB

            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(l0cOutReg, l0cOut, mmResAddrReg);

            if constexpr (isFirstKLoop) {
                AscendC::Reg::Mul(accReg, l0cOutReg, muledScaleReg, maskN);
                AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(accRes, accReg, accResAddeReg,
                                                                                        maskN);
            } else {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(accReg, accIntial, accResAddeReg);
                AscendC::Reg::MulAddDst(accReg, l0cOutReg, muledScaleReg, maskN);
                AscendC::Reg::StoreAlign<CType, AscendC::Reg::StoreDist::DIST_NORM_B32>(
                    accRes, accReg, accResAddeReg, maskN);
            }

            if constexpr (ndNum == 1) {
                continue;
            }

            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(l0cOutReg, l0cOut + mSize * floatStride,
                                                                             mmResAddrReg);
            if constexpr (isFirstKLoop) {
                AscendC::Reg::Mul(accReg, l0cOutReg, muledScaleReg, maskN);
                AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(accRes + floatStride, accReg,
                                                                                        accResAddeReg, maskN);
            } else {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(accReg,
                                                                                 accIntial + floatStride, accResAddeReg);
                AscendC::Reg::MulAddDst(accReg, l0cOutReg, muledScaleReg, maskN);
                AscendC::Reg::StoreAlign<CType, AscendC::Reg::StoreDist::DIST_NORM_B32>(
                    accRes + floatStride, accReg, accResAddeReg, maskN);
            }
        }
    }
}


QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void
BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::AivPostProcess(const AscendC::LocalTensor<CType>& mmAddUb)
{
    if (ubParams_.validM == 0 || ubParams_.validN == 0) {
        return;
    }
    if constexpr (AscendC::IsSameType<YType, CType>::value) {
        NotifyV2Mte3(0);
        CopyB32Out(mmAddUb);
    } else {
        if (ubParams_.ndNum == 1) {
            CastToB16AndCopyOut<1>(mmAddUb);
        } else {
            CastToB16AndCopyOut<2>(mmAddUb); // 2: 每行若超64元素需要两次vf cast
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventIdMTE32V_);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventIdMTE32V_);
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
template <uint32_t ndNum>
__aicore__ inline void BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::CastToB16AndCopyOut(
    const AscendC::LocalTensor<CType> &mmAddUb)
{
    AscendC::PipeBarrier<PIPE_V>();
    uint32_t b16NumPerVf = GetVRegSizeLocal() / sizeof(YType);  // 128;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> accRegTensor;
        AscendC::Reg::RegTensor<YType> castRegTensor;
        AscendC::Reg::MaskReg castMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        static constexpr AscendC::Reg::CastTrait castTrait = {AscendC::Reg::RegLayout::ZERO,
                                                              AscendC::Reg::SatMode::NO_SAT,
                                                              AscendC::Reg::MaskMergeMode::ZEROING,
                                                              AscendC::Reg::RoundMode::CAST_RINT};
        uint32_t floatStride = 512;       // 512: m1_0 和m2_0 之间相差2KB，即512个float32元素
        uint32_t writeStride = 128;  // 128: 相邻两行的写出地址相差128 个YType元素
        uint64_t mmAddUbAddr = reinterpret_cast<uint64_t>(mmAddUb.GetPhyAddr());
        uint64_t castResAddr = reinterpret_cast<uint64_t>(ubResPing_.GetPhyAddr());
        uint16_t mSize = static_cast<uint16_t>(ubParams_.validM);

        for (uint16_t mIdx = 0; mIdx < mSize; mIdx++) {
            uint32_t bf16Num = GetVRegSizeLocal() / sizeof(YType);
            AscendC::Reg::MaskReg datacopyToUbMask = AscendC::Reg::UpdateMask<YType>(bf16Num);

            AscendC::Reg::AddrReg addReg = AscendC::Reg::CreateAddrReg<float>(mIdx, floatStride);
            AscendC::Reg::AddrReg writeReg = AscendC::Reg::CreateAddrReg<YType>(mIdx, writeStride);

            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(accRegTensor,
                                                                              (__ubuf__ float *)(mmAddUbAddr), addReg);
            AscendC::Reg::Cast<YType, float, castTrait>(castRegTensor, accRegTensor, castMask);

            // 写cast之后的数据到UB,256B 变128B；DIST_PACK_B32将两个fp16的数合并成一个fp32的数据搬运和存储
            AscendC::Reg::StoreAlign<YType, AscendC::Reg::StoreDist::DIST_PACK_B32>((__ubuf__ YType *)(castResAddr),
                                                                                    castRegTensor, writeReg,
                                                                                    datacopyToUbMask);
            if constexpr (ndNum == 1) {
                continue;
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                accRegTensor, (__ubuf__ float *)(mmAddUbAddr + UB_FOUR_BANK_STRIDE), addReg);
            AscendC::Reg::Cast<YType, float, castTrait>(castRegTensor, accRegTensor, castMask);
            // 128： 第一轮已写入castResAddr 128B
            AscendC::Reg::StoreAlign<YType, AscendC::Reg::StoreDist::DIST_PACK_B32>((__ubuf__ YType *)(castResAddr + 128),
                                                                                    castRegTensor, writeReg,
                                                                                    datacopyToUbMask);
        }
    }

    NotifyV2Mte3(0);
    CopyOut(ubResPing_, ubParams_.validM, ubParams_.validN, 128 - ubParams_.validN, // 128 表示base_n的最大值
            Get<MNK_N>(problemShape_) - ubParams_.validN, ubParams_.offsetY);
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::CopyB32Out(const AscendC::LocalTensor<CType> &mmAddUb)
{
    uint64_t curNAlign = Align(ubParams_.validN, fp32NumPerVfLen_);

    // 累加结果相邻两行的stride是UB_FOUR_BANK_STRIDE的2倍
    uint64_t accResStride = (UB_FOUR_BANK_STRIDE << 1) / sizeof(CType);

    if (CeilDiv(curNAlign, fp32NumPerVfLen_) == 1) {
        CopyOut(mmAddUb, ubParams_.validM, ubParams_.validN, accResStride - ubParams_.validN,
                Get<MNK_N>(problemShape_) - ubParams_.validN, ubParams_.offsetY);
    } else {
        uint32_t nSize0 = fp32NumPerVfLen_;
        uint32_t nSize1 = ubParams_.validN - nSize0;

        CopyOut(mmAddUb, ubParams_.validM, nSize0, accResStride - nSize0, Get<MNK_N>(problemShape_) - nSize0,
                ubParams_.offsetY);

        CopyOut(mmAddUb[nSize0 * sizeof(YType)], ubParams_.validM, nSize1, accResStride - nSize1,
                Get<MNK_N>(problemShape_) - nSize1, ubParams_.offsetY + nSize0);
    }
}

QBMM_BLOCK_EPILOGUE_PERTILE_CLASS_LOCAL_PARAMS
__aicore__ inline void BlockEpiloguePerTile4UbBank9201<QBMM_BLOCK_EPILOGUE_PERTILE_FUNC_LOCAL_PARAMS>::CopyOut(
    const AscendC::LocalTensor<YType> &ubRes, uint16_t blkCount, uint32_t blkLen, uint32_t srcStride,
    uint32_t dstStride, uint64_t yOffset)
{
    AscendC::DataCopyExtParams copyParams{blkCount, static_cast<uint32_t>(blkLen * sizeof(YType)),
                                          static_cast<uint32_t>(srcStride * sizeof(YType) / AscendC::ONE_BLK_SIZE),
                                          static_cast<uint32_t>(dstStride * sizeof(YType)), 0};
    AscendC::DataCopyPad<YType>(cGlobal_[yOffset], ubRes, copyParams);
}

} // namespace Block
} // namespace Gemm
} // namespace Cmct
