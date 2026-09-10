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
 * \file conv3d_dx_small_kernel_split.h
 * \brief cls2 small-kernel split template
 */
#ifndef CONV3D_DX_SMALL_KERNEL_SPLIT_H
#define CONV3D_DX_SMALL_KERNEL_SPLIT_H

#include "conv3d_dx_small_kernel.h"

namespace AscendC {

constexpr uint32_t SMALL_KERNEL_CLS2_PHASE_COUNT = 4;
constexpr uint32_t SMALL_KERNEL_CLS2_L0C_ELEM_BYTES = sizeof(float);
constexpr uint8_t SMALL_KERNEL_CLS2_MASK = 0x4;

// LocalTensor(TPosition, addr, tileSize) uses a byte address but an element-count tileSize.
// Keep the two units separate and make the largest legal/first illegal four-slot layouts a
// compile-time contract as well as a Host-tiling contract.
__aicore__ inline bool IsSmallKernelCls2L0cLayoutValid(uint64_t slotElems, uint64_t elemBytes)
{
    return slotElems != 0 && elemBytes != 0 && slotElems <= UINT32_MAX && slotElems <= UINT32_MAX / elemBytes &&
           slotElems <= SMALL_KERNEL_L0C_BUF_SIZE / (SMALL_KERNEL_CLS2_PHASE_COUNT * elemBytes);
}

constexpr uint64_t SMALL_KERNEL_CLS2_MAX_L0C_SLOT_ELEMS = SMALL_KERNEL_L0C_BUF_SIZE /
                                                          (SMALL_KERNEL_CLS2_PHASE_COUNT *
                                                           SMALL_KERNEL_CLS2_L0C_ELEM_BYTES);
static_assert(SMALL_KERNEL_CLS2_MAX_L0C_SLOT_ELEMS * SMALL_KERNEL_CLS2_PHASE_COUNT * SMALL_KERNEL_CLS2_L0C_ELEM_BYTES <=
                  SMALL_KERNEL_L0C_BUF_SIZE,
              "cls2 maximum four-slot L0C layout must fit");
static_assert((SMALL_KERNEL_CLS2_MAX_L0C_SLOT_ELEMS + 1) * SMALL_KERNEL_CLS2_PHASE_COUNT *
                      SMALL_KERNEL_CLS2_L0C_ELEM_BYTES >
                  SMALL_KERNEL_L0C_BUF_SIZE,
              "cls2 first oversized four-slot L0C layout must be rejected");

// AIC -> AIV cross-core handshake after all Fixpipe writes complete.
constexpr uint8_t CLS2_CROSS_FLAG_ID = 9;
constexpr uint8_t CLS2_CROSS_SYNC_MODE = 4;

template <typename RegT>
__simd_vf__ inline void Cls2InterleaveVf(__ubuf__ RegT* src0Ptr, __ubuf__ RegT* src1Ptr, __ubuf__ RegT* dst0Ptr,
                                         __ubuf__ RegT* dst1Ptr, uint32_t vfLen, uint32_t doubleVfLen,
                                         uint16_t repeatTimes)
{
    Reg::MaskReg preg = Reg::CreateMask<RegT, Reg::MaskPattern::ALL>();
    Reg::RegTensor<RegT> src0;
    Reg::RegTensor<RegT> src1;
    Reg::RegTensor<RegT> dst0;
    Reg::RegTensor<RegT> dst1;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        Reg::LoadAlign(src0, src0Ptr + i * vfLen);
        Reg::LoadAlign(src1, src1Ptr + i * vfLen);
        Reg::Interleave(dst0, dst1, src0, src1);
        Reg::StoreAlign(dst0Ptr + i * doubleVfLen, dst0, preg);
        Reg::StoreAlign(dst1Ptr + i * doubleVfLen, dst1, preg);
    }
}

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
          typename biasType, int biasFormat, uint8_t b2Condition, uint8_t kernelSplitMode, uint8_t groupMode,
          uint8_t b1Condition = TPL_GM_TO_L1, bool enableC04Flag = false, typename scale0Type = uint64_t,
          int scale0Format = FORMAT_MAX, typename y1Type = yType, typename scale1Type = scale0Type,
          int scale1Format = scale0Format>
class Conv3dDxSmallKernelSplit
    : public Conv3dDxSmallKernel<filterType, filterFormat, dedyType, dedyFormat, yType, yFormat, biasType, biasFormat,
                                 b2Condition, kernelSplitMode, groupMode, b1Condition, enableC04Flag, scale0Type,
                                 scale0Format, y1Type, scale1Type, scale1Format> {
public:
    using Base = Conv3dDxSmallKernel<filterType, filterFormat, dedyType, dedyFormat, yType, yFormat, biasType,
                                     biasFormat, b2Condition, kernelSplitMode, groupMode, b1Condition, enableC04Flag,
                                     scale0Type, scale0Format, y1Type, scale1Type, scale1Format>;
    using L0cT = typename Base::L0cT;
    static constexpr bool CLS2_TMPL = true;

    __aicore__ inline Conv3dDxSmallKernelSplit() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
                                const Conv3DBackpropInputArch35TilingData& tilingData, GM_ADDR bias = nullptr,
                                GM_ADDR scale0 = nullptr, GM_ADDR y1 = nullptr, GM_ADDR scale1 = nullptr)
    {
        hasBias_ = bias != nullptr;
        cs2WsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ yType*>(workSpace));
        tiling_ = &tilingData;
        filterGm_.SetGlobalBuffer((__gm__ filterType*)filter);
        dedyGm_.SetGlobalBuffer((__gm__ dedyType*)dedy);
        yGm_.SetGlobalBuffer((__gm__ yType*)y);
        if (tilingData.dualOutput != 0 && y1 != nullptr) {
            y1Gm_.SetGlobalBuffer((__gm__ y1Type*)y1);
            hasSecondOutput_ = true;
        }
        if (unlikely(hasBias_)) {
            biasGm_.SetGlobalBuffer((__gm__ biasType*)bias);
        }
        if constexpr (GetScaleFormat(scale0Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            scale0Gm_.SetGlobalBuffer((__gm__ scale0Type*)scale0);
        }
        if constexpr (GetScaleFormat(scale1Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (scale1 != nullptr) {
                scale1Gm_.SetGlobalBuffer((__gm__ scale1Type*)scale1);
            }
        }
        ComputeScalarTiling();
        if ASCEND_IS_AIV_SCALAR {
            if (classSplit2_ && GetSubBlockIdx() == 0) {
                // AIV interleave merges channels across n into one UB batch.
                const uint32_t vfLen = platform::GetVRegSize() / sizeof(yType);
                const uint64_t batchL = static_cast<uint64_t>(cs2VecRows_) * cs2Wo_;
                const uint64_t ubAvailable = TOTAL_UB_SIZE > VECTOR_REG_WIDTH ? TOTAL_UB_SIZE - VECTOR_REG_WIDTH : 0;
                uint64_t nBlk = ubAvailable / 2 / (4ULL * batchL * sizeof(yType));
                uint64_t nCap = static_cast<uint64_t>(tiling_->cin);
                nCap = nCap < 4095ULL ? nCap : 4095ULL;
                nBlk = nBlk < nCap ? nBlk : nCap;
                cs2NBlk_ = nBlk == 0 ? 1 : static_cast<uint32_t>(nBlk);
                const uint32_t paddedTotal = static_cast<uint32_t>(
                    DivCeil(static_cast<uint64_t>(cs2NBlk_) * batchL, vfLen) * vfLen);
                cs2UbSpanBytes_ = paddedTotal * 2U * sizeof(yType);
            }
        }
    }

    __aicore__ inline void Process()
    {
        if constexpr (groupMode != TPL_GROUP_MODE_ORIGIN) {
            return;
        }
        if (!classSplit2_) {
            return;
        }
        if ASCEND_IS_AIV_SCALAR {
            if (GetSubBlockIdx() == 0 && GetAicBlockIdx() < usedCoreNum_) {
                Cls2InterleaveAll();
            }
            return;
        }
        if (GetAicBlockIdx() >= usedCoreNum_) {
            return;
        }
        CalSplit2Blocks();
    }

private:
    using Base::a0Pbuffer_;
    using Base::a1BufBytes_;
    using Base::a1ElemCount_;
    using Base::a1Pbuffer_;
    using Base::al0BufBytes_;
    using Base::b0Pbuffer_;
    using Base::b1ElemCount_;
    using Base::b1FullElemCount_;
    using Base::b1FullLoad_;
    using Base::b1LoadedMask_;
    using Base::b1OffBytes_;
    using Base::b1Pbuffer_;
    using Base::biasGm_;
    using Base::bl0BufBytes_;
    using Base::calRound_;
    using Base::CalSmallKernelLocalHo;
    using Base::coutAlign_;
    using Base::dedyGm_;
    using Base::diHiWi_;
    using Base::doHoWo_;
    using Base::filterGm_;
    using Base::fullB0ElemCount_;
    using Base::GetB1EventId;
    using Base::GetB1OffBytes;
    using Base::hasBias_;
    using Base::hasSecondOutput_;
    using Base::hiWi_;
    using Base::hkWk_;
    using Base::hoExpand_;
    using Base::InitStaticL1;
    using Base::IsVectorQuantPath;
    using Base::kIter_;
    using Base::kTotal_;
    using Base::l0cBankBytes_;
    using Base::l0cBankFirstUse_;
    using Base::l0Pbuffer_;
    using Base::LoadBiasToBT;
    using Base::LoadBL0;
    using Base::LoadSmallBlockB1;
    using Base::LoadSmallBlockChannelWise;
    using Base::mCnt_;
    using Base::nCnt_;
    using Base::residentB0_;
    using Base::residentB0NIdx_;
    using Base::scale0Gm_;
    using Base::scale1Gm_;
    using Base::SetFixpipeQuant;
    using Base::tailCnt_;
    using Base::tiling_;
    using Base::usedCoreNum_;
    using Base::woExpand_;
    using Base::y1Gm_;
    using Base::yGm_;

    bool classSplit2_ = false;
    uint32_t cs2Wo_ = 0;
    uint32_t cs2MTotal_ = 0;
    uint32_t cs2Rows_ = 0;
    uint32_t cs2Scm_ = 0;
    uint32_t cs2MCnt_ = 0;
    uint32_t cs2BaseM_ = 0;
    uint32_t cs2VecRows_ = 1;
    uint32_t cs2NBlk_ = 1;
    uint32_t cs2CinAlign_ = 0;
    uint32_t cs2UbSpanBytes_ = 0;
    uint32_t cs2C0Pbuffer_ = 1;
    uint32_t cs2C0BankBytes_ = SMALL_KERNEL_L0C_BUF_SIZE;
    uint64_t cs2C0BlockIdx_ = 0;
    bool cs2C0BankUsed_[2] = {false, false};
    GlobalTensor<yType> cs2WsGm_;

#include "../convolution_3d_backprop/conv3d_bp_small_kernel_split_func.h"
};

} // namespace AscendC

#endif // CONV3D_DX_SMALL_KERNEL_SPLIT_H
