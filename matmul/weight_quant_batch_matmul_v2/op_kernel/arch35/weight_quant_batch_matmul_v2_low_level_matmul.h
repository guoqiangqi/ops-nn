/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_low_level_matmul.h
 * \brief Low-level matmul implementation using AscendC intrinsics (Nd2Nz, LoadData2D, Mmad, Fixpipe)
 *        with ping-pong double buffering, providing the same interface as matmul::MatmulImpl.
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif
#include "lib/matmul_intf.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"

using AscendC::BLOCK_CUBE;
using AscendC::DataCopy;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPad;
using AscendC::DataCopyPadExtParams;
using AscendC::Fixpipe;
using AscendC::FixpipeParamsC310;
using AscendC::GetTPipePtr;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::IsSameType;
using AscendC::LoadData;
using AscendC::LoadData2DParamsV2;
using AscendC::LocalTensor;
using AscendC::Mmad;
using AscendC::MmadParams;
using AscendC::Nd2NzParams;
using AscendC::ONE_BLK_SIZE;
using AscendC::PipeBarrier;
using AscendC::SetFlag;
using AscendC::TPosition;
using AscendC::TPipe;
using AscendC::WaitFlag;
using AscendC::CO2Layout;
using AscendC::CFG_ROW_MAJOR;
using matmul::MatmulType;

namespace WeightQuantBatchMatmulV2::Arch35 {

template <typename aTypeDesc, typename bTypeDesc, typename cTypeDesc, typename biasTypeDesc>
class LowLevelMatmul {
public:
    using A_T = typename aTypeDesc::T;
    using B_T = typename bTypeDesc::T;
    using C_T = typename cTypeDesc::T;
    using Bias_T = typename biasTypeDesc::T;
    static constexpr bool aTrans = aTypeDesc::isTrans;
    static constexpr bool bTrans = bTypeDesc::isTrans;
    using L0cT = typename AscendC::GetMmDstType<A_T>::Type;

    __aicore__ inline LowLevelMatmul()
    {
        if ASCEND_IS_NOT_AIV {
            SetFlag<HardEvent::MTE1_MTE2>(ZERO_FLAG);
            SetFlag<HardEvent::MTE1_MTE2>(FIRST_FLAG);
            SetFlag<HardEvent::FIX_M>(ZERO_FLAG);
            SetFlag<HardEvent::M_MTE1>(SIXTH_FLAG);
            SetFlag<HardEvent::M_MTE1>(SEVENTH_FLAG);
        }
    }

    __aicore__ inline ~LowLevelMatmul()
    {
        if ASCEND_IS_NOT_AIV {
            WaitFlag<HardEvent::MTE1_MTE2>(ZERO_FLAG);
            WaitFlag<HardEvent::MTE1_MTE2>(FIRST_FLAG);
            WaitFlag<HardEvent::FIX_M>(ZERO_FLAG);
            WaitFlag<HardEvent::M_MTE1>(SIXTH_FLAG);
            WaitFlag<HardEvent::M_MTE1>(SEVENTH_FLAG);
        }
    }

    __aicore__ inline void SetSubBlockIdx(uint8_t subBlockIdx) { subBlockIdx_ = subBlockIdx; }

    __aicore__ inline void Init(const TCubeTiling* tiling, TPipe* tPipe)
    {
        tiling_ = tiling;
        tPipe_ = tPipe;
        baseM_ = static_cast<uint64_t>(tiling->baseM);
        baseN_ = static_cast<uint64_t>(tiling->baseN);
        baseK_ = static_cast<uint64_t>(tiling->baseK);
        isBias_ = static_cast<bool>(tiling->isBias);
        uint64_t stepKa = static_cast<uint64_t>(tiling->stepKa);
        uint64_t stepKb = static_cast<uint64_t>(tiling->stepKb);
        if (stepKa == 0) { stepKa = 1; }
        if (stepKb == 0) { stepKb = 1; }
        kL1_ = Min(stepKa, stepKb) * baseK_;
        l0PingPong_ = 0;
        abL1LoopCnt_ = 0;
    }

    __aicore__ inline void SetSingleShape(int singleM, int singleN, int singleK)
    {
        singleM_ = static_cast<uint64_t>(singleM);
        singleN_ = static_cast<uint64_t>(singleN);
        singleK_ = static_cast<uint64_t>(singleK);
        kL1_ = Min(singleK_, kL1_);
        if (kL1_ == 0) { kL1_ = baseK_; }
        kL1Iter_ = CeilDivLocal(singleK_, kL1_);
        ml1Align_ = CeilAlignLocal(singleM_, BLOCK_CUBE);
        nl1Align_ = CeilAlignLocal(singleN_, BLOCK_CUBE);
        aL1OneBuffer_ = ml1Align_ * kL1_;
        bL1OneBuffer_ = nl1Align_ * kL1_;
        c0Size_ = static_cast<uint32_t>(AscendC::AuxGetC0Size<A_T>());
    }

    __aicore__ inline void SetTensorA(const GlobalTensor<A_T>& gm, bool isTrans)
    {
        aGlobal_ = gm;
    }

    __aicore__ inline void SetTensorB(const GlobalTensor<B_T>& gm, bool isTrans)
    {
        bGlobal_ = gm;
    }

    __aicore__ inline void SetBias(const GlobalTensor<Bias_T>& biasGm)
    {
        biasGlobal_ = biasGm;
    }

    __aicore__ inline void SetQuantScalar(uint64_t quantScalar)
    {
        isPerTensor_ = true;
        quantScalar_ = quantScalar;
        DetermineQuantMode(true);
    }

    __aicore__ inline void SetQuantVector(const GlobalTensor<uint64_t>& quantGm)
    {
        isPerChannel_ = true;
        quantVectorGlobal_ = quantGm;
        DetermineQuantMode(false);
    }

    __aicore__ inline void SetFixShiftValue(uint8_t shiftValue)
    {
        shiftValue_ = shiftValue;
    }

    __aicore__ inline void Iterate() { DoCompute(); }

    __aicore__ inline void GetTensorC(const GlobalTensor<C_T>& cGm) { DoCopyOut(cGm); }

private:
    __aicore__ inline void DetermineQuantMode(bool isPerTensor)
    {
        if constexpr (IsSameType<L0cT, int32_t>::value) {
            if constexpr (IsSameType<C_T, half>::value) {
                quantMode_ = isPerTensor ? QuantMode_t::DEQF16 : QuantMode_t::VDEQF16;
            } else if constexpr (IsSameType<C_T, int8_t>::value || IsSameType<C_T, uint8_t>::value) {
                quantMode_ = isPerTensor ? QuantMode_t::REQ8 : QuantMode_t::VREQ8;
            }
        } else if constexpr (IsSameType<L0cT, float>::value) {
            if constexpr (IsSameType<C_T, int8_t>::value || IsSameType<C_T, uint8_t>::value) {
                quantMode_ = isPerTensor ? QuantMode_t::QF322B8_PRE : QuantMode_t::VQF322B8_PRE;
            }
        }
    }

    __aicore__ inline void SetCastMode()
    {
        if constexpr (IsSameType<C_T, half>::value && IsSameType<L0cT, float>::value) {
            quantMode_ = QuantMode_t::F322F16;
        } else if constexpr (IsSameType<C_T, bfloat16_t>::value && IsSameType<L0cT, float>::value) {
            quantMode_ = QuantMode_t::F322BF16;
        } else if constexpr (IsSameType<C_T, float>::value) {
            quantMode_ = QuantMode_t::NoQuant;
        } else if constexpr (IsSameType<C_T, half>::value && IsSameType<L0cT, half>::value) {
            quantMode_ = QuantMode_t::NoQuant;
        } else if constexpr (IsSameType<C_T, bfloat16_t>::value && IsSameType<L0cT, bfloat16_t>::value) {
            quantMode_ = QuantMode_t::NoQuant;
        }
    }

    __aicore__ inline void CopyInA1(const GlobalTensor<A_T>& aGlobal, const LocalTensor<A_T>& al1Local,
                                    uint64_t curML1, uint64_t curKL1)
    {
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        uint64_t nDim = aTrans ? curKL1 : curML1;
        uint64_t dDim = aTrans ? curML1 : curKL1;
        nd2nzParams.nValue = nDim;
        nd2nzParams.dValue = dDim;
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = aTrans ? tiling_->M : tiling_->Ka;
        nd2nzParams.dstNzC0Stride = CeilAlignLocal(nDim, BLOCK_CUBE);
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        DataCopy(al1Local, aGlobal, nd2nzParams);
    }

    __aicore__ inline void CopyInB1(const GlobalTensor<B_T>& bGlobal, const LocalTensor<B_T>& bl1Local,
                                    uint64_t curNL1, uint64_t curKL1)
    {
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        uint64_t nDim = bTrans ? curNL1 : curKL1;
        uint64_t dDim = bTrans ? curKL1 : curNL1;
        nd2nzParams.nValue = nDim;
        nd2nzParams.dValue = dDim;
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = bTrans ? tiling_->Kb : tiling_->N;
        nd2nzParams.dstNzC0Stride = CeilAlignLocal(nDim, BLOCK_CUBE);
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        DataCopy(bl1Local, bGlobal, nd2nzParams);
    }

    __aicore__ inline void CopyInBias1(const GlobalTensor<Bias_T>& biasGlobal,
                                       const LocalTensor<Bias_T>& cl1Local, uint64_t curNL1)
    {
        DataCopyPadParams padParams;
        DataCopyParams biasParam{1, static_cast<uint16_t>(curNL1 * sizeof(Bias_T)), 0, 0};
        DataCopyPad(cl1Local, biasGlobal, biasParam, padParams);
    }

    __aicore__ inline void CopyInBias2(const LocalTensor<Bias_T>& biasL1Local,
                                       const LocalTensor<L0cT>& biasBt, uint64_t nl1Align, bool needBias)
    {
        if (!needBias) { return; }
        uint64_t btAlign = BLOCK_CUBE / static_cast<uint64_t>(AscendC::AuxGetC0Size<Bias_T>());
        uint16_t bustLen = static_cast<uint16_t>(CeilAlignLocal(nl1Align / static_cast<uint64_t>(AscendC::AuxGetC0Size<Bias_T>()), btAlign));
        DataCopyParams biasParam{1, bustLen, 0, 0};
        DataCopy(biasBt, biasL1Local, biasParam);
    }

    __aicore__ inline void CopyInA2(const LocalTensor<A_T>& a2Local, const LocalTensor<A_T>& al1Local,
                                    uint64_t curML1, uint64_t curKL1, uint64_t mL0, uint64_t kL0)
    {
        LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = 0;
        loadDataParams.kStartPosition = 0;
        if constexpr (!aTrans) {
            loadDataParams.mStep = static_cast<uint16_t>(CeilDivLocal(mL0, BLOCK_CUBE));
            if constexpr (IsSameType<A_T, half>::value || IsSameType<A_T, bfloat16_t>::value) {
                loadDataParams.kStep = static_cast<uint16_t>(CeilDivLocal(kL0, BLOCK_CUBE));
            } else {
                loadDataParams.kStep = static_cast<uint16_t>(CeilDivLocal(kL0, c0Size_));
            }
            loadDataParams.srcStride = static_cast<int32_t>(CeilDivLocal(curML1, BLOCK_CUBE));
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
        } else {
            loadDataParams.mStep = static_cast<uint16_t>(CeilDivLocal(kL0, BLOCK_CUBE));
            if constexpr (IsSameType<A_T, half>::value || IsSameType<A_T, bfloat16_t>::value) {
                loadDataParams.kStep = static_cast<uint16_t>(CeilDivLocal(mL0, BLOCK_CUBE));
                loadDataParams.dstStride = loadDataParams.kStep;
            } else {
                loadDataParams.kStep = static_cast<uint16_t>(CeilDivLocal(mL0, BLOCK_CUBE) * TWO_ALIGN);
                loadDataParams.dstStride = static_cast<uint16_t>(loadDataParams.kStep >> 1);
            }
            loadDataParams.srcStride = static_cast<int32_t>(CeilDivLocal(curKL1, BLOCK_CUBE));
            loadDataParams.ifTranspose = true;
        }
        LoadData<A_T>(a2Local, al1Local, loadDataParams);
    }

    __aicore__ inline void CopyInB2(const LocalTensor<B_T>& b2Local, const LocalTensor<B_T>& bl1Local,
                                    uint64_t curNL1, uint64_t curKL1, uint64_t nL0, uint64_t kL0)
    {
        LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = 0;
        loadDataParams.kStartPosition = 0;
        if constexpr (bTrans) {
            loadDataParams.mStep = static_cast<uint16_t>(CeilDivLocal(nL0, BLOCK_CUBE));
            if constexpr (IsSameType<B_T, half>::value || IsSameType<B_T, bfloat16_t>::value) {
                loadDataParams.kStep = static_cast<uint16_t>(CeilDivLocal(kL0, BLOCK_CUBE));
            } else {
                loadDataParams.kStep = static_cast<uint16_t>(CeilDivLocal(kL0, c0Size_));
            }
            loadDataParams.srcStride = static_cast<int32_t>(CeilDivLocal(curNL1, BLOCK_CUBE));
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
            if constexpr (IsSameType<B_T, bfloat16_t>::value) {
                LoadData(b2Local, bl1Local, loadDataParams);
            } else {
                LoadData<B_T>(b2Local, bl1Local, loadDataParams);
            }
        } else {
            loadDataParams.mStep = static_cast<uint16_t>(CeilDivLocal(kL0, BLOCK_CUBE));
            if constexpr (IsSameType<A_T, half>::value || IsSameType<A_T, bfloat16_t>::value) {
                loadDataParams.kStep = static_cast<uint16_t>(CeilDivLocal(nL0, BLOCK_CUBE));
                loadDataParams.dstStride = loadDataParams.kStep;
            } else {
                loadDataParams.kStep = static_cast<uint16_t>(CeilDivLocal(nL0, BLOCK_CUBE) * TWO_ALIGN);
                loadDataParams.dstStride = static_cast<uint16_t>(loadDataParams.kStep >> 1);
            }
            loadDataParams.srcStride = static_cast<int32_t>(CeilDivLocal(curKL1, BLOCK_CUBE));
            loadDataParams.ifTranspose = true;
            if constexpr (IsSameType<B_T, bfloat16_t>::value) {
                LoadData(b2Local, bl1Local, loadDataParams);
            } else {
                LoadData<B_T>(b2Local, bl1Local, loadDataParams);
            }
        }
    }

    __aicore__ inline void DoMmad(MmadParams& mmadParams, uint64_t l0cOffset, uint64_t l0abOffset,
                                  uint64_t biasOffset, bool needBias)
    {
        mmadParams.cmatrixSource = needBias;
        if (needBias) {
            Mmad(l0cLocal_[l0cOffset], l0aLocal_[l0abOffset], l0bLocal_[l0abOffset], biasBt_[biasOffset],
                 mmadParams);
        } else {
            mmadParams.cmatrixSource = false;
            Mmad(l0cLocal_[l0cOffset], l0aLocal_[l0abOffset], l0bLocal_[l0abOffset], mmadParams);
        }
    }

    __aicore__ inline void DoCompute()
    {
        MmadParams mmadParams;
        mmadParams.m = static_cast<uint16_t>(singleM_);
        mmadParams.n = static_cast<uint16_t>(singleN_);
        mmadParams.disableGemv = true;

        LocalTensor<Bias_T> biasL1Local;
        LocalTensor<B_T> bl1Local;
        uint64_t kL1OffsetLength = 0;
        constexpr uint64_t l0cOffset = 0;

        WaitFlag<HardEvent::FIX_M>(ZERO_FLAG);

        for (uint64_t iter0 = 0; iter0 < kL1Iter_; ++iter0) {
            uint64_t curKL1 = (iter0 + 1 == kL1Iter_) ? (singleK_ - kL1OffsetLength) : kL1_;
            uint64_t l1BufId = abL1LoopCnt_ & (DOUBLE_BUFFER_COUNT - 1);
            uint64_t offsetA = aTrans ? kL1OffsetLength * tiling_->M : kL1OffsetLength;
            uint64_t offsetAl1 = aL1OneBuffer_ * l1BufId;

            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufId));
            uint64_t biasBufId = abL1LoopCnt_ & 0x1;

            CopyInA1(aGlobal_[offsetA], l1Local_[offsetAl1], singleM_, curKL1);

            if (isBias_ && iter0 == 0) {
                uint64_t biasL1Offset = aL1OneBuffer_ * DOUBLE_BUFFER_COUNT + bL1OneBuffer_ * DOUBLE_BUFFER_COUNT;
                biasL1Local = l1Local_[biasL1Offset].template ReinterpretCast<Bias_T>();
                CopyInBias1(biasGlobal_, biasL1Local, singleN_);
            }

            uint64_t offsetBl1 = aL1OneBuffer_ * DOUBLE_BUFFER_COUNT + bL1OneBuffer_ * l1BufId;
            bl1Local = l1Local_[offsetBl1];
            uint64_t offsetB = bTrans ? kL1OffsetLength : kL1OffsetLength * tiling_->N;
            CopyInB1(bGlobal_[offsetB], bl1Local, singleN_, curKL1);

            kL1OffsetLength += curKL1;
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint16_t>(l1BufId));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint16_t>(l1BufId));

            uint64_t kL0Iter = CeilDivLocal(curKL1, baseK_);
            for (uint64_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
                uint64_t curK0 = (iter1 + 1 == kL0Iter) ? (curKL1 - iter1 * baseK_) : baseK_;
                uint64_t l0Offset = HALF_L0_SIZE * (l0PingPong_ & 0x1);
                uint16_t mte1Flag = static_cast<uint16_t>((l0PingPong_ & 0x1) + SIXTH_FLAG);

                WaitFlag<HardEvent::M_MTE1>(mte1Flag);
                CopyInA2(l0aLocal_[l0Offset], l1Local_[offsetAl1], singleM_, curKL1, singleM_, curK0);
                offsetAl1 += aTrans ? baseK_ * c0Size_ : ml1Align_ * baseK_;

                CopyInBias2(biasL1Local, biasBt_[baseN_ * biasBufId],
                            CeilAlignLocal(static_cast<uint64_t>(mmadParams.n), BLOCK_CUBE),
                            (iter0 == 0 && iter1 == 0 && isBias_));

                uint64_t offsetBl1Inner = 0;
                if constexpr (bTrans) {
                    offsetBl1Inner = iter1 * baseK_ * nl1Align_;
                } else {
                    offsetBl1Inner = iter1 * baseK_ * c0Size_;
                }
                CopyInB2(l0bLocal_[l0Offset], bl1Local[offsetBl1Inner], singleN_, curKL1, singleN_, curK0);

                SetFlag<HardEvent::MTE1_M>(mte1Flag);
                WaitFlag<HardEvent::MTE1_M>(mte1Flag);

                mmadParams.k = static_cast<uint16_t>(curK0);
                mmadParams.unitFlag = (iter0 + 1 == kL1Iter_ && iter1 + 1 == kL0Iter) ?
                                          FINAL_ACCUMULATION : NON_FINAL_ACCUMULATION;
                mmadParams.cmatrixInitVal = (iter0 == 0 && iter1 == 0 && !isBias_);
                DoMmad(mmadParams, l0cOffset, l0Offset, baseN_ * biasBufId,
                       (iter0 == 0 && iter1 == 0 && isBias_));

                SetFlag<HardEvent::M_MTE1>(mte1Flag);
                l0PingPong_++;
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufId));
            abL1LoopCnt_++;
        }

        SetFlag<HardEvent::M_FIX>(ZERO_FLAG);
        WaitFlag<HardEvent::M_FIX>(ZERO_FLAG);
    }

    __aicore__ inline void CopyQuantTensorToL1(LocalTensor<uint64_t>& quantTensorL1)
    {
        event_t eventIDFixToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::FIX_MTE2>());
        SetFlag<HardEvent::FIX_MTE2>(eventIDFixToMte2);
        WaitFlag<HardEvent::FIX_MTE2>(eventIDFixToMte2);

        constexpr int DEQ_SIZE = 128;
        uint16_t deqDataSize = CeilDivLocal(singleN_ * sizeof(uint64_t), DEQ_SIZE) * DEQ_SIZE;
        if (singleN_ % BLOCK_CUBE != 0) {
            uint16_t dValue = static_cast<uint16_t>(singleN_ * FLOAT_FACTOR);
            Nd2NzParams intriParams{1, 1, dValue, 0, dValue, 1, 1, 0};
            GlobalTensor<uint32_t> srcTmp;
            srcTmp.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(quantVectorGlobal_.GetPhyAddr()),
                                   quantVectorGlobal_.GetSize());
            DataCopy(quantTensorL1.ReinterpretCast<uint32_t>(), srcTmp, intriParams);
        } else {
            DataCopyParams intriParams{1, static_cast<uint16_t>(deqDataSize / ONE_BLK_SIZE), 0, 0};
            DataCopy(quantTensorL1, quantVectorGlobal_, intriParams);
        }

        event_t eventIDMte2ToFix = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_FIX>());
        SetFlag<HardEvent::MTE2_FIX>(eventIDMte2ToFix);
        WaitFlag<HardEvent::MTE2_FIX>(eventIDMte2ToFix);
    }

    __aicore__ inline void DoCopyOut(const GlobalTensor<C_T>& cGlobal)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        uint64_t c0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<C_T>());
        fixpipeParams.nSize = static_cast<uint16_t>(CeilAlignLocal(singleN_, c0));
        fixpipeParams.mSize = static_cast<uint16_t>(singleM_);
        fixpipeParams.dstStride = static_cast<uint32_t>(tiling_->N);
        fixpipeParams.srcStride = static_cast<uint16_t>(CeilAlignLocal(singleM_, BLOCK_CUBE));
        fixpipeParams.unitFlag = FINAL_ACCUMULATION;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = static_cast<uint16_t>(singleM_);
        fixpipeParams.params.dstNdStride = static_cast<uint32_t>(singleM_);

        bool isQuantSenario = isPerTensor_ || isPerChannel_;

        if (isQuantSenario) {
            fixpipeParams.quantPre = quantMode_;
            if (isPerChannel_) {
                uint64_t quantL1Offset = aL1OneBuffer_ * DOUBLE_BUFFER_COUNT +
                                         bL1OneBuffer_ * DOUBLE_BUFFER_COUNT +
                                         CeilAlignLocal(singleN_, BLOCK_CUBE) * sizeof(Bias_T) / sizeof(A_T);
                LocalTensor<uint64_t> quantTensorL1 =
                    l1Local_[quantL1Offset].template ReinterpretCast<uint64_t>();
                quantTensorL1.SetSize(singleN_);
                CopyQuantTensorToL1(quantTensorL1);
                Fixpipe<C_T, L0cT, CFG_ROW_MAJOR>(cGlobal, l0cLocal_, quantTensorL1, fixpipeParams);
            } else {
                fixpipeParams.deqScalar = quantScalar_;
                Fixpipe<C_T, L0cT, CFG_ROW_MAJOR>(cGlobal, l0cLocal_, fixpipeParams);
            }
        } else {
            SetCastMode();
            fixpipeParams.quantPre = quantMode_;
            Fixpipe<C_T, L0cT, CFG_ROW_MAJOR>(cGlobal, l0cLocal_, fixpipeParams);
        }

        SetFlag<HardEvent::FIX_M>(ZERO_FLAG);
    }

    __aicore__ inline uint64_t CeilDivLocal(uint64_t a, uint64_t b) { return (a + b - 1) / b; }
    __aicore__ inline uint64_t CeilAlignLocal(uint64_t a, uint64_t b) { return CeilDivLocal(a, b) * b; }
    __aicore__ inline uint64_t Min(uint64_t a, uint64_t b) { return a < b ? a : b; }

private:
    const TCubeTiling* tiling_ = nullptr;
    TPipe* tPipe_ = nullptr;
    uint8_t subBlockIdx_ = 0;

    GlobalTensor<A_T> aGlobal_;
    GlobalTensor<B_T> bGlobal_;
    GlobalTensor<Bias_T> biasGlobal_;
    GlobalTensor<uint64_t> quantVectorGlobal_;
    uint64_t quantScalar_ = 0;
    uint8_t shiftValue_ = 42;
    QuantMode_t quantMode_ = QuantMode_t::NoQuant;
    bool isPerTensor_ = false;
    bool isPerChannel_ = false;
    bool isBias_ = false;

    uint64_t singleM_ = 1;
    uint64_t singleN_ = 1;
    uint64_t singleK_ = 1;
    uint64_t baseM_ = 16;
    uint64_t baseN_ = 16;
    uint64_t baseK_ = 16;
    uint64_t kL1_ = 1;
    uint64_t kL1Iter_ = 0;
    uint64_t ml1Align_ = 1;
    uint64_t nl1Align_ = 1;
    uint64_t aL1OneBuffer_ = 0;
    uint64_t bL1OneBuffer_ = 0;
    uint32_t c0Size_ = 8;

    uint64_t l0PingPong_ = 0;
    uint64_t abL1LoopCnt_ = 0;

    constexpr static uint64_t DOUBLE_BUFFER_COUNT = 2;
    constexpr static uint64_t HALF_L0_SIZE = AscendC::L0A_SIZE / DOUBLE_BUFFER_COUNT / sizeof(A_T);
    constexpr static uint64_t HALF_L0C_SIZE = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT / sizeof(L0cT);
    constexpr static uint64_t HALF_L1_SIZE = AscendC::TOTAL_L1_SIZE / DOUBLE_BUFFER_COUNT / sizeof(A_T);
    constexpr static uint32_t FINAL_ACCUMULATION = 3;
    constexpr static uint32_t NON_FINAL_ACCUMULATION = 2;
    constexpr static uint16_t ZERO_FLAG = 0;
    constexpr static uint16_t FIRST_FLAG = 1;
    constexpr static uint16_t SIXTH_FLAG = 6;
    constexpr static uint16_t SEVENTH_FLAG = 7;
    constexpr static uint16_t TWO_ALIGN = 2;
    constexpr static uint32_t FLOAT_FACTOR = 2;

    LocalTensor<A_T> l0aLocal_{TPosition::A2, 0, AscendC::L0A_SIZE / sizeof(A_T)};
    LocalTensor<B_T> l0bLocal_{TPosition::B2, 0, AscendC::L0B_SIZE / sizeof(B_T)};
    LocalTensor<L0cT> l0cLocal_{TPosition::CO1, 0, AscendC::TOTAL_L0C_SIZE / sizeof(L0cT)};
    LocalTensor<L0cT> biasBt_{TPosition::C2, 0, 4096 / sizeof(L0cT)};
    LocalTensor<A_T> l1Local_{TPosition::A1, 0, AscendC::TOTAL_L1_SIZE / sizeof(A_T)};
};

} // namespace WeightQuantBatchMatmulV2::Arch35
