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
 * \file block_mmad_mix_streamk.h
 * \brief BlockMmad specialization for StreamK ADD/MUL + x3 (Mix path).
 *        Compared with block_mmad_streamk.h, the DP scene cube output is fixpiped
 *        from L0C directly to a shared UB (consumed by AIV epilogue), instead of
 *        transiting through workspace GM. The SK scene still goes to workspace GM.
 */

#pragma once
#include "./block_mmad.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"

namespace Cmct {
namespace Gemm {
namespace Block {
template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_,
          class BiasType_, class TileCopy_>
class BlockMmadMixStreamK {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using BiasType = BiasType_;
    using A_T = typename AType::T;
    using B_T = typename BType::T;
    using C_T = typename CType::T;
    using Bias_T = typename BiasType::T;
    using DispatchPolicy = DispatchPolicy_;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    uint64_t m_;
    uint64_t n_;
    uint64_t k_;
    uint64_t skKSingleCore_{1};
    uint64_t blkK_{1};
    uint64_t mL1_{1};
    uint64_t nL1_{1};
    uint64_t kL1_{1};
    uint64_t baseM_{16};
    uint64_t baseN_{16};
    uint64_t baseK_{16};

    bool isBias_{false};
    bool isSplitSingleK_{false};
    bool isFirstSplitK_{false};
    bool isEndSplitK_{false};
    constexpr static uint64_t BUFFER_NUM = 2;
    // Overlap the next L0 load with MMAD, including transposed long-K tiles.
    constexpr static uint64_t L0_BUFFER_NUM = 2;
    constexpr static uint64_t HALF_L0_SIZE = L0A_SIZE / L0_BUFFER_NUM / sizeof(A_T);
    // C0_SIZE equals 8 in order to adapt to the fp32 matrix
    constexpr static int32_t C0_SIZE = AscendC::AuxGetC0Size<typename AType::T>();
    constexpr static int32_t BIAS_C0 = AscendC::AuxGetC0Size<typename BiasType::T>();
    constexpr static uint64_t halfL0Size_ = L0AUF_SIZE / BUFFER_NUM / sizeof(A_T);
    constexpr static uint32_t FINAL_ACCUMULATION = 3;
    constexpr static uint32_t NON_FINAL_ACCUMULATION = 2;
    uint64_t abL1LoopCnt_{0};
    uint64_t l0PingPong_{0};

    __aicore__ inline BlockMmadMixStreamK()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ZERO_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(FIRST_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SECOND_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(THIRD_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(FOURTH_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(FIFTH_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SIXTH_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SEVENTH_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ZERO_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(FIRST_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ZERO_FLAG);
    }

    __aicore__ inline ~BlockMmadMixStreamK()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ZERO_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(FIRST_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SECOND_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(THIRD_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(FOURTH_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(FIFTH_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SIXTH_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SEVENTH_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ZERO_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(FIRST_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ZERO_FLAG);
    }

public:
    __aicore__ inline void Init(const TupleShape& shape, const TupleShape& tileL1, const TupleShape& tileL0,
                                bool isBias, bool isSplitSingleK = false)
    {
        m_ = Get<DIMENSION_M>(shape);
        n_ = Get<DIMENSION_N>(shape);
        k_ = Get<DIMENSION_K>(shape);

        mL1_ = Get<DIMENSION_M>(tileL1);
        nL1_ = Get<DIMENSION_N>(tileL1);
        kL1_ = Get<DIMENSION_K>(tileL1);

        baseM_ = Get<DIMENSION_M>(tileL0);
        baseN_ = Get<DIMENSION_N>(tileL0);
        uint64_t maxL0K = AscendC::Std::min(L0A_SIZE / L0_BUFFER_NUM / sizeof(A_T) / mL1_,
                                            L0B_SIZE / L0_BUFFER_NUM / sizeof(B_T) / nL1_);
        baseK_ = AscendC::Std::min(kL1_, (maxL0K / AscendC::BLOCK_CUBE) * AscendC::BLOCK_CUBE);
        isBias_ = isBias;
        isSplitSingleK_ = isSplitSingleK;
        // init tensor
        if (isBias_) {
            biasL1Offset_ = nL1_ * sizeof(Bias_T) * BUFFER_NUM;
        }
        aL1OneBuffer_ = mL1_ * kL1_;
        bL1Init_ = biasL1Offset_ + aL1OneBuffer_ * BUFFER_NUM;
        bL1OneBuffer_ = nL1_ * kL1_;
        l0PingPong_ = 0;
        abL1LoopCnt_ = 0;
    }

    // For FP32: L1 copy needs no modification
    __aicore__ inline void CopyInA1(const AscendC::GlobalTensor<A_T>& aGlobal,
                                    const AscendC::LocalTensor<A_T>& al1Local, uint64_t curML1, uint64_t curKL1)
    {
        AscendC::Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        uint64_t nDim = AType::isTrans ? curKL1 : curML1;
        uint64_t dDim = AType::isTrans ? curML1 : curKL1;

        nd2nzParams.nValue = nDim;
        nd2nzParams.dValue = dDim;
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = AType::isTrans ? m_ : k_;
        nd2nzParams.dstNzC0Stride = (nDim + AscendC::BLOCK_CUBE - 1) / AscendC::BLOCK_CUBE * AscendC::BLOCK_CUBE;
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        AscendC::DataCopy(al1Local, aGlobal, nd2nzParams);
    }

    template <CubeFormat LayoutB = CubeFormat::ND>
    __aicore__ inline void CopyInB1(const AscendC::GlobalTensor<B_T>& bGlobal,
                                    const AscendC::LocalTensor<B_T>& bl1Local, uint64_t curNL1, uint64_t curKL1)
    {
        if constexpr (LayoutB == CubeFormat::ND) {
            AscendC::Nd2NzParams nd2nzParams;
            nd2nzParams.ndNum = 1;
            uint64_t nDim = BType::isTrans ? curNL1 : curKL1;
            uint64_t dDim = BType::isTrans ? curKL1 : curNL1;

            nd2nzParams.nValue = nDim;
            nd2nzParams.dValue = dDim;
            nd2nzParams.srcNdMatrixStride = 1;
            nd2nzParams.srcDValue = BType::isTrans ? k_ : n_;
            nd2nzParams.dstNzC0Stride = (nDim + AscendC::BLOCK_CUBE - 1) / AscendC::BLOCK_CUBE * AscendC::BLOCK_CUBE;
            nd2nzParams.dstNzNStride = 1;
            nd2nzParams.dstNzMatrixStride = 1;
            AscendC::DataCopy(bl1Local, bGlobal, nd2nzParams);
        } else {
            AscendC::DataCopyExtParams dataCopyParams;
            uint64_t nDim = BType::isTrans ? curNL1 : curKL1;
            uint64_t dDim = BType::isTrans ? curKL1 : curNL1;
            uint64_t nkDim = BType::isTrans ? n_ : k_;
            dataCopyParams.blockCount = Cmct::Gemm::CeilDiv(dDim, C0_SIZE);
            dataCopyParams.blockLen = Cmct::Gemm::Align(nDim, AscendC::BLOCK_CUBE) * C0_BYTE_SIZE;
            dataCopyParams.srcStride = (Cmct::Gemm::Align(nkDim, AscendC::BLOCK_CUBE) -
                                        Cmct::Gemm::Align(nDim, AscendC::BLOCK_CUBE)) *
                                       C0_BYTE_SIZE;
            dataCopyParams.dstStride = 0;
            AscendC::DataCopyPadExtParams<B_T> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(bl1Local, bGlobal, dataCopyParams, padParams);
        }
    }

    __aicore__ inline void CopyInC1(const AscendC::GlobalTensor<Bias_T>& biasGlobal,
                                    const AscendC::LocalTensor<Bias_T>& cl1Local, uint64_t curNL1)
    {
        AscendC::DataCopyPadParams padParams;
        AscendC::DataCopyParams biasParam{1, static_cast<uint16_t>(curNL1 * sizeof(Bias_T)), 0, 0};
        AscendC::DataCopyPad(cl1Local, biasGlobal, biasParam, padParams);
    }

    __aicore__ inline void CopyInC2(const AscendC::LocalTensor<Bias_T>& BiasL1Local,
                                    const AscendC::LocalTensor<float>& biasBt, uint64_t nl1Align, bool needBias)
    {
        if (!needBias) {
            return;
        }
        // fp32 need to two parts merge, so align to (nl1Align / 8, 2)
        uint64_t btAlign = AscendC::BLOCK_CUBE / BIAS_C0;
        uint16_t burstLength = Cmct::Gemm::Align(nl1Align / BIAS_C0, btAlign);
        AscendC::DataCopyParams biasParam{1, static_cast<uint16_t>(burstLength), 0, 0};
        // As dstlocal is located in C2, at least fp32 * 16 in C2
        AscendC::DataCopy(biasBt, BiasL1Local, biasParam);
    }

    __aicore__ inline void CopyInA2(const AscendC::LocalTensor<A_T>& a2Local, const AscendC::LocalTensor<A_T>& al1Local,
                                    uint64_t curML1, uint64_t curKL1, uint64_t kL0)
    {
        if constexpr (!AType::isTrans) {
            // (M, K) use LoadData2D
            AscendC::LoadData2DParamsV2 loadDataParams;
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = 0;
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(curML1, AscendC::BLOCK_CUBE);
            if constexpr (AscendC::IsSameType<A_T, half>::value || AscendC::IsSameType<A_T, bfloat16_t>::value) {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(kL0, AscendC::BLOCK_CUBE);
            } else {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(kL0, C0_SIZE);
            }
            loadDataParams.srcStride = loadDataParams.mStep;
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
            if constexpr (AscendC::IsSameType<A_T, bfloat16_t>::value) {
                AscendC::LoadData(a2Local, al1Local, loadDataParams);
            } else {
                AscendC::LoadData<A_T>(a2Local, al1Local, loadDataParams);
            }
        } else {
            // (K, M)
            AscendC::LoadData2DParamsV2 loadDataParams;
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = 0;
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(kL0, AscendC::BLOCK_CUBE);
            if constexpr (AscendC::IsSameType<A_T, half>::value || AscendC::IsSameType<A_T, bfloat16_t>::value) {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(curML1, AscendC::BLOCK_CUBE);
                loadDataParams.dstStride = loadDataParams.kStep;
            } else {
                // actually div 8 then align to 2
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(curML1, AscendC::BLOCK_CUBE) * TWO_ALIGN;
                loadDataParams.dstStride = loadDataParams.kStep >> 1;
            }
            loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curKL1, AscendC::BLOCK_CUBE);
            loadDataParams.ifTranspose = true;
            if constexpr (AscendC::IsSameType<A_T, bfloat16_t>::value) {
                AscendC::LoadData(a2Local, al1Local, loadDataParams);
            } else {
                AscendC::LoadData<A_T>(a2Local, al1Local, loadDataParams);
            }
        }
    }

    __aicore__ inline void CopyInB2(const AscendC::LocalTensor<B_T>& b2Local, const AscendC::LocalTensor<B_T>& bl1Local,
                                    uint64_t curNL1, uint64_t curKL1, uint64_t kL0)
    {
        if constexpr (BType::isTrans) {
            // (N, K) use LoadData2D
            AscendC::LoadData2DParamsV2 loadDataParams;
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = 0;
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(curNL1, AscendC::BLOCK_CUBE);
            if constexpr (AscendC::IsSameType<A_T, half>::value || AscendC::IsSameType<A_T, bfloat16_t>::value) {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(kL0, AscendC::BLOCK_CUBE);
            } else {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(kL0, C0_SIZE);
            }
            loadDataParams.srcStride = loadDataParams.mStep;
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
            if constexpr (AscendC::IsSameType<B_T, bfloat16_t>::value) {
                AscendC::LoadData(b2Local, bl1Local, loadDataParams);
            } else {
                AscendC::LoadData<B_T>(b2Local, bl1Local, loadDataParams);
            }
        } else {
            // (K, N) use LoadData2D
            AscendC::LoadData2DParamsV2 loadDataParams;
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = 0;
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(kL0, AscendC::BLOCK_CUBE);
            if constexpr (AscendC::IsSameType<A_T, half>::value || AscendC::IsSameType<A_T, bfloat16_t>::value) {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(curNL1, AscendC::BLOCK_CUBE);
                loadDataParams.dstStride = loadDataParams.kStep;
            } else {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(curNL1, AscendC::BLOCK_CUBE) * TWO_ALIGN;
                loadDataParams.dstStride = loadDataParams.kStep >> 1;
            }
            loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curKL1, AscendC::BLOCK_CUBE);
            loadDataParams.ifTranspose = true;
            if constexpr (AscendC::IsSameType<B_T, bfloat16_t>::value) {
                AscendC::LoadData(b2Local, bl1Local, loadDataParams);
            } else {
                AscendC::LoadData<B_T>(b2Local, bl1Local, loadDataParams);
            }
        }
    }

    // Cube CO1 -> the paired AIV VECIN tiles. The AIV epilogue owns GM writeback.
    __aicore__ inline void CopyOut(const AscendC::LocalTensor<C_T>& dstLocal,
                                   const AscendC::LocalTensor<float>& c1Local, uint64_t baseM, uint64_t baseN)
    {
        AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fixpipeParams;
        uint64_t c0 = AscendC::AuxGetC0Size<C_T>();
        fixpipeParams.nSize = Cmct::Gemm::Align(baseN, c0);
        uint64_t halfBaseM = Cmct::Gemm::CeilDiv(baseM, static_cast<uint64_t>(2));
        fixpipeParams.mSize = halfBaseM;
        if constexpr (AscendC::IsSameType<C_T, float>::value) {
            // FP32 C0 is 8 elements, while the BF16/FP16 result DMA needs 16. Keep
            // a common row stride so the AIV can process and store tail-N rows flat.
            fixpipeParams.dstStride = Cmct::Gemm::Align(baseN, AscendC::BLOCK_CUBE);
        } else {
            fixpipeParams.dstStride = fixpipeParams.nSize;
        }
        fixpipeParams.srcStride = Cmct::Gemm::Align(baseM, AscendC::BLOCK_CUBE);
        if constexpr (AscendC::IsSameType<C_T, bfloat16_t>::value) {
            fixpipeParams.quantPre = QuantMode_t::F322BF16;
        } else if (AscendC::IsSameType<C_T, half>::value) {
            fixpipeParams.quantPre = QuantMode_t::F322F16;
        } else if (AscendC::IsSameType<C_T, float>::value) {
            fixpipeParams.quantPre = QuantMode_t::NoQuant;
        }
        fixpipeParams.dualDstCtl = 0;
        fixpipeParams.unitFlag = FINAL_ACCUMULATION;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 1;
        fixpipeParams.params.dstNdStride = 1;
        if constexpr (AscendC::IsSameType<C_T, float>::value) {
            // Split-M requires NoQuant. Odd M keeps the explicit two-copy row split.
            if (baseM % 2 == 0) {
                fixpipeParams.mSize = baseM;
                fixpipeParams.dualDstCtl = static_cast<uint8_t>(AscendC::McgShfMode::DUAL_DST_SPLIT_M);
                AscendC::Fixpipe<C_T, float, AscendC::Impl::CFG_ROW_MAJOR_UB>(dstLocal, c1Local, fixpipeParams);
                return;
            }
        }
        AscendC::Fixpipe<C_T, float, AscendC::Impl::CFG_ROW_MAJOR_UB>(dstLocal, c1Local, fixpipeParams);
        if (baseM == 1) {
            return;
        }

        AscendC::LocalTensor<float> c1LocalNext = c1Local[halfBaseM * AscendC::BLOCK_CUBE];
        fixpipeParams.mSize = baseM - halfBaseM;
        fixpipeParams.subBlockId = 1;
        AscendC::Fixpipe<C_T, float, AscendC::Impl::CFG_ROW_MAJOR_UB>(dstLocal, c1LocalNext, fixpipeParams);
    }

    __aicore__ inline void CopyOut(const AscendC::GlobalTensor<float>& dstGlobal,
                                   const AscendC::LocalTensor<float>& c1Local, uint64_t baseM, uint64_t baseN)
    {
        AscendC::DataCopyCO12DstParams params;
        params.mSize = baseM;
        params.nSize = baseN;
        params.quantPre = QuantMode_t::NoQuant;
        params.srcStride = Cmct::Gemm::Align(baseM, AscendC::BLOCK_CUBE);
        if constexpr (DispatchPolicy::fixpOpti_ == MatMulL0C2Out::ND_FIXPIPE_1_2) {
            params.dstStride = Cmct::Gemm::Align(baseN, AscendC::ONE_BLK_SIZE);
        } else {
            params.dstStride = baseN;
        }
        params.nz2ndEn = true;
        params.unitFlag = FINAL_ACCUMULATION;
        AscendC::SetFixpipeNz2ndFlag(1, 1, 1);
        AscendC::DataCopy(dstGlobal, c1Local, params);
    }

    // DP publishes a shared UB tile; SK publishes an FP32 workspace partial.
    template <CubeFormat LayoutB = CubeFormat::ND, class DstTensor>
    __aicore__ inline void operator()(DstTensor dstTensor, AscendC::GlobalTensor<A_T> aGlobal,
                                      AscendC::GlobalTensor<B_T> bGlobal, AscendC::GlobalTensor<Bias_T> biasGlobal,
                                      TupleShape tileShape, int64_t kCntIndex, uint64_t blkK = 0,
                                      bool isFirstSplitK = false, bool isEndSplitK = false)
    {
        if (isFirstSplitK) {
            // The shared L0C tile cannot be reused until the previous tile's Fixpipe has
            // consumed it. The constructor seeds the first token.
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ZERO_FLAG);
        }
        // mL1_ == ml0, nL1_ == nl0
        uint64_t curML1 = Get<0>(tileShape);
        uint64_t curNL1 = Get<1>(tileShape);
        skKSingleCore_ = Get<2>(tileShape);
        blkK_ = blkK;
        isFirstSplitK_ = isFirstSplitK;
        isEndSplitK_ = isEndSplitK;
        uint64_t curKL1Iter = (blkK_ + kL1_ - 1) / kL1_;
        uint64_t ml1Align = Cmct::Gemm::Align(curML1, AscendC::BLOCK_CUBE);
        uint64_t nl1Align = Cmct::Gemm::Align(curNL1, AscendC::BLOCK_CUBE);
        AscendC::MmadParams mmadParams;
        mmadParams.m = curML1;
        mmadParams.n = curNL1;
        mmadParams.disableGemv = true;
        AscendC::LocalTensor<Bias_T> BiasL1Local = l1Local_.template ReinterpretCast<Bias_T>();
        AscendC::LocalTensor<B_T> bl1Local;

        for (uint64_t iter0 = 0; iter0 < curKL1Iter; ++iter0) {
            uint64_t curKL1 = (iter0 + 1 == curKL1Iter) ? (blkK_ - iter0 * kL1_) : kL1_;
            // switch on pingpong, now only support double buffer in streamk
            uint64_t l1BufId = abL1LoopCnt_ & (BUFFER_NUM - 1);
            uint64_t offsetA = AType::isTrans ? iter0 * kL1_ * m_ : iter0 * kL1_;
            uint64_t offsetAl1 = biasL1Offset_ + aL1OneBuffer_ * l1BufId;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);

            uint64_t BiasBufId = abL1LoopCnt_ & 0x1;
            if (isBias_ && iter0 == 0 && kCntIndex == 0 && isFirstSplitK_) {
                CopyInC1(biasGlobal, BiasL1Local[nL1_ * l1BufId], curNL1);
            }

            CopyInA1(aGlobal[offsetA], l1Local_[offsetAl1], curML1, curKL1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);

            bl1Local = l1Local_[bL1Init_ + bL1OneBuffer_ * l1BufId];
            uint64_t offsetB = BType::isTrans ? iter0 * kL1_ : iter0 * kL1_ * n_;
            if constexpr (LayoutB == CubeFormat::NZ) {
                if constexpr (BType::isTrans) {
                    offsetB = iter0 * kL1_ * Cmct::Gemm::Align(n_, AscendC::BLOCK_CUBE);
                } else {
                    offsetB = iter0 * kL1_ * C0_SIZE;
                }
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId + L1_EVENT_ID_OFFSET);

            CopyInB1<LayoutB>(bGlobal[offsetB], bl1Local, curNL1, curKL1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId + L1_EVENT_ID_OFFSET);

            uint64_t kL0Iter = (curKL1 + baseK_ - 1) / baseK_;
            for (uint64_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
                uint64_t curK0 = (iter1 + 1 == kL0Iter) ? (curKL1 - iter1 * baseK_) : baseK_;
                uint64_t l0BufId = l0PingPong_ & (L0_BUFFER_NUM - 1);
                uint64_t l0Offset = HALF_L0_SIZE * l0BufId;
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BufId);
                CopyInA2(l0aLocal_[l0Offset], l1Local_[offsetAl1], curML1, curKL1, curK0);
                offsetAl1 += AType::isTrans ? baseK_ * C0_SIZE : ml1Align * baseK_;
                if (iter1 == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId + L1_EVENT_ID_OFFSET);
                }

                // copy bias to biastable
                CopyInC2(BiasL1Local[nL1_ * l1BufId], biasBt_[nL1_ * BiasBufId], nl1Align,
                         NeedBias(iter0, iter1, kCntIndex));

                uint64_t offsetBl1 = BType::isTrans ? iter1 * baseK_ * nl1Align : iter1 * baseK_ * C0_SIZE;
                CopyInB2(l0bLocal_[l0Offset], bl1Local[offsetBl1], curNL1, curKL1, curK0);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0BufId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0BufId);
                mmadParams.k = curK0;
                bool isFinalMmad = isEndSplitK_ && iter0 + 1 == curKL1Iter && iter1 + 1 == kL0Iter;
                mmadParams.unitFlag = isFinalMmad ? FINAL_ACCUMULATION : NON_FINAL_ACCUMULATION;
                if (isSplitSingleK_) {
                    // L0C-accumulation path: clear L0C only on the FIRST K-slice (isFirstSplitK_) of the
                    // first iter so subsequent slices ADD into it. Without this, every slice would zero
                    // L0C (the original splitK design relies on GM atomic to accumulate, which hangs in
                    // the SK scene). isBias_ first-slice init is handled via NeedBias + cmatrixSource.
                    mmadParams.cmatrixInitVal = (iter0 == 0 && iter1 == 0 && isFirstSplitK_ && !isBias_);
                } else {
                    mmadParams.cmatrixInitVal = (iter0 == 0 && iter1 == 0 && (!isBias_ || (isBias_ && kCntIndex != 0)));
                }

                if (NeedBias(iter0, iter1, kCntIndex)) {
                    mmadParams.cmatrixSource = true;
                    AscendC::Mmad(c1Local_, l0aLocal_[l0Offset], l0bLocal_[l0Offset],
                                  biasBt_[nL1_ * (abL1LoopCnt_ & 0x1)], mmadParams);
                } else {
                    mmadParams.cmatrixSource = false;
                    AscendC::Mmad(c1Local_, l0aLocal_[l0Offset], l0bLocal_[l0Offset], mmadParams);
                }

                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BufId);
                l0PingPong_++;
            }
            if (isEndSplitK_ && iter0 + 1 == curKL1Iter) {
                // Fixpipe reads L0C. Wait for the final MMAD write before issuing it; without
                // this M->FIX dependency the hardware reports an L0C ECC read error.
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(ZERO_FLAG);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(ZERO_FLAG);
                CopyOut(dstTensor, c1Local_, curML1, curNL1);
                AscendC::PipeBarrier<PIPE_FIX>();
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ZERO_FLAG);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId + L1_EVENT_ID_OFFSET);
            abL1LoopCnt_++;
        }
    }

    __aicore__ inline bool NeedBias(uint64_t kIter0, uint64_t kIter1, int64_t kCntIndex)
    {
        if (isSplitSingleK_) {
            return isBias_ && kIter0 == 0 && kIter1 == 0 && kCntIndex == 0 && isFirstSplitK_;
        } else {
            return isBias_ && kIter0 == 0 && kIter1 == 0 && kCntIndex == 0;
        }
    }

private:
    constexpr static uint16_t L1_EVENT_ID_OFFSET = 4;
    constexpr static uint16_t DIMENSION_M = 0;
    constexpr static uint16_t DIMENSION_N = 1;
    constexpr static uint16_t DIMENSION_K = 2;
    constexpr static uint16_t ZERO_FLAG = 0;
    constexpr static uint16_t FIRST_FLAG = 1;
    constexpr static uint16_t SECOND_FLAG = 2;
    constexpr static uint16_t THIRD_FLAG = 3;
    constexpr static uint16_t FOURTH_FLAG = 4;
    constexpr static uint16_t FIFTH_FLAG = 5;
    constexpr static uint16_t SIXTH_FLAG = 6;
    constexpr static uint16_t SEVENTH_FLAG = 7;
    constexpr static uint16_t M_ALIGN = 16;
    constexpr static uint64_t DATABLOCK_SIZE = 32UL; // bytes per DataCopy block unit
    constexpr static uint16_t TWO_ALIGN = 2;
    constexpr static int32_t BT_SIZE = 4096;
    uint64_t biasL1Offset_ = 0;
    uint64_t bL1Init_ = 0;
    uint64_t aL1OneBuffer_ = 0;
    uint64_t bL1OneBuffer_ = 0;
    AscendC::LocalTensor<A_T> l0aLocal_{AscendC::TPosition::A2, 0, L0A_SIZE / sizeof(A_T)};
    AscendC::LocalTensor<B_T> l0bLocal_{AscendC::TPosition::B2, 0, L0B_SIZE / sizeof(B_T)};
    AscendC::LocalTensor<float> c1Local_{AscendC::TPosition::CO1, 0, AscendC::TOTAL_L0C_SIZE / sizeof(float)};
    AscendC::LocalTensor<float> biasBt_{AscendC::TPosition::C2, 0, BT_SIZE / sizeof(float)};
    AscendC::LocalTensor<A_T> l1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE / sizeof(A_T)};
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
