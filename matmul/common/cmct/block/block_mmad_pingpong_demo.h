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
 * \file block_matmul_pingpong_demo.h
 * \brief
 */

#ifndef MATMUL_BLOCK_BLOCK_MMAD_PINGPONG_DEMO_H
#define MATMUL_BLOCK_BLOCK_MMAD_PINGPONG_DEMO_H
#include "./block_mmad.h"
#include "../utils/common_utils.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"

namespace Cmct {
namespace Gemm {
namespace Block {

template <
    class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_,
    class BiasType_, class TileCopy_>
class BlockMmad<
    DispatchPolicy_, L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_,
    AscendC::Std::enable_if_t<
        AscendC::Std::is_base_of_v<MatmulMultiBlockBasic<>, DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<
            MatmulMultiBlockBasic<AscendC::Shape<_0, _0, _0, _0>, B_FULL_LOAD_MODE>, DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<
            MatmulMultiBlockBasic<AscendC::Shape<_0, _0, _0, _0>, A_FULL_LOAD_MODE>, DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<
            MatmulMultiBlockBasic<AscendC::Shape<_0, _0, _0, _0>, NONE_FULL_LOAD_MODE, OP_TYPE_ADD>,
            DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<
            MatmulMultiBlockBasic<AscendC::Shape<_0, _0, _0, _0>, NONE_FULL_LOAD_MODE, OP_TYPE_MUL>,
            DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<
            MatmulMultiBlockBasic<AscendC::Shape<_0, _0, _0, _0>, NONE_FULL_LOAD_MODE, OP_TYPE_RELU>,
            DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<
            MatmulMultiBlockBasic<AscendC::Shape<_0, _0, _0, _0>, B_FULL_LOAD_MODE, OP_TYPE_RELU>,
            DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<
            MatmulMultiBlockBasic<AscendC::Shape<_0, _0, _0, _0>, A_FULL_LOAD_MODE, OP_TYPE_RELU>,
            DispatchPolicy_>>> {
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
    using TupleL1L0Shape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    uint64_t m_{1};
    uint64_t n_{1};
    uint64_t k_{1};
    uint64_t kAlign_{1};
    uint64_t l1BufNum_{1};
    uint64_t kL1Iter_{0};
    uint64_t mL1_{1};
    uint64_t nL1_{1};
    uint64_t kL1_{1};
    uint64_t baseM_{16};
    uint64_t baseN_{16};
    uint64_t baseK_{16};
    bool isBias_{false};
    uint64_t sliceM_{1};
    uint64_t srcNdStride_{1};
    constexpr static uint64_t BUFFER_NUM = 2;
    constexpr static uint64_t SPLIT_M_ALIGN = 2;
    constexpr static uint64_t HALF_L0_SIZE = L0A_SIZE / DOUBLE_BUFFER_COUNT / sizeof(A_T);
    constexpr static uint64_t HALF_L0C_SIZE = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT / sizeof(float);
    // C0_SIZE equals 8 in order to adapt to the fp32 matrix
    constexpr static int32_t C0_SIZE = AscendC::AuxGetC0Size<typename AType::T>();
    constexpr static int32_t BIAS_C0 = AscendC::AuxGetC0Size<typename BiasType::T>();
    constexpr static uint64_t halfL0Size_ = L0AUF_SIZE / BUFFER_NUM / sizeof(A_T);
    // Set unitflag state: 3 = final accumulation, 2 = non-final accumulation
    constexpr static uint32_t FINAL_ACCUMULATION = 3;
    constexpr static uint32_t NON_FINAL_ACCUMULATION = 2;
    constexpr static uint64_t BLOCK_BYTE_SIZE = 32;
    uint64_t abL1LoopCnt_{0};
    uint64_t l0PingPong_{0};
    uint64_t l0cPingPong_{0};
    bool enableL0cPingPong_{false};
    bool splitM_{false};
    uint64_t fullLoadMode_{0};

    __aicore__ inline BlockMmad()
    {
        if ASCEND_IS_AIC {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ZERO_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(FIRST_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SECOND_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(THIRD_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ZERO_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(FIRST_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(SIXTH_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(SEVENTH_FLAG);
        }
    }

    __aicore__ inline ~BlockMmad()
    {
        if ASCEND_IS_AIC {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(FIRST_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SECOND_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(THIRD_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(FIRST_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(SIXTH_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(SEVENTH_FLAG);
        }
    }

public:
    template <uint64_t FULL_LOAD_MODE_ = B_FULL_LOAD_MODE>
    __aicore__ inline void Init(
        const TupleShape& shape, const TupleShape& tileL1, const TupleShape& tileL0, bool isBias, uint64_t l1BufNum,
        bool l0cDB, AscendC::Shape<int64_t, int64_t> sliceParams)
    {
        m_ = Get<DIMENSION_M>(shape);
        n_ = Get<DIMENSION_N>(shape);
        k_ = Get<DIMENSION_K>(shape);
        mL1_ = Get<DIMENSION_M>(tileL1);
        nL1_ = Get<DIMENSION_N>(tileL1);
        kL1_ = Get<DIMENSION_K>(tileL1);
        baseM_ = Get<DIMENSION_M>(tileL0);
        baseN_ = Get<DIMENSION_N>(tileL0);
        baseK_ = Get<DIMENSION_K>(tileL0);
        kAlign_ = Cmct::Gemm::Align(k_, AscendC::BLOCK_CUBE);
        isBias_ = isBias;
        l1BufNum_ = l1BufNum;
        enableL0cPingPong_ = l0cDB;
        // init tensor
        if (isBias_) {
            // l1Loca以A_T为单位
            biasL1Offset_ = nL1_ * sizeof(Bias_T) / sizeof(A_T) * l1BufNum_;
        }
        if constexpr (FULL_LOAD_MODE_ == A_FULL_LOAD_MODE) {
            // A全载
            aL1OneBuffer_ = mL1_ * kAlign_;
            bL1Init_ = biasL1Offset_ + aL1OneBuffer_;
        } else {
            // 非全载和B全载
            aL1OneBuffer_ = mL1_ * kL1_;
            bL1Init_ = biasL1Offset_ + aL1OneBuffer_ * l1BufNum_;
        }
        // 当前B全载后续未用到bL1OneBuffer_
        if constexpr (FULL_LOAD_MODE_ == B_FULL_LOAD_MODE) {
            bL1OneBuffer_ = nL1_ * kAlign_;
        } else {
            bL1OneBuffer_ = nL1_ * kL1_;
        }
        fullLoadMode_ = FULL_LOAD_MODE_;
        kL1Iter_ = CeilDiv(k_, kL1_);
        l0PingPong_ = 0;
        abL1LoopCnt_ = 0;
        l0cPingPong_ = 0;
        sliceM_ = Get<0>(sliceParams);
        srcNdStride_ = Get<1>(sliceParams);
    }

    __aicore__ inline void SetDualParam(bool splitM)
    {
        splitM_ = splitM;
    }

    // For FP32: L1 copy needs no modification
    __aicore__ inline void CopyInA1(const AscendC::GlobalTensor<A_T> &aGlobal,
        const AscendC::LocalTensor<A_T> &al1Local, uint64_t curML1, uint64_t curKL1)
    {
        AscendC::Nd2NzParams nd2nzParams;
        if (srcNdStride_ != 1 && sliceM_ != 0) { // For Slice
            nd2nzParams.ndNum = curML1 / sliceM_;
            uint64_t nDim = sliceM_;
            uint64_t dDim = curKL1;
            nd2nzParams.nValue = nDim;
            nd2nzParams.dValue = dDim;
            nd2nzParams.srcNdMatrixStride = srcNdStride_;
            nd2nzParams.srcDValue = k_;
            nd2nzParams.dstNzC0Stride = (curML1 + AscendC::BLOCK_CUBE - 1) / AscendC::BLOCK_CUBE * AscendC::BLOCK_CUBE;
            nd2nzParams.dstNzNStride = 1;
            nd2nzParams.dstNzMatrixStride = sliceM_ * C0_SIZE;
        } else {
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
        }

        AscendC::DataCopy(al1Local, aGlobal, nd2nzParams);
    }

    template <CubeFormat LayoutB = CubeFormat::ND>
    __aicore__ inline void CopyInB1(
        const AscendC::GlobalTensor<B_T>& bGlobal, const AscendC::LocalTensor<B_T>& bl1Local, uint64_t curNL1,
        uint64_t curKL1)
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
            dataCopyParams.blockCount = Cmct::Gemm::CeilDiv(Cmct::Gemm::CeilAlign(dDim, C0_SIZE), C0_SIZE);
            dataCopyParams.blockLen = Cmct::Gemm::CeilAlign(nDim, AscendC::BLOCK_CUBE) * BLOCK_BYTE_SIZE;
            dataCopyParams.srcStride =
                (Cmct::Gemm::CeilAlign(nkDim, AscendC::BLOCK_CUBE) - Cmct::Gemm::CeilAlign(nDim, AscendC::BLOCK_CUBE)) *
                BLOCK_BYTE_SIZE;
            dataCopyParams.dstStride = 0;
            AscendC::DataCopyPadExtParams<B_T> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(bl1Local, bGlobal, dataCopyParams, padParams);
        }
    }

    // 重载函数，适用于A全载场景
    __aicore__ inline void CopyInA1(const AscendC::GlobalTensor<B_T> &aGlobal, uint64_t curML1, uint64_t curKL1)
    {
        CopyInA1(aGlobal, l1Local_[biasL1Offset_], curML1, curKL1);
    }

    // 重载函数，适用于B全载场景
    template <CubeFormat LayoutB = CubeFormat::ND>
    __aicore__ inline void CopyInB1(const AscendC::GlobalTensor<B_T>& bGlobal, uint64_t curNL1, uint64_t curKL1)
    {
        CopyInB1<LayoutB>(bGlobal, l1Local_[bL1Init_], curNL1, curKL1);
    }

    __aicore__ inline void CopyInC1(const AscendC::GlobalTensor<Bias_T> &biasGlobal, uint64_t curNL1)
    {
        if (isBias_) {
            AscendC::LocalTensor<Bias_T> biasL1Local = l1Local_.template ReinterpretCast<Bias_T>();
            CopyInC1(biasGlobal, biasL1Local, curNL1);
        }
    }

    __aicore__ inline void CopyInC1(
        const AscendC::GlobalTensor<Bias_T> &biasGlobal, const AscendC::LocalTensor<Bias_T> &cl1Local, uint64_t curNL1)
    {
        AscendC::DataCopyPadParams padParams;
        // 单位为Byte
        AscendC::DataCopyParams biasParam{1, static_cast<uint16_t>(curNL1 * sizeof(Bias_T)), 0, 0};
        AscendC::DataCopyPad(cl1Local, biasGlobal, biasParam, padParams);
    }

    __aicore__ inline void CopyInC2(const AscendC::LocalTensor<Bias_T> &biasL1Local,
        const AscendC::LocalTensor<float> &biasBt, uint64_t nl1Align, bool needBias)
    {
        if (!needBias) {
            return;
        }
        // s32场景要对齐到2 因此是align(nl1Align / 8, 2)
        uint64_t btAlign = AscendC::BLOCK_CUBE / BIAS_C0;
        uint16_t bustLenth = Cmct::Gemm::Align(nl1Align / BIAS_C0, btAlign);
        AscendC::DataCopyParams biasParam{1, static_cast<uint16_t>(bustLenth), 0, 0};
        // 当dstlocal位于C2时，C2中至少为fp32*16
        AscendC::DataCopy(biasBt, biasL1Local, biasParam);
    }

    __aicore__ inline void CopyInA2(const AscendC::LocalTensor<A_T> &a2Local, const AscendC::LocalTensor<A_T> &al1Local,
        uint64_t curML1, uint64_t curKL1, uint64_t mL0, uint64_t kL0)
    {
        if constexpr (!AType::isTrans) {
            // (M, K) use LoadData2D
            AscendC::LoadData2DParamsV2 loadDataParams;
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = 0;
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(mL0, AscendC::BLOCK_CUBE);
            if constexpr (AscendC::IsSameType<A_T, half>::value || AscendC::IsSameType<A_T, bfloat16_t>::value) {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(kL0, AscendC::BLOCK_CUBE);
            } else {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(kL0, C0_SIZE);
            }
            loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curML1, AscendC::BLOCK_CUBE);
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
            AscendC::LoadData<A_T>(a2Local, al1Local, loadDataParams);
        } else {
            // (K, M)
            AscendC::LoadData2DParamsV2 loadDataParams;
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = 0;
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(kL0, AscendC::BLOCK_CUBE);
            if constexpr (AscendC::IsSameType<A_T, half>::value || AscendC::IsSameType<A_T, bfloat16_t>::value) {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(mL0, AscendC::BLOCK_CUBE);
                loadDataParams.dstStride = loadDataParams.kStep;
            } else {
                // actually div 8 then align to 2
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(mL0, AscendC::BLOCK_CUBE) * TWO_ALIGN;
                loadDataParams.dstStride = loadDataParams.kStep >> 1;
            }
            loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curKL1, AscendC::BLOCK_CUBE);
            loadDataParams.ifTranspose = true;
            AscendC::LoadData<A_T>(a2Local, al1Local, loadDataParams);
        }
    }

    __aicore__ inline void CopyInB2(const AscendC::LocalTensor<B_T> &b2Local, const AscendC::LocalTensor<B_T> &bl1Local,
        uint64_t curNL1, uint64_t curKL1, uint64_t nL0, uint64_t kL0)
    {
        if constexpr (BType::isTrans) {
            // (N, K) use LoadData2D
            AscendC::LoadData2DParamsV2 loadDataParams;
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = 0;
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(nL0, AscendC::BLOCK_CUBE);
            if constexpr (AscendC::IsSameType<B_T, half>::value || AscendC::IsSameType<B_T, bfloat16_t>::value) {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(kL0, AscendC::BLOCK_CUBE);
            } else {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(kL0, C0_SIZE);
            }
            loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curNL1, AscendC::BLOCK_CUBE);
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
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(nL0, AscendC::BLOCK_CUBE);
                loadDataParams.dstStride = loadDataParams.kStep;
            } else {
                loadDataParams.kStep = Cmct::Gemm::CeilDiv(nL0, AscendC::BLOCK_CUBE) * TWO_ALIGN;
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

    __aicore__ inline void CopyOut(
        const AscendC::GlobalTensor<C_T> &cGlobal, AscendC::LocalTensor<float> &c1Local, uint64_t baseM, uint64_t baseN)
    {
        AscendC::DataCopyCO12DstParams intriParams;
        intriParams.nSize = baseN;
        intriParams.mSize = baseM;
        intriParams.dstStride = n_;
        intriParams.srcStride = Cmct::Gemm::Align(baseM, AscendC::BLOCK_CUBE);
        // set mode according to dtype
        if constexpr (AscendC::IsSameType<C_T, bfloat16_t>::value) {
            intriParams.quantPre = QuantMode_t::F322BF16;
        } else if (AscendC::IsSameType<C_T, half>::value) {
            intriParams.quantPre = QuantMode_t::F322F16;
        } else if (AscendC::IsSameType<C_T, float>::value) {
            intriParams.quantPre = QuantMode_t::NoQuant;
        }
        if constexpr (DispatchPolicy::enableRelu) {
            intriParams.reluPre = 1;
        } else {
            intriParams.reluPre = 0;
        }
        intriParams.nz2ndEn = true;
        intriParams.unitFlag = enableL0cPingPong_ ? 0 : FINAL_ACCUMULATION;  // 3 unitflag
        AscendC::SetFixpipeNz2ndFlag(1, 1, 1);
        AscendC::DataCopy(cGlobal, c1Local, intriParams);
    }

    __aicore__ inline void operator()(
        ReturnTypeC gmBlockC, ReturnTypeA gmBlockA, ReturnTypeB gmBlockB, BlockShape tileShape)
    {
        uint64_t curML1 = Get<MNK_M>(tileShape);
        uint64_t curNL1 = Get<MNK_N>(tileShape);
        uint64_t curML0 = Get<MNK_M0>(tileShape);
        uint64_t curNL0 = Get<MNK_N0>(tileShape);
        uint64_t ml1Align = Cmct::Gemm::Align(curML1, AscendC::BLOCK_CUBE);
        uint64_t nl1Align = Cmct::Gemm::Align(curNL1, AscendC::BLOCK_CUBE);

        AscendC::MmadParams mmadParams;
        mmadParams.m = curML0;
        mmadParams.n = curNL0;
        mmadParams.disableGemv = true;
        AscendC::LocalTensor<B_T> bl1Local;
        uint64_t kl1Offset = 0;
        uint64_t l0cOffset = (l0cPingPong_ & 0x1) * HALF_L0C_SIZE;
        if (enableL0cPingPong_) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cPingPong_ & 0x1);
        }
        kL1_ = Min(k_, kL1_);
        uint64_t curKL1 = kL1_;
        uint64_t kL1OffsetLength = 0;
        uint64_t curKL1Iter = kL1Iter_;
        
        // LoC搬出
        auto layoutL0C = MakeL0CLayout<C_T>(curML0, curNL0); // 16*16
        auto tensorL0C = MakeTensor(MakeL0CMemPtr((__cc__ float*)l0cOffset), layoutL0C);
        for (uint64_t iter0 = 0; iter0 < curKL1Iter; ++iter0) {
            curKL1 = (iter0 + 1 == curKL1Iter) ? (k_ - kL1OffsetLength) : kL1_;
            // A,B GM->L1
            auto layoutAL1 = MakeNZLayout<A_T>(curML1, curKL1);
            if constexpr (AType::isTrans) {
                layoutAL1 = MakeZNLayout<A_T>(curML1, curKL1);
            }
            auto layoutBL1 = MakeNZLayout<B_T>(curKL1, curNL1);
            if constexpr (BType::isTrans) {
                layoutAL1 = MakeZNLayout<B_T>(curKL1, curNL1);
            }
            // A搬运数据到L1，开启4buffer
            uint64_t l1BufId = abL1LoopCnt_ & (l1BufNum_ - 1);
            uint64_t offsetAl1 = biasL1Offset_ + aL1OneBuffer_ * l1BufId;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            uint64_t biasBufId = abL1LoopCnt_ & 0x1;
            // AL1 Tensor
            auto tensorAL1 = MakeTensor(MakeL1memPtr((__cbuf__ A_T*)offsetAl1), layoutAL1);
            // 先slice 然后随路copy baseM* baseK
            auto gmTileA = gmBlockA(MakeCoord(0, iter0 * kL1_), MakeShape(curML1, curKL1));
            // CopyInA1(aGlobal[offsetA], l1Local_[offsetAl1], curML1, curKL1);
            Copy(CopyAtom<CopyTraits<CopyGM2L1, DataCopyTraitDefault>>{}, tensorAL1, gmTileA);

            // B搬运数据到L1，开启4buffer
            uint64_t offsetBl1 = bL1Init_ + bL1OneBuffer_ * l1BufId;
            // BL1 Tensor
            auto tensorBL1 = MakeTensor(MakeL1memPtr((__cbuf__ B_T*)offsetBl1), layoutBL1);
            // 先slice 然后随路copy baseK* baseN
            auto gmTileB = gmBlockB(MakeCoord(iter0 * kL1, 0), MakeShape(curKL1, curNL1));
            // CopyInB1<LayoutB>(bGlobal[offsetB], bl1Local, curNL1, curKL1);
            Copy(CopyAtom<CopyTraits<CopyGM2L1, DataCopyTraitDefault>>{}, tensorBL1, gmTileB);

            kL1OffsetLength += curKL1;
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);

            uint64_t kL0Iter = (curKL1 + baseK_ - 1) / baseK_;
            for (uint64_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
                uint64_t curK0 = (iter1 + 1 == kL0Iter) ? (curKL1 - iter1 * baseK_) : baseK_;
                // 搬运数据到L0 开启DB
                uint64_t l0Offset = HALF_L0_SIZE * (l0PingPong_ & 0x1);
                uint64_t mte1Flag = ((l0PingPong_ & 0x1) + SIXTH_FLAG);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<uint16_t>(mte1Flag));
                // CopyInA2(l0aLocal_[l0Offset], l1Local_[offsetAl1], curML1, curKL1, curML0, curK0);
                offsetAl1 += AType::isTrans ? baseK_ * C0_SIZE : ml1Align * baseK_;
                // A,B L1->L0
                auto layoutAL0 = MakeNZLayout<A_T>(curML0, curKL0);
                auto layoutBL0 = MakeZNLayout<B_T>(curML0, curKL0);
                auto tensorAL0 = MakeTensor(MakeL0AMemPtr((__ca__ A_T)l0Offset), layoutAL0);
                auto tensorBL0 = MakeTensor(MakeL0BMemPtr((__ca__ B_T)l0Offset), layoutBL0);
                // 带坐标的Copy方式, 和先做slice后随路搬运等价
                Copy(
                    CopyAtom<CopyTraits<CopyL12L0, LoadDataTraitDefault>>{}, tensorAL0, tensorAL1,
                    MakeCoord(0, iter1 * baseK_));
                Copy(
                    CopyAtom<CopyTraits<CopyGM2L1, LoadDataTraitDefault>>{}, tensorBL0, tensorBL1,
                    MakeCoord(iter1 * baseK_, 0));

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<uint16_t>(mte1Flag));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<uint16_t>(mte1Flag));
                mmadParams.k = curK0;
                mmadParams.unitFlag = enableL0cPingPong_ ?
                                          0 :
                                          ((iter0 + 1 == curKL1Iter && iter1 + 1 == kL0Iter) ? FINAL_ACCUMULATION :
                                                                                               NON_FINAL_ACCUMULATION);
                mmadParams.cmatrixInitVal = (iter0 == 0 && iter1 == 0 && !isBias_);
                // Mmad(mmadParams, l0cOffset, l0Offset, baseN_ * biasBufId, NeedBias(iter0, iter1));
                // Todo: Tile Mmad
                // Mmad(tensorL0C, tensorAL0, tensorBL0, mmadParams);

                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<uint16_t>(mte1Flag));
                l0PingPong_++;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            abL1LoopCnt_++;
        }
        AscendC::LocalTensor<float> c1Local = c1Local_[l0cOffset];
        if (enableL0cPingPong_) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0cPingPong_ & 0x1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0cPingPong_ & 0x1);
        }
        // 数据搬出到GM
        // CopyOut(cGlobal, c1Local, mmadParams.m, mmadParams.n);
        Copy(CopyAtom<CopyTraits<CopyL0C2GM, FixpipeTraitDefault>>{}, gmBlockC, tensorL0C, makeCoord(0, 0));
        if (enableL0cPingPong_) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cPingPong_ & 0x1);
            l0cPingPong_++;
        }
    }

private:
    __aicore__ inline bool NeedBias(uint64_t kIter0, uint64_t kIter1)
    {
        return isBias_ && kIter0 == 0 && kIter1 == 0;
    }

    __aicore__ inline void Mmad(
        AscendC::MmadParams &mmadParams, uint64_t l0cOffset, uint64_t l0abOffset, uint64_t biasOffset, bool needBias)
    {
        mmadParams.cmatrixSource = needBias;
        if (needBias) {
            AscendC::Mmad(
                c1Local_[l0cOffset], l0aLocal_[l0abOffset], l0bLocal_[l0abOffset], biasBt_[biasOffset], mmadParams);
        } else {
            mmadParams.cmatrixSource = false;
            AscendC::Mmad(c1Local_[l0cOffset], l0aLocal_[l0abOffset], l0bLocal_[l0abOffset], mmadParams);
        }
    }

private:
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
    constexpr static uint16_t TWO_ALIGN = 2;
    constexpr static uint16_t NUM_TWO = 2;
    constexpr static int32_t BT_SIZE = 4096;
    uint64_t biasL1Offset_ = 0;
    uint64_t bL1Init_ = 0;
    uint64_t aL1OneBuffer_ = 0;
    uint64_t bL1OneBuffer_ = 0;
    AscendC::LocalTensor<A_T> l0aLocal_{AscendC::TPosition::A2, 0, L0A_SIZE};
    AscendC::LocalTensor<B_T> l0bLocal_{AscendC::TPosition::B2, 0, L0B_SIZE};
    AscendC::LocalTensor<float> c1Local_{AscendC::TPosition::CO1, 0, AscendC::TOTAL_L0C_SIZE};
    AscendC::LocalTensor<float> biasBt_{AscendC::TPosition::C2, 0, BT_SIZE};
    AscendC::LocalTensor<A_T> l1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
};
}  // namespace Block
}  // namespace Gemm
}  // namespace Cmct
#endif