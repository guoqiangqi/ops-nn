/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_mmad_mx_demo.h
 * \brief
 */

#ifndef MATMUL_BLOCK_MMAD_MX_QUANT_H
#define MATMUL_BLOCK_MMAD_MX_QUANT_H
#include "../utils/layout_utils.h"
#include "../utils/common_utils.h"
#include "../utils/quant_batch_matmul_constant.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"
#include "../tile/tile_copy.h"
#include "include/experimental/tensor_api/tensor.h"

namespace Cmct {
namespace Gemm {
namespace Block {
using namespace AscendC;
using namespace AscendC::Te;
using namespace Cmct::Gemm::QuantBatchMatmul;

struct TileL1L0Param {
    uint64_t curM = 0;
    uint64_t curN = 0;
    uint64_t curAlignM = 0;
    uint64_t curAlignN = 0;
    uint64_t curGmAKL1 = 0; 
    uint64_t curGmBKL1 = 0;
    uint64_t curPadAKL1 = 0;  // pad to 64 align
    uint64_t curPadBKL1 = 0;  // pad to 64 align
    uint64_t curKL0 = 0;
};

template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class LayoutA_, class BType_,
          class LayoutB_, class CType_, class LayoutC_, class BiasType_, class LayoutBias_, class TileCopy_,
          class Enable = void>
class BlockMmadMx {
    static_assert(AscendC::Std::always_false_v<DispatchPolicy_>, "Should not be here!");
};

template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class LayoutA_, class BType_,
          class LayoutB_, class CType_, class LayoutC_, class BiasType_, class LayoutBias_, class TileCopy_>
class BlockMmadMx<DispatchPolicy_, L1TileShape_, L0TileShape_, AType_, LayoutA_, BType_, LayoutB_, CType_, LayoutC_,
                BiasType_, LayoutBias_, TileCopy_,
                AscendC::Std::enable_if_t<
                    AscendC::Std::is_base_of_v<MatmulWithScale<>, DispatchPolicy_> ||
                    AscendC::Std::is_base_of_v<MatmulWithScale<AscendC::Shape<_0, _0, _0, _0>, A_FULL_LOAD_MODE>,
                                               DispatchPolicy_>>> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using LayoutA = LayoutA_;
    using LayoutB = LayoutB_;
    using LayoutC = LayoutC_;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using MxL0AType = typename GetL0DataType<AType, true>::Type;
    using MxL0BType = typename GetL0DataType<BType, true>::Type;
    using BiasType = BiasType_;
    using DispatchPolicy = DispatchPolicy_;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    uint64_t m_;
    uint64_t n_;
    uint64_t k_;
    uint64_t l1BufNum_{1};
    uint64_t kL1Iter_{0};
    uint64_t kL1_{1};
    uint64_t scaleKL1_{1};
    uint64_t baseM_{16};
    uint64_t baseN_{16};
    uint64_t baseK_{16};
    bool isBias_{false};
    static constexpr CubeFormat formatB = TagToFormat<LayoutB>::format;
    static constexpr bool transA = TagToTrans<LayoutA>::value;
    static constexpr bool transB = TagToTrans<LayoutB>::value;
    constexpr static uint64_t HALF_L0_SIZE = L0A_SIZE / DOUBLE_BUFFER_COUNT / sizeof(AType);
    constexpr static uint64_t HALF_L0C_SIZE = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT / sizeof(float);
    constexpr static int32_t C0_SIZE = AscendC::AuxGetC0Size<AType>();
    constexpr static int32_t BIAS_C0 = AscendC::AuxGetC0Size<BiasType>();
    constexpr static uint64_t BLOCK_CUBE = 16UL;
    constexpr static uint64_t BLOCK_REDUCE_CUBE = 32UL;
    constexpr static uint64_t MXFP_GROUP_SIZE = 32UL;
    constexpr static uint64_t MXFP_DIVISOR_SIZE = 64UL;
    constexpr static uint64_t MXFP_MULTI_BASE_SIZE = 2;
    constexpr static uint64_t SCALE_BUFFER_NUM = 2;
    // Set unitflag state: 3 = final accumulation, 2 = non-final accumulation
    constexpr static uint32_t FINAL_ACCUMULATION = 3;
    constexpr static uint32_t NON_FINAL_ACCUMULATION = 2;
    uint64_t abL1LoopCnt_{0};
    uint64_t scaleLoopCnt_{0};
    uint64_t l0PingPong_{0};
    uint64_t l0cPingPong_{0};
    bool enableL0cPingPong_{false};

    struct Params {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR biasGmAddr{nullptr};
        GM_ADDR pertokenScaleGmAddr{nullptr};
        GM_ADDR scaleGmAddr{nullptr};
    };

    struct L1Params {
        uint64_t kL1;
        uint64_t scaleKL1;
        uint64_t l1BufNum;
    };

    __aicore__ inline BlockMmadMx()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(INPUT_BUFFER_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(INPUT_BUFFER_FLAG_1);
        AscendC::SetMMLayoutTransform(true); // true means column first when fixpipe_l0c2out
    }

    __aicore__ inline ~BlockMmadMx()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(INPUT_BUFFER_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(INPUT_BUFFER_FLAG_1);
        AscendC::SetMMLayoutTransform(false); // false means row first when fixpipe_l0c2out
    }

public:
    __aicore__ inline void Init(const TupleShape &problemShape, const BlockShape &l0TileShape,
                                const L1Params &l1Params, bool isBias, bool dbL0C)
    {
        m_ = Get<IDX_M_IDX>(problemShape);
        n_ = Get<IDX_N_IDX>(problemShape);
        k_ = Get<IDX_K_IDX>(problemShape);
        kL1_ = l1Params.kL1;
        scaleKL1_ = l1Params.scaleKL1;
        baseM_ = Get<IDX_M_IDX>(l0TileShape);
        baseN_ = Get<IDX_N_IDX>(l0TileShape);
        baseK_ = Get<IDX_K_IDX>(l0TileShape);
        isBias_ = isBias;
        l1BufNum_ = l1Params.l1BufNum;
        enableL0cPingPong_ = dbL0C;
        bL1OneBuffer_ = baseN_ * kL1_;
        scaleBL1OneBuffer_ = baseN_ * Cmct::Gemm::CeilDiv(scaleKL1_, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        if (isBias_) {
            biasL1OneBuffer_ = baseN_ * sizeof(BiasType);
        }
        aL1OneBuffer_ = baseM_ * Cmct::Gemm::Align(kL1_, MXFP_DIVISOR_SIZE);
        scaleAL1OneBuffer_ = baseM_ * Cmct::Gemm::CeilDiv(scaleKL1_, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        for (int32_t bufferId = 0; bufferId < l1BufNum_; bufferId++) {
            // 2 buffer: L1 space is : A0|B0|AScale0|BScale0|bias0|...|A1|B1|AScale1|BScale1|bias1|...
            // 4 buffer: L1 space is : A0A2|B0B2|AScale0|BScale0|bias0|...|A1A3|B1B3|AScale1|BScale1|bias1|...
            uint64_t l1Offset = (AscendC::TOTAL_L1_SIZE >> 1) * (bufferId & 1);
            l1BufferAOffset_[bufferId] = l1Offset + aL1OneBuffer_ * (bufferId >> 1);
            l1BufferBOffset_[bufferId] =
                l1Offset + aL1OneBuffer_ * (l1BufNum_ >> 1) + bL1OneBuffer_ * (bufferId >> 1);
        }
        for (int32_t bufferId = 0; bufferId < SCALE_BUFFER_NUM; bufferId++) {
            l1BufferScaleAOffset_[bufferId] = l1BufferBOffset_[bufferId] + bL1OneBuffer_ * (l1BufNum_ >> 1);
            l1BufferScaleBOffset_[bufferId] = l1BufferScaleAOffset_[bufferId] + scaleAL1OneBuffer_;
            l1BufferBiasOffset_[bufferId] = l1BufferScaleBOffset_[bufferId] + scaleBL1OneBuffer_;
        }
        kL1Iter_ = CeilDiv(k_, kL1_);
    }

    __aicore__ inline void InitA1(const AscendC::LocalTensor<AType> &al1Local, TileL1L0Param &tileL1L0Param)
    {
        AscendC::LocalTensor<half> al1LocalHalf = al1Local.template ReinterpretCast<half>();
        AscendC::InitConstValueParams<half> initConstValueParams;
        uint64_t offset = 0;
        if constexpr (!transA) {
            // nd2nz pading to 64 align
            if (tileL1L0Param.curPadAKL1 - tileL1L0Param.curGmAKL1 < BLOCK_REDUCE_CUBE) {
                return;
            }
            // pad m1, m0, 16 for half
            initConstValueParams.repeatTimes = 1;
            initConstValueParams.blockNum = tileL1L0Param.curAlignM;
            initConstValueParams.dstGap = 0;
            initConstValueParams.initValue = 0;
            uint64_t kAlign = Cmct::Gemm::CeilDiv(tileL1L0Param.curGmAKL1, C0_SIZE) * AscendC::BLOCK_CUBE;
            offset = tileL1L0Param.curAlignM * kAlign;
        } else {
            if (tileL1L0Param.curPadAKL1 == tileL1L0Param.curGmAKL1) {
                return;
            }
            uint64_t m1 = Cmct::Gemm::CeilDiv(tileL1L0Param.curAlignM, C0_SIZE);
            offset = tileL1L0Param.curGmAKL1 * AscendC::BLOCK_CUBE;
            initConstValueParams.repeatTimes = m1;
            initConstValueParams.blockNum = tileL1L0Param.curPadAKL1 - tileL1L0Param.curGmAKL1;
            initConstValueParams.dstGap = tileL1L0Param.curGmAKL1;
            initConstValueParams.initValue = 0;
        }
        AscendC::InitConstValue(al1LocalHalf[offset], initConstValueParams);
    }

    __aicore__ inline void InitB1(const AscendC::LocalTensor<BType> &bl1Local, TileL1L0Param &tileL1L0Param)
    {
        // Equivalent to curKL1 % MXFP_DIVISOR_SIZE
        AscendC::LocalTensor<half> bl1LocalHalf = bl1Local.template ReinterpretCast<half>();
        AscendC::InitConstValueParams<half> initConstValueParams;
        uint64_t offset = 0;
        if constexpr (transB) {
            // nd2nz pading to 64 align
            if (tileL1L0Param.curPadBKL1 - tileL1L0Param.curGmBKL1 < BLOCK_REDUCE_CUBE) {
                return;
            }
            // pad n1, n0, 16 for half
            initConstValueParams.repeatTimes = 1;
            initConstValueParams.blockNum = tileL1L0Param.curAlignN;
            initConstValueParams.dstGap = 0;
            initConstValueParams.initValue = 0;
            uint64_t kAlign = Cmct::Gemm::CeilDiv(tileL1L0Param.curGmBKL1, C0_SIZE) * AscendC::BLOCK_CUBE;
            offset = tileL1L0Param.curAlignN * kAlign;
        } else {
            if (tileL1L0Param.curPadBKL1 == tileL1L0Param.curGmBKL1) {
                return;
            }
            // when format of B is NZ, we reuse code for ND even though we initialize unnecessary extra space
            uint64_t n1 = Cmct::Gemm::CeilDiv(tileL1L0Param.curAlignN, C0_SIZE);
            offset = tileL1L0Param.curGmBKL1 * AscendC::BLOCK_CUBE;
            initConstValueParams.repeatTimes = n1;
            initConstValueParams.blockNum = tileL1L0Param.curPadBKL1 - tileL1L0Param.curGmBKL1;
            initConstValueParams.dstGap = tileL1L0Param.curGmBKL1;
            initConstValueParams.initValue = 0;
        }
        AscendC::InitConstValue(bl1LocalHalf[offset], initConstValueParams);
    }

    __aicore__ inline void Iterate(TileL1L0Param &tileL1L0Param, uint64_t l1Iter, uint64_t l1BufId,
                                   uint64_t scaleL1BufId, AscendC::LocalTensor<float> &tensorL0C)
    {
        uint64_t kL0Iter = Cmct::Gemm::CeilDiv(tileL1L0Param.curGmBKL1, baseK_);
        for (uint16_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
            tileL1L0Param.curKL0 = (iter1 * baseK_ + baseK_ > tileL1L0Param.curPadBKL1) ? (tileL1L0Param.curPadBKL1 - iter1 * baseK_) : baseK_;
            // Load data to L0 and open DB
            uint64_t l0Offset = HALF_L0_SIZE * (l0PingPong_ & 0x1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0PingPong_ & 0x1);

            // A, B L1->L0
            auto layoutAL0 = MakeNZLayout<AType>(tileL1L0Param.curM, tileL1L0Param.curKL0);
            auto layoutBL0 = MakeZNLayout<BType>(tileL1L0Param.curKL0, tileL1L0Param.curN);
            auto tensorAL0 = MakeTensor(MakeL0AmemPtr((__ca__ AType *)l0Offset), layoutAL0);
            auto tensorBL0 = MakeTensor(MakeL0BmemPtr((__cb__ BType *)l0Offset), layoutBL0);
            Copy(CopyAtom<CopyTraits<CopyL12L0, LoadDataTraitDefault>>{}, tensorAL0, tensorAL1, AscendC::Te::MakeCoord(0, iter1 * baseK_));
            Copy(CopyAtom<CopyTraits<CopyL12L0, LoadDataTraitDefault>>{}, tensorBL0, tensorBL1, AscendC::Te::MakeCoord(iter1 * baseK_, 0));

            // scaleA, scaleB L1->L0
            auto layoutScaleAL0 = MakeZZLayout<fp8_e8m0_t>(tileL1L0Param.curM, Cmct::Gemm::CeilDiv(tileL1L0Param.curKL0, MXFP_DIVISOR_SIZE));
            auto layoutScaleBL0 = MakeNNLayout<fp8_e8m0_t>(Cmct::Gemm::CeilDiv(tileL1L0Param.curKL0, MXFP_DIVISOR_SIZE), tileL1L0Param.curN);
            auto tensorScaleAL0 = MakeTensor(MakeL0AmemPtr((__ca__ fp8_e8m0_t *)l0Offset + tileL1L0Param.curM * tileL1L0Param.curKL0 * sizeof(AType)), layoutScaleAL0);
            auto tensorScaleBL0 = MakeTensor(MakeL0BmemPtr((__cb__ fp8_e8m0_t *)l0Offset + tileL1L0Param.curKL0 * tileL1L0Param.curN * sizeof(BType)), layoutScaleBL0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + (scaleL1BufId));
            // TODO
            Copy(CopyAtom<CopyTraits<CopyL12L0, LoadDataTraitDefault>>{}, tensorScaleAL0, tensorScaleAL1, AscendC::Te::MakeCoord(0, 0));
            Copy(CopyAtom<CopyTraits<CopyL12L0, LoadDataTraitDefault>>{}, tensorScaleBL0, tensorScaleBL1, AscendC::Te::MakeCoord(0, 0));

            // bias L1->L0
            auto layoutBiasL0 = MakeNZLayout<BiasType>(1, tileL1L0Param.curN);
            // TODO
            auto tensorBiasL0 = MakeTensor(MakeBTmemPtr((BiasType *)baseN_ * biasBufId_ ), layoutBiasL0);
            if (NeedBias(l1Iter, iter1)) {
                Copy(CopyAtom<CopyTraits<CopyL12L0, LoadDataTraitDefault>>{}, tensorBiasL0, tensorBiasL1, AscendC::Te::MakeCoord(0, 0));
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & 0x1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & 0x1);
            tileMmad(tensorL0C, tensorAL0, tensorBL0, tensorBiasL0, NeedBias(l1Iter, iter1));
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0PingPong_ & 0x1);
            l0PingPong_++;
        }
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<AType> aGlobal,
                                      AscendC::GlobalTensor<BType> bGlobal,
                                      AscendC::GlobalTensor<fp8_e8m0_t> scaleAGlobal,
                                      AscendC::GlobalTensor<fp8_e8m0_t> scaleBGlobal,
                                      AscendC::GlobalTensor<BiasType> biasGlobal,
                                      AscendC::GlobalTensor<CType> cGlobal,
                                      BlockShape singleShape)
    {
        TileL1L0Param tileL1L0Param;
        tileL1L0Param.curM = Get<IDX_M_TILEIDX>(singleShape);
        tileL1L0Param.curN = Get<IDX_N_TILEIDX>(singleShape);
        uint64_t l0cOffset = (l0cPingPong_ & 1) * HALF_L0C_SIZE;
        auto layoutL0C = MakeL0CLayout(tileL1L0Param.curM, tileL1L0Param.curN);
        auto tensorL0C = MakeTensor(MakeL0CmemPtr((__cc__ float *)l0cOffset), layoutL0C);
        for (uint64_t iter0 = 0; iter0 < kL1Iter_; ++iter0) {
            uint64_t l1BufId = abL1LoopCnt_ & (l1BufNum_ - 1);
            uint64_t scaleL1BufId = scaleLoopCnt_ & 1;
            tileL1L0Param.curGmBKL1 = (iter0 + 1 == kL1Iter_) ? (k_ - iter0 * kL1_) : kL1_;
            tileL1L0Param.curPadBKL1 = Cmct::Gemm::CeilAlign(tileL1L0Param.curGmBKL1, MXFP_DIVISOR_SIZE);
            tileL1L0Param.curGmAKL1 = tileL1L0Param.curGmBKL1;
            tileL1L0Param.curPadAKL1 = tileL1L0Param.curPadBKL1;  // pad to 64 align
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);

            // A, B GM->L1
            auto layoutAL1 = MakeNZLayout<AType>(tileL1L0Param.curM, tileL1L0Param.curPadAKL1);
            auto layoutBL1 = MakeZNLayout<BType>(tileL1L0Param.curPadBKL1, tileL1L0Param.curN);
            tensorAL1 = MakeTensor(MakeL1memPtr((__cbuf__ AType *)l1BufferAOffset_[l1BufId]), layoutAL1);
            tensorBL1 = MakeTensor(MakeL1memPtr((__cbuf__ BType *)l1BufferBOffset_[l1BufId]), layoutBL1);
            InitA1(tensorAL1, tileL1L0Param);
            InitB1(tensorBL1, tileL1L0Param);
            Copy(CopyAtom<CopyTraits<CopyGM2L1, DataCopyTraitDefault>>{}, tensorAL1, aGlobal, AscendC::Te::MakeCoord(0, iter0 * kL1_));
            Copy(CopyAtom<CopyTraits<CopyGM2L1, DataCopyTraitDefault>>{}, tensorBL1, bGlobal, AscendC::Te::MakeCoord(iter0 * kL1_, 0));

            // scaleA, scaleB GM->L1
            if (iter0 % (scaleKL1_ / kL1_) == 0) {
                auto layoutScaleAL1 = MakeZZLayout<fp8_e8m0_t>(tileL1L0Param.curM, Cmct::Gemm::CeilDiv(tileL1L0Param.curPadAKL1, MXFP_DIVISOR_SIZE));
                auto layoutScaleBL1 = MakeNNLayout<fp8_e8m0_t>(Cmct::Gemm::CeilDiv(tileL1L0Param.curPadAKL1, MXFP_DIVISOR_SIZE), tileL1L0Param.curN);
                tensorScaleAL1 = MakeTensor(MakeL1memPtr((__cbuf__ fp8_e8m0_t *)l1BufferScaleAOffset_[scaleL1BufId]), layoutScaleAL1);
                tensorScaleBL1 = MakeTensor(MakeL1memPtr((__cbuf__ fp8_e8m0_t *)l1BufferScaleBOffset_[scaleL1BufId]), layoutScaleBL1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + (scaleL1BufId));
                Copy(CopyAtom<CopyTraits<CopyGM2L1, DataCopyTraitDefault>>{}, tensorScaleAL1, scaleAGlobal, AscendC::Te::MakeCoord(0, iter0 * scaleKL1_));
                Copy(CopyAtom<CopyTraits<CopyGM2L1, DataCopyTraitDefault>>{}, tensorScaleBL1, scaleBGlobal, AscendC::Te::MakeCoord(iter0 * scaleKL1_, 0));
            }

            // bias GM->L1
            biasBufId_ = abL1LoopCnt_ & 1;
            if (isBias_ && iter0 == 0) {
                auto layoutBiasL1 = MakeNDLayout<BiasType>(1, tileL1L0Param.curN);
                tensorBiasL1 = MakeTensor(MakeL1memPtr((__cbuf__ BiasType *)l1BufferBiasOffset_[biasBufId_] / sizeof(BiasType)), layoutBiasL1);
                Copy(CopyAtom<CopyTraits<CopyGM2L1, DataCopyTraitDefault>>{}, tensorBiasL1, biasGlobal, AscendC::Te::MakeCoord(0, 0));
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);

            Iterate(tileL1L0Param, iter0, l1BufId, scaleL1BufId, tensorL0C);

            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            if ((iter0 + 1) % (scaleKL1_ / kL1_) == 0 || iter0 == kL1Iter_ - 1) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + (scaleL1BufId));
                scaleLoopCnt_++;
            }
            abL1LoopCnt_++;
        }
        // C L0C->GM
        Copy(CopyAtom<CopyTraits<CopyL0C2GM, FixpipeTraitDefault>>{}, cGlobal, tensorL0C, AscendC::Te::MakeCoord(0, 0));
        if (enableL0cPingPong_) {
            l0cPingPong_++;
        }
    }

private:
    __aicore__ inline bool NeedBias(uint64_t kIter0, uint64_t kIter1)
    {
        return isBias_ && kIter0 == 0 && kIter1 == 0;
    }

private:
    constexpr static uint16_t SCALE_BUFFER_FLAG_0 = 4;
    constexpr static uint16_t SCALE_BUFFER_FLAG_1 = 5;
    uint16_t biasBufId_ = 0;
    uint64_t biasL1OneBuffer_ = 0UL;
    uint64_t aL1OneBuffer_ = 0UL;
    uint64_t bL1OneBuffer_ = 0UL;
    uint64_t scaleAL1OneBuffer_ = 0UL;
    uint64_t scaleBL1OneBuffer_ = 0UL;
    uint64_t l1BufferAOffset_[4] = {0UL}; // default 4 buffer
    uint64_t l1BufferBOffset_[4] = {0UL}; // default 4 buffer
    uint64_t l1BufferScaleAOffset_[2] = {0UL}; // default 2 buffer
    uint64_t l1BufferScaleBOffset_[2] = {0UL}; // default 2 buffer
    uint64_t l1BufferBiasOffset_[2] = {0UL}; // default 2 buffer
    AscendC::LocalTensor<AType> tensorAL1;
    AscendC::LocalTensor<BType> tensorBL1;
    AscendC::LocalTensor<BiasType> tensorBiasL1;
    AscendC::LocalTensor<fp8_e8m0_t> tensorScaleAL1;
    AscendC::LocalTensor<fp8_e8m0_t> tensorScaleBL1;
};
}  // namespace Block
}  // namespace Gemm
}  // namespace Cmct

#endif

