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
 * \file block_mmad_mx.h
 * \brief
 */

#pragma once
#include "../utils/layout_utils.h"
#include "../utils/common_utils.h"
#include "../utils/quant_batch_matmul_constant.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"
#include "..//tile/tile_copy.h"

namespace Cmct {
namespace Gemm {
namespace Block {
using namespace AscendC;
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
    uint32_t scaleKTileCnt_{1};
    bool isBias_{false};
    constexpr static uint64_t ConstLog2(uint64_t value)
    {
        return value <= 1UL ? 0UL : 1UL + ConstLog2(value >> 1);
    }

    static constexpr bool IS_FP4 = AscendC::IsSameType<AType, fp4x2_e2m1_t>::value;
    constexpr static int32_t C0_SIZE = AscendC::AuxGetC0Size<AType>();
    constexpr static int32_t BIAS_C0 = AscendC::AuxGetC0Size<BiasType>();
    static constexpr uint64_t C0_SIZE_SHIFT = ConstLog2(static_cast<uint64_t>(C0_SIZE));
    static constexpr uint64_t C0_SIZE_MASK = static_cast<uint64_t>(C0_SIZE) - 1UL;
    static constexpr uint64_t BIAS_C0_SHIFT = ConstLog2(static_cast<uint64_t>(BIAS_C0));
    static constexpr uint64_t BIAS_C0_MASK = static_cast<uint64_t>(BIAS_C0) - 1UL;
    static constexpr uint64_t BIAS_TYPE_SIZE_SHIFT = ConstLog2(sizeof(BiasType));
    static constexpr uint64_t FP4_PACK_SHIFT = 1UL;
    static constexpr uint64_t MIN_STEP = IS_FP4 ? B4_MIN_STEP : B8_MIN_STEP;
    static constexpr uint64_t MIN_STEP_SHIFT = ConstLog2(MIN_STEP);
    static constexpr uint64_t MIN_STEP_MASK = MIN_STEP - 1UL;
    constexpr static uint64_t DOUBLE_BUFFER_SHIFT = 1UL;
    constexpr static uint64_t FLOAT_TYPE_SIZE_SHIFT = ConstLog2(sizeof(float));
    constexpr static uint64_t HALF_L0_SIZE = L0A_SIZE >> DOUBLE_BUFFER_SHIFT;
    static constexpr uint64_t L0_PING_PONG_SIZE = IS_FP4 ? (HALF_L0_SIZE << FP4_PACK_SHIFT) : HALF_L0_SIZE;
    static constexpr uint64_t L0_PING_PONG_SIZE_SHIFT = ConstLog2(L0_PING_PONG_SIZE);
    static constexpr CubeFormat formatB = TagToFormat<LayoutB>::format;
    static constexpr bool transA = TagToTrans<LayoutA>::value;
    static constexpr bool transB = TagToTrans<LayoutB>::value;
    constexpr static uint64_t HALF_L0C_SIZE =
        (AscendC::TOTAL_L0C_SIZE >> DOUBLE_BUFFER_SHIFT) >> FLOAT_TYPE_SIZE_SHIFT;
    constexpr static uint64_t HALF_L0C_SIZE_SHIFT = ConstLog2(HALF_L0C_SIZE);
    constexpr static uint64_t BLOCK_CUBE = 16UL;
    constexpr static uint64_t BLOCK_CUBE_SHIFT = ConstLog2(BLOCK_CUBE);
    constexpr static uint64_t BLOCK_CUBE_MASK = BLOCK_CUBE - 1UL;
    constexpr static uint64_t BLOCK_REDUCE_CUBE = 32UL;
    constexpr static uint64_t MXFP_GROUP_SIZE = 32UL;
    constexpr static uint64_t MXFP_GROUP_SHIFT = ConstLog2(MXFP_GROUP_SIZE);
    constexpr static uint64_t MXFP_DIVISOR_SIZE = 64UL;
    constexpr static uint64_t MXFP_DIVISOR_SHIFT = ConstLog2(MXFP_DIVISOR_SIZE);
    constexpr static uint64_t MXFP_DIVISOR_MASK = MXFP_DIVISOR_SIZE - 1UL;
    constexpr static uint64_t MXFP_MULTI_BASE_SIZE = 2;
    constexpr static uint64_t MXFP_MULTI_BASE_SHIFT = ConstLog2(MXFP_MULTI_BASE_SIZE);
    constexpr static uint64_t SCALE_BUFFER_NUM = 2;
    constexpr static uint64_t SCALE_BUFFER_MASK = SCALE_BUFFER_NUM - 1UL;
    constexpr static uint64_t PING_PONG_MASK = 1UL;
    constexpr static uint64_t EVEN_FACTOR = 2UL;
    constexpr static uint64_t EVEN_FACTOR_MASK = EVEN_FACTOR - 1UL;
    constexpr static uint64_t BIAS_COPY_ALIGN =
        static_cast<uint64_t>(BIAS_C0) >= BLOCK_CUBE ? 1UL : (BLOCK_CUBE >> BIAS_C0_SHIFT);
    constexpr static uint64_t BIAS_COPY_ALIGN_MASK = BIAS_COPY_ALIGN - 1UL;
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

    __aicore__ inline static uint64_t CeilDivByPow2(uint64_t value, uint64_t mask, uint64_t shift)
    {
        return (value + mask) >> shift;
    }

    __aicore__ inline static uint64_t AlignByPow2(uint64_t value, uint64_t mask)
    {
        return (value + mask) & ~mask;
    }

    __aicore__ inline static uint64_t CeilDivByC0(uint64_t value)
    {
        return CeilDivByPow2(value, C0_SIZE_MASK, C0_SIZE_SHIFT);
    }

    __aicore__ inline static uint64_t AlignByC0(uint64_t value)
    {
        return AlignByPow2(value, C0_SIZE_MASK);
    }

    __aicore__ inline static uint64_t CeilDivByBlockCube(uint64_t value)
    {
        return CeilDivByPow2(value, BLOCK_CUBE_MASK, BLOCK_CUBE_SHIFT);
    }

    __aicore__ inline static uint64_t AlignByBlockCube(uint64_t value)
    {
        return AlignByPow2(value, BLOCK_CUBE_MASK);
    }

    __aicore__ inline static uint64_t CeilDivByMxfp(uint64_t value)
    {
        return CeilDivByPow2(value, MXFP_DIVISOR_MASK, MXFP_DIVISOR_SHIFT);
    }

    __aicore__ inline static uint64_t AlignByMxfp(uint64_t value)
    {
        return AlignByPow2(value, MXFP_DIVISOR_MASK);
    }

    __aicore__ inline static uint64_t CeilDivByMinStep(uint64_t value)
    {
        return CeilDivByPow2(value, MIN_STEP_MASK, MIN_STEP_SHIFT);
    }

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
        scaleKTileCnt_ = static_cast<uint32_t>(scaleKL1_ / kL1_);
        isBias_ = isBias;
        l1BufNum_ = l1Params.l1BufNum;
        enableL0cPingPong_ = dbL0C;
        bL1OneBuffer_ = baseN_ * kL1_;
        scaleBL1OneBuffer_ = (baseN_ * CeilDivByMxfp(scaleKL1_)) << MXFP_MULTI_BASE_SHIFT;
        if (isBias_) {
            biasL1OneBuffer_ = baseN_ << BIAS_TYPE_SIZE_SHIFT;
        }
        if constexpr (DispatchPolicy::fullLoadMode == 0) {
            aL1OneBuffer_ = baseM_ * AlignByMxfp(kL1_);
            scaleAL1OneBuffer_ = (baseM_ * CeilDivByMxfp(scaleKL1_)) << MXFP_MULTI_BASE_SHIFT;
            for (int32_t bufferId = 0; bufferId < l1BufNum_; bufferId++) {
                // 2 buffer: L1 space is : A0|B0|AScale0|BScale0|bias0|...|A1|B1|AScale1|BScale1|bias1|...
                // 4 buffer: L1 space is : A0A2|B0B2|AScale0|BScale0|bias0|...|A1A3|B1B3|AScale1|BScale1|bias1|...
                // For B8, l1Offset represents byte count; for B4, l1Offset represents element count
                uint64_t l1Offset = IS_FP4 
                    ? AscendC::TOTAL_L1_SIZE * (bufferId & PING_PONG_MASK)
                    : (AscendC::TOTAL_L1_SIZE >> DOUBLE_BUFFER_SHIFT) * (bufferId & PING_PONG_MASK);
                l1BufferAOffset_[bufferId] = l1Offset + aL1OneBuffer_ * (bufferId >> DOUBLE_BUFFER_SHIFT);
                l1BufferBOffset_[bufferId] =
                    l1Offset + aL1OneBuffer_ * (l1BufNum_ >> DOUBLE_BUFFER_SHIFT) +
                    bL1OneBuffer_ * (bufferId >> DOUBLE_BUFFER_SHIFT);
            }
            #pragma unroll
            for (int32_t bufferId = 0; bufferId < SCALE_BUFFER_NUM; bufferId++) {
                // l1BufferScaleAOffset_[bufferId]: byte count when B8, element count when B4
                l1BufferScaleAOffset_[bufferId] = IS_FP4
                    ? ((l1BufferBOffset_[bufferId] + bL1OneBuffer_ * (l1BufNum_ >> DOUBLE_BUFFER_SHIFT)) >>
                       FP4_PACK_SHIFT)
                    : (l1BufferBOffset_[bufferId] + bL1OneBuffer_ * (l1BufNum_ >> DOUBLE_BUFFER_SHIFT));
                l1BufferScaleBOffset_[bufferId] = l1BufferScaleAOffset_[bufferId] + scaleAL1OneBuffer_;
                l1BufferBiasOffset_[bufferId] = l1BufferScaleBOffset_[bufferId] + scaleBL1OneBuffer_;
            }
        } else {
            uint64_t mAlign = transA ? AlignByC0(baseM_) : AlignByBlockCube(baseM_);
            uint64_t kAlign = AlignByMxfp(k_);
            aL1OneBuffer_ = mAlign * kAlign;
            scaleAL1OneBuffer_ = (baseM_ * CeilDivByMxfp(k_)) << MXFP_MULTI_BASE_SHIFT;
            // 2 buffer: L1 space is : B0|BScale0|bias0|A|AScale|...|B1|BScale1|bias1|
            // 4 buffer: L1 space is : B0B2|BScale0|bias0|A|AScale|...|B1B3|BScale1|bias1|...
            // l1BufferAOffset_[0]: byte count when B8, element count when B4
            // l1BufferScaleAOffset_[0]: byte count when B8, element count when B4
            l1BufferAOffset_[0] = IS_FP4
                ? (bL1OneBuffer_ * (l1BufNum_ >> DOUBLE_BUFFER_SHIFT) +
                   ((scaleBL1OneBuffer_ + biasL1OneBuffer_) << MXFP_MULTI_BASE_SHIFT))
                : (bL1OneBuffer_ * (l1BufNum_ >> DOUBLE_BUFFER_SHIFT) + scaleBL1OneBuffer_ + biasL1OneBuffer_);
            l1BufferScaleAOffset_[0] = IS_FP4
                ? ((l1BufferAOffset_[0] + aL1OneBuffer_) >> FP4_PACK_SHIFT)
                : (l1BufferAOffset_[0] + aL1OneBuffer_);
            // b1Offset: byte count when B8, element count when B4
            uint64_t b1Offset =
                l1BufferScaleAOffset_[0] + scaleAL1OneBuffer_ >= (AscendC::TOTAL_L1_SIZE >> DOUBLE_BUFFER_SHIFT)
                    ? l1BufferScaleAOffset_[0] + scaleAL1OneBuffer_
                    : (AscendC::TOTAL_L1_SIZE >> DOUBLE_BUFFER_SHIFT);
            if constexpr (IS_FP4) {
                b1Offset <<= FP4_PACK_SHIFT;
            }
            for (int32_t bufferId = 0; bufferId < l1BufNum_; bufferId++) {
                l1BufferBOffset_[bufferId] =
                    b1Offset * (bufferId & PING_PONG_MASK) +
                    bL1OneBuffer_ * (bufferId >> DOUBLE_BUFFER_SHIFT);
            }
            #pragma unroll
            for (int32_t bufferId = 0; bufferId < SCALE_BUFFER_NUM; bufferId++) {
                // l1BufferScaleBOffset_[bufferId]: byte count when B8, element count when B4
                l1BufferScaleBOffset_[bufferId] = IS_FP4 ?
                    ((l1BufferBOffset_[bufferId] + bL1OneBuffer_ * (l1BufNum_ >> DOUBLE_BUFFER_SHIFT)) >>
                     FP4_PACK_SHIFT)
                    : (l1BufferBOffset_[bufferId] + bL1OneBuffer_ * (l1BufNum_ >> DOUBLE_BUFFER_SHIFT));
                l1BufferBiasOffset_[bufferId] = l1BufferScaleBOffset_[bufferId] + scaleBL1OneBuffer_;
            }
        }
        kL1Iter_ = CeilDiv(k_, kL1_);
    }

    __aicore__ inline void CopyInA1(const AscendC::GlobalTensor<AType> &aGlobal,
        const AscendC::LocalTensor<AType> &al1Local, const TileL1L0Param &tileL1L0Param)
    {
        AscendC::Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = transA ? tileL1L0Param.curGmAKL1 : tileL1L0Param.curM;
        nd2nzParams.dValue = transA ? tileL1L0Param.curM : tileL1L0Param.curGmAKL1;
        if constexpr (IS_FP4) {
            nd2nzParams.dValue = nd2nzParams.dValue >> FP4_PACK_SHIFT;
        }
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = transA ? m_ : k_;
        if constexpr (IS_FP4) {
            nd2nzParams.srcDValue = nd2nzParams.srcDValue >> FP4_PACK_SHIFT;
        }
        nd2nzParams.dstNzC0Stride = transA ? tileL1L0Param.curPadAKL1 : tileL1L0Param.curAlignM;
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        AscendC::DataCopy(al1Local, aGlobal, nd2nzParams);
    }

    __aicore__ inline void CopyInB1(const AscendC::GlobalTensor<BType> &bGlobal,
        const AscendC::LocalTensor<BType> &bl1Local, const TileL1L0Param &tileL1L0Param)
    {
        AscendC::Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = transB ? tileL1L0Param.curN : tileL1L0Param.curGmBKL1;
        nd2nzParams.dValue = transB ? tileL1L0Param.curGmBKL1 : tileL1L0Param.curN;
        if constexpr (IS_FP4) {
            nd2nzParams.dValue = nd2nzParams.dValue >> FP4_PACK_SHIFT;
        }
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = transB ? k_ : n_;
        if constexpr (IS_FP4) {
            nd2nzParams.srcDValue = nd2nzParams.srcDValue >> FP4_PACK_SHIFT;
        }
        nd2nzParams.dstNzC0Stride = transB ? tileL1L0Param.curAlignN : tileL1L0Param.curPadBKL1;
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        AscendC::DataCopy(bl1Local, bGlobal, nd2nzParams);
    }

    __aicore__ inline void CopyInB1WeightNz(const AscendC::GlobalTensor<BType> &bGlobal,
                                            const AscendC::LocalTensor<BType> &bl1Local,
                                            const TileL1L0Param &tileL1L0Param)
    {
        AscendC::DataCopyExtParams dataCopyParams;
        AscendC::DataCopyPadExtParams<uint8_t> padParams;
        if constexpr (transB) {
            dataCopyParams.blockCount = CeilDivByC0(tileL1L0Param.curGmBKL1);
            dataCopyParams.blockLen = tileL1L0Param.curAlignN << C0_SIZE_SHIFT;
            if constexpr (IS_FP4) {
                dataCopyParams.blockLen = dataCopyParams.blockLen >> FP4_PACK_SHIFT;
            }
            dataCopyParams.srcStride = (AlignByBlockCube(n_) - tileL1L0Param.curAlignN) << C0_SIZE_SHIFT;
            if constexpr (IS_FP4) {
                dataCopyParams.srcStride = dataCopyParams.srcStride >> FP4_PACK_SHIFT;
            }
            dataCopyParams.dstStride = 0;
        } else {
            uint64_t curGmBKL1NZ = AlignByBlockCube(tileL1L0Param.curGmBKL1);
            dataCopyParams.blockCount = tileL1L0Param.curAlignN >> C0_SIZE_SHIFT;
            dataCopyParams.blockLen = curGmBKL1NZ << C0_SIZE_SHIFT;
            if constexpr (IS_FP4) {
                dataCopyParams.blockLen = dataCopyParams.blockLen >> FP4_PACK_SHIFT;
            }
            dataCopyParams.srcStride = (AlignByBlockCube(k_) - curGmBKL1NZ) << C0_SIZE_SHIFT;
            if constexpr (IS_FP4) {
                dataCopyParams.srcStride = dataCopyParams.srcStride >> FP4_PACK_SHIFT;
            }
            dataCopyParams.dstStride = tileL1L0Param.curPadBKL1 - curGmBKL1NZ;
        }
        AscendC::DataCopyPad(bl1Local.template ReinterpretCast<uint8_t>(),
            bGlobal.template ReinterpretCast<uint8_t>(), dataCopyParams, padParams);
    }

    __aicore__ inline void InitA1(const AscendC::LocalTensor<AType> &al1Local,
                                  const TileL1L0Param &tileL1L0Param)
    {
        AscendC::InitConstValueParams<half> initConstValueParams;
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
            AscendC::InitConstValue(al1Local.template ReinterpretCast<half>()[
                tileL1L0Param.curAlignM *
                (CeilDivByC0(tileL1L0Param.curGmAKL1) << BLOCK_CUBE_SHIFT)],
                initConstValueParams);
        } else {
            if (tileL1L0Param.curPadAKL1 == tileL1L0Param.curGmAKL1) {
                return;
            }
            initConstValueParams.repeatTimes = CeilDivByC0(tileL1L0Param.curAlignM);
            initConstValueParams.blockNum = tileL1L0Param.curPadAKL1 - tileL1L0Param.curGmAKL1;
            initConstValueParams.dstGap = tileL1L0Param.curGmAKL1;
            initConstValueParams.initValue = 0;
            AscendC::InitConstValue(al1Local.template ReinterpretCast<half>()[
                tileL1L0Param.curGmAKL1 << BLOCK_CUBE_SHIFT], initConstValueParams);
        }
    }

    __aicore__ inline void InitB1(const AscendC::LocalTensor<BType> &bl1Local,
                                  const TileL1L0Param &tileL1L0Param)
    {
        // Equivalent to curKL1 % MXFP_DIVISOR_SIZE
        AscendC::InitConstValueParams<half> initConstValueParams;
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
            AscendC::InitConstValue(bl1Local.template ReinterpretCast<half>()[
                tileL1L0Param.curAlignN *
                (CeilDivByC0(tileL1L0Param.curGmBKL1) << BLOCK_CUBE_SHIFT)],
                initConstValueParams);
        } else {
            if constexpr (formatB == CubeFormat::NZ) {
                if (tileL1L0Param.curPadBKL1 == AlignByBlockCube(tileL1L0Param.curGmBKL1)) {
                    return;
                }
            } else {
                if (tileL1L0Param.curPadBKL1 == tileL1L0Param.curGmBKL1) {
                    return;
                }
            }
            // when format of B is NZ, we reuse code for ND even though we initialize unnecessary extra space
            initConstValueParams.repeatTimes = CeilDivByC0(tileL1L0Param.curAlignN);
            initConstValueParams.blockNum = tileL1L0Param.curPadBKL1 - tileL1L0Param.curGmBKL1;
            initConstValueParams.dstGap = tileL1L0Param.curGmBKL1;
            initConstValueParams.initValue = 0;
            AscendC::InitConstValue(bl1Local.template ReinterpretCast<half>()[
                tileL1L0Param.curGmBKL1 << BLOCK_CUBE_SHIFT], initConstValueParams);
        }
    }

    __aicore__ inline void CopyInBias(const AscendC::GlobalTensor<BiasType> &biasGlobal,
                                      const AscendC::LocalTensor<BiasType> &cl1Local, uint64_t curNL1)
    {
        // No need to add sync flag for bias L1 loading because bias loading operation can be covered by A/B/ScaleA/ScaleB load.
        AscendC::DataCopyPadParams padParams;
        // 单位为Byte
        AscendC::DataCopyParams biasParam{1, static_cast<uint16_t>(curNL1 << BIAS_TYPE_SIZE_SHIFT), 0, 0};
        AscendC::DataCopyPad(cl1Local, biasGlobal, biasParam, padParams);
    }

    __aicore__ inline void CopyInScaleA(const GlobalTensor<fp8_e8m0_t> &aScaleGlobal,
                                        const LocalTensor<fp8_e8m0_t> &aScaleL1Local, uint64_t curML1,
                                        uint64_t kL1Offset)
    {
        if constexpr (DispatchPolicy::fullLoadMode != 0) {
            if (kL1Offset != 0) {
                return;
            }
        }
        uint64_t curScaleKL1 = scaleKL1_;
        if constexpr (DispatchPolicy::fullLoadMode != 0) {
            curScaleKL1 = k_;
        }
        if (kL1Offset + curScaleKL1 > k_) {
            curScaleKL1 = k_ - kL1Offset;
        }
        if constexpr (!transA) {
            AscendC::Dn2NzParams dn2nzParams;
            dn2nzParams.dnNum = 1;
            dn2nzParams.dValue = curML1;
            dn2nzParams.nValue = CeilDivByMxfp(curScaleKL1);
            dn2nzParams.srcDnMatrixStride = 0;
            dn2nzParams.srcDValue = CeilDivByMxfp(k_);
            dn2nzParams.dstNzC0Stride =
                DispatchPolicy::fullLoadMode != 0 ? CeilDivByMxfp(k_) : CeilDivByMxfp(scaleKL1_);
            dn2nzParams.dstNzNStride = 1;
            dn2nzParams.dstNzMatrixStride = 0;
            AscendC::DataCopy(aScaleL1Local.template ReinterpretCast<half>(),
                              aScaleGlobal.template ReinterpretCast<half>()[kL1Offset >> MXFP_DIVISOR_SHIFT],
                              dn2nzParams);
        } else {
            AscendC::Nd2NzParams nd2nzParams;
            nd2nzParams.ndNum = 1;
            nd2nzParams.nValue = CeilDivByMxfp(curScaleKL1);
            nd2nzParams.dValue = curML1;
            nd2nzParams.srcNdMatrixStride = 0;
            nd2nzParams.srcDValue = m_;
            nd2nzParams.dstNzC0Stride =
                DispatchPolicy::fullLoadMode != 0 ? CeilDivByMxfp(k_) : CeilDivByMxfp(scaleKL1_);
            nd2nzParams.dstNzNStride = 1;
            nd2nzParams.dstNzMatrixStride = 0;
            AscendC::DataCopy(aScaleL1Local.template ReinterpretCast<half>(),
                              aScaleGlobal.template ReinterpretCast<half>()[
                                  (kL1Offset >> MXFP_DIVISOR_SHIFT) * m_],
                              nd2nzParams);
        }
    }

    __aicore__ inline void CopyInScaleB(const GlobalTensor<fp8_e8m0_t> &bScaleGlobal,
                                        const LocalTensor<fp8_e8m0_t> &bScaleL1Local, uint64_t curNL1,
                                        uint64_t kL1Offset)
    {
        const uint64_t curScaleKL1 = (kL1Offset + scaleKL1_ > k_) ? (k_ - kL1Offset) : scaleKL1_;
        // if constexpr (formatB == CubeFormat::NZ) {
        //     AscendC::DataCopyExtParams dataCopyParams;
        //     AscendC::DataCopyPadExtParams<half> padParams;
        //     const uint64_t curScaleGroupKL1 = Cmct::Gemm::CeilDiv(curScaleKL1, MXFP_DIVISOR_SIZE);
        //     dataCopyParams.dstStride = 0;
        //     if constexpr (transB) {
        //         dataCopyParams.blockCount = Cmct::Gemm::CeilDiv(curNL1, BLOCK_CUBE);
        //         dataCopyParams.blockLen = curScaleGroupKL1 * BLOCK_CUBE;
        //         dataCopyParams.srcStride = (Cmct::Gemm::CeilDiv(k_, MXFP_DIVISOR_SIZE) - curScaleGroupKL1) * BLOCK_CUBE;
        //         AscendC::DataCopyPad(
        //             bScaleL1Local.template ReinterpretCast<half>(),
        //             bScaleGlobal.template ReinterpretCast<half>()[kL1Offset / MXFP_DIVISOR_SIZE * BLOCK_CUBE],
        //             dataCopyParams, padParams);
        //     } else {
        //         const uint64_t curAlignN = Cmct::Gemm::CeilAlign(curNL1, BLOCK_CUBE);
        //         const uint64_t alignN = Cmct::Gemm::CeilAlign(n_, BLOCK_CUBE);
        //         dataCopyParams.blockCount = curScaleGroupKL1;
        //         dataCopyParams.blockLen = curAlignN;
        //         dataCopyParams.srcStride = alignN - curAlignN;
        //         AscendC::DataCopyPad(
        //             bScaleL1Local.template ReinterpretCast<half>(),
        //             bScaleGlobal.template ReinterpretCast<half>()[kL1Offset / MXFP_DIVISOR_SIZE * alignN],
        //             dataCopyParams, padParams);
        //     }
        //     return;
        // }

        // ND path kept for later rollback if needed.
        if constexpr (transB) {
            AscendC::Dn2NzParams dn2nzParams;
            dn2nzParams.dnNum = 1;
            dn2nzParams.dValue = curNL1;
            dn2nzParams.nValue = CeilDivByMxfp(curScaleKL1);
            dn2nzParams.srcDnMatrixStride = 0;
            dn2nzParams.srcDValue = CeilDivByMxfp(k_);
            dn2nzParams.dstNzC0Stride = CeilDivByMxfp(scaleKL1_);
            dn2nzParams.dstNzNStride = 1;
            dn2nzParams.dstNzMatrixStride = 0;
            AscendC::DataCopy(bScaleL1Local.template ReinterpretCast<half>(),
                              bScaleGlobal.template ReinterpretCast<half>()[kL1Offset >> MXFP_DIVISOR_SHIFT],
                              dn2nzParams);
        } else {
            AscendC::Nd2NzParams nd2nzParams;
            nd2nzParams.ndNum = 1;
            nd2nzParams.nValue = CeilDivByMxfp(curScaleKL1);
            nd2nzParams.dValue = curNL1;
            nd2nzParams.srcNdMatrixStride = 0;
            nd2nzParams.srcDValue = n_;
            nd2nzParams.dstNzC0Stride = CeilDivByMxfp(scaleKL1_);
            nd2nzParams.dstNzNStride = 1;
            nd2nzParams.dstNzMatrixStride = 0;
            AscendC::DataCopy(bScaleL1Local.template ReinterpretCast<half>(),
                              bScaleGlobal.template ReinterpretCast<half>()[(kL1Offset >> MXFP_DIVISOR_SHIFT) * n_],
                              nd2nzParams);
        }
    }

    __aicore__ inline void CopyInC2(const AscendC::LocalTensor<BiasType> &biasL1Local,
                                    const AscendC::LocalTensor<float> &biasBt, uint64_t nl1Align, bool needBias)
    {
        if (!needBias) {
            return;
        }
        // s32场景要对齐到2 因此是align(nl1Align / 8, 2)
        AscendC::DataCopyParams biasParam{
            1, static_cast<uint16_t>(AlignByPow2(nl1Align >> BIAS_C0_SHIFT, BIAS_COPY_ALIGN_MASK)), 0, 0};
        // 当dstlocal位于C2时，C2中至少为fp32*16
        AscendC::DataCopy(biasBt, biasL1Local, biasParam);
    }

    __aicore__ inline void CopyInL0A(
        const AscendC::LocalTensor<MxL0AType>& l0aLocal, const AscendC::LocalTensor<AType>& al1Local,
        const AscendC::LocalTensor<fp8_e8m0_t>& scaleAl1Local, uint64_t kL0Offset,
        const TileL1L0Param& tileL1L0Param,
        uint64_t curScaleStride)
    {
        AscendC::LoadData2DParamsV2 loadDataParams;
        AscendC::LoadData2DMxParams loadData2DMxParams;
        uint64_t m1 = CeilDivByBlockCube(tileL1L0Param.curM);
        const uint64_t kStartMxfp = CeilDivByMxfp(kL0Offset);
        uint64_t kStartBlock = 0;
        if constexpr (transA) {
            kStartBlock = CeilDivByBlockCube(kL0Offset);
        }
        if constexpr (!transA) {
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = CeilDivByC0(kL0Offset);
            loadDataParams.mStep = m1;
            loadDataParams.kStep = CeilDivByC0(tileL1L0Param.curKL0);
            loadDataParams.srcStride = loadDataParams.mStep;
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
        } else {
            loadDataParams.mStartPosition = kStartBlock;
            loadDataParams.kStartPosition = 0;
            if ((m1 & MIN_STEP_MASK) == 0) {
                loadDataParams.mStep = AlignByPow2(CeilDivByBlockCube(tileL1L0Param.curKL0), EVEN_FACTOR_MASK);
            } else {
                loadDataParams.mStep = MIN_STEP;
            }
            loadDataParams.kStep = CeilDivByC0(tileL1L0Param.curM);
            loadDataParams.srcStride = CeilDivByBlockCube(tileL1L0Param.curPadAKL1);
            loadDataParams.dstStride = m1;
            loadDataParams.ifTranspose = true;
        }
        loadData2DMxParams.xStartPosition = 0;
        loadData2DMxParams.yStartPosition = kStartMxfp;
        loadData2DMxParams.xStep = m1;
        loadData2DMxParams.yStep = CeilDivByMxfp(tileL1L0Param.curKL0);
        loadData2DMxParams.srcStride = curScaleStride;
        loadData2DMxParams.dstStride = loadData2DMxParams.yStep;
        AscendC::LoadData(l0aLocal, al1Local, scaleAl1Local, loadDataParams, loadData2DMxParams);
        if constexpr (transA) {
            if ((m1 & MIN_STEP_MASK) != 0) {
                PipeBarrier<PIPE_MTE1>();
                const uint64_t loadTimes = CeilDivByMinStep(CeilDivByBlockCube(tileL1L0Param.curKL0));
                for (uint64_t i = 1; i < loadTimes; i++) {
                    loadDataParams.mStartPosition = (i << MIN_STEP_SHIFT) + kStartBlock;
                    AscendC::LoadData(l0aLocal.template ReinterpretCast<AType>()[
                                          (i * m1) << (BLOCK_CUBE_SHIFT + C0_SIZE_SHIFT)],
                                      al1Local, loadDataParams);
                    PipeBarrier<PIPE_MTE1>();
                }
            }
        }
    }

    __aicore__ inline void CopyInL0B(const AscendC::LocalTensor<MxL0BType> &l0bLocal,
                                     const AscendC::LocalTensor<BType> &bl1Local,
                                     const AscendC::LocalTensor<fp8_e8m0_t> &scaleBl1Local, uint64_t kL0Offset,
                                     const TileL1L0Param &tileL1L0Param)
    {
        AscendC::LoadData2DParamsV2 loadDataParams;
        AscendC::LoadData2DMxParams loadData2DMxParams;
        uint64_t n1 = CeilDivByBlockCube(tileL1L0Param.curN);
        const uint64_t kStartMxfp = CeilDivByMxfp(kL0Offset);
        uint64_t kStartBlock = 0;
        if constexpr (!transB) {
            kStartBlock = CeilDivByBlockCube(kL0Offset);
        }
        if constexpr (transB) {
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = CeilDivByC0(kL0Offset);
            loadDataParams.mStep = n1;
            loadDataParams.kStep = CeilDivByC0(tileL1L0Param.curKL0);
            loadDataParams.srcStride = loadDataParams.mStep;
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
        } else {
            loadDataParams.mStartPosition = kStartBlock;
            loadDataParams.kStartPosition = 0;
            if ((n1 & MIN_STEP_MASK) == 0) {
                loadDataParams.mStep = AlignByPow2(CeilDivByBlockCube(tileL1L0Param.curKL0), EVEN_FACTOR_MASK);
            } else {
                loadDataParams.mStep = MIN_STEP;
            }
            loadDataParams.kStep = CeilDivByC0(tileL1L0Param.curN);
            loadDataParams.srcStride = CeilDivByBlockCube(tileL1L0Param.curPadBKL1);
            loadDataParams.dstStride = n1;
            loadDataParams.ifTranspose = true;
        }
        loadData2DMxParams.xStartPosition = 0;
        loadData2DMxParams.yStartPosition = kStartMxfp;
        loadData2DMxParams.xStep = n1;
        loadData2DMxParams.yStep = CeilDivByMxfp(tileL1L0Param.curKL0);
        loadData2DMxParams.srcStride = CeilDivByMxfp(scaleKL1_);
        loadData2DMxParams.dstStride = loadData2DMxParams.yStep;
        AscendC::LoadData(l0bLocal, bl1Local, scaleBl1Local, loadDataParams, loadData2DMxParams);
        if constexpr (!transB) {
            if ((n1 & MIN_STEP_MASK) != 0) {
                PipeBarrier<PIPE_MTE1>();
                const uint64_t loadTimes = CeilDivByMinStep(CeilDivByBlockCube(tileL1L0Param.curKL0));
                for (uint64_t i = 1; i < loadTimes; i++) {
                    loadDataParams.mStartPosition = (i << MIN_STEP_SHIFT) + kStartBlock;
                    AscendC::LoadData(
                        l0bLocal.template ReinterpretCast<BType>()[
                            (i * n1) << (BLOCK_CUBE_SHIFT + C0_SIZE_SHIFT)],
                        bl1Local, loadDataParams);
                    PipeBarrier<PIPE_MTE1>();
                }
            }
        }
    }

    __aicore__ inline void CopyOut(const AscendC::GlobalTensor<CType> &cGlobal,
                                   const AscendC::LocalTensor<float> &c1Local,
                                   uint64_t baseM, uint64_t baseN)
    {
        AscendC::DataCopyCO12DstParams intriParams;
        intriParams.nSize = baseN;
        intriParams.mSize = baseM;
        intriParams.dstStride = n_;
        intriParams.srcStride = AlignByBlockCube(baseM);
        // set mode according to dtype
        if constexpr (AscendC::IsSameType<CType, bfloat16_t>::value) {
            intriParams.quantPre = QuantMode_t::F322BF16;
        } else if constexpr (AscendC::IsSameType<CType, half>::value) {
            intriParams.quantPre = QuantMode_t::F322F16;
        } else if constexpr (AscendC::IsSameType<CType, float>::value) {
            intriParams.quantPre = QuantMode_t::NoQuant;
        }
        intriParams.nz2ndEn = true;
        intriParams.unitFlag = FINAL_ACCUMULATION;  // 3 unitflag
        AscendC::SetFixpipeNz2ndFlag(1, 1, 1);
        AscendC::DataCopy(cGlobal, c1Local, intriParams);
    }

    __aicore__ inline void UpdateKL1(TileL1L0Param &tileL1L0Param, uint64_t kL1Offset)
    {
        tileL1L0Param.curGmBKL1 = (kL1Offset + kL1_ > k_) ? (k_ - kL1Offset) : kL1_;
        tileL1L0Param.curPadBKL1 = AlignByMxfp(tileL1L0Param.curGmBKL1);
        tileL1L0Param.curGmAKL1 = tileL1L0Param.curGmBKL1;
        tileL1L0Param.curPadAKL1 = tileL1L0Param.curPadBKL1;  // pad to 64 align
    }

    __aicore__ inline void UpdateKL0(TileL1L0Param &tileL1L0Param, uint64_t kL0Offset)
    {
        if (kL0Offset + baseK_ > tileL1L0Param.curPadBKL1) {
            tileL1L0Param.curKL0 = tileL1L0Param.curPadBKL1 - kL0Offset;
        } else {
            tileL1L0Param.curKL0 = baseK_;
        }
    }

    __aicore__ inline void GetAlignMN(TileL1L0Param &tileL1L0Param)
    {
        if constexpr (transA) {
            tileL1L0Param.curAlignM = AlignByC0(tileL1L0Param.curM);
        } else {
            tileL1L0Param.curAlignM = AlignByBlockCube(tileL1L0Param.curM);
        }
        if constexpr (!transB) {
            tileL1L0Param.curAlignN = AlignByC0(tileL1L0Param.curN);
        } else {
            tileL1L0Param.curAlignN = AlignByBlockCube(tileL1L0Param.curN);
        }
    }

    __aicore__ inline void CopyScalesInL1(const AscendC::GlobalTensor<fp8_e8m0_t> &scaleAGlobal,
                                          const AscendC::GlobalTensor<fp8_e8m0_t> &scaleBGlobal,
                                          const TileL1L0Param &tileL1L0Param, uint64_t kL1Offset,
                                          uint64_t scaleL1BufId, uint32_t scalePhase)
    {
        if constexpr (DispatchPolicy::fullLoadMode == 0) {
            if (scalePhase == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + (scaleL1BufId));
                CopyInScaleA(scaleAGlobal, scaleAL1Local_[l1BufferScaleAOffset_[scaleL1BufId]], tileL1L0Param.curM,
                             kL1Offset);
                CopyInScaleB(scaleBGlobal, scaleBL1Local_[l1BufferScaleBOffset_[scaleL1BufId]], tileL1L0Param.curN,
                             kL1Offset);
            }
        } else {
            if (scalePhase == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + (scaleL1BufId));
                CopyInScaleB(scaleBGlobal, scaleBL1Local_[l1BufferScaleBOffset_[scaleL1BufId]], tileL1L0Param.curN,
                             kL1Offset);
            }
            if (abL1LoopCnt_ == 0) {
                CopyInScaleA(scaleAGlobal, scaleAL1Local_[l1BufferScaleAOffset_[0]], tileL1L0Param.curM, kL1Offset);
            }
        }
    }

    __aicore__ inline void CopyAInL1(const AscendC::GlobalTensor<AType> &aGlobal,
                                     const TileL1L0Param &tileL1L0Param, uint64_t offsetA, uint64_t offsetAL1,
                                     uint64_t kL1Offset)
    {
        if constexpr (DispatchPolicy::fullLoadMode == 0) {
            if constexpr (!(IS_FP4 && !transA)) {
                InitA1(aL1Local_[offsetAL1], tileL1L0Param);
            }
            CopyInA1(aGlobal[offsetA], aL1Local_[offsetAL1], tileL1L0Param);
        } else {
            offsetAL1 = l1BufferAOffset_[0] + kL1Offset * tileL1L0Param.curAlignM;
            if (abL1LoopCnt_ < kL1Iter_) {
                if constexpr (!(IS_FP4 && !transA)) {
                    InitA1(aL1Local_[offsetAL1], tileL1L0Param);
                }
                CopyInA1(aGlobal[offsetA], aL1Local_[offsetAL1], tileL1L0Param);
            }
        }
    }

    __aicore__ inline void CopyBInL1(const AscendC::GlobalTensor<BType> &bGlobal,
                                     const TileL1L0Param &tileL1L0Param, uint64_t l1BufId, uint64_t kL1Offset)
    {
        if constexpr (!(IS_FP4 && transB)) {
            InitB1(bL1Local_[l1BufferBOffset_[l1BufId]], tileL1L0Param);
        }
        if constexpr (formatB == CubeFormat::NZ) {
            CopyInB1WeightNz(bGlobal[transB ? kL1Offset * AlignByBlockCube(n_) : kL1Offset << C0_SIZE_SHIFT],
                             bL1Local_[l1BufferBOffset_[l1BufId]], tileL1L0Param);
        } else {
            CopyInB1(bGlobal[transB ? kL1Offset : kL1Offset * n_],
                     bL1Local_[l1BufferBOffset_[l1BufId]], tileL1L0Param);
        }
    }

    __aicore__ inline void Iterate(TileL1L0Param &tileL1L0Param, MmadParams &mmadParams, uint64_t l1Iter,
                                   uint64_t kL1Offset, uint64_t l1BufId, uint64_t scaleL1BufId, uint64_t offsetAl1,
                                   uint64_t l0cOffset, uint32_t scalePhase)
    {
        uint64_t kL0Iter = Cmct::Gemm::CeilDiv(tileL1L0Param.curGmBKL1, baseK_);
        uint64_t offsetScaleL1 = (static_cast<uint64_t>(scalePhase) * (kL1_ >> MXFP_GROUP_SHIFT)) << BLOCK_CUBE_SHIFT;
        uint64_t biasOffset = baseN_ * scaleL1BufId;
        uint64_t biasL1Offset = l1BufferBiasOffset_[scaleL1BufId] >> BIAS_TYPE_SIZE_SHIFT;
        uint64_t biasAlign = AlignByBlockCube(mmadParams.n);
        if constexpr (DispatchPolicy::fullLoadMode != 0) {
            offsetAl1 = l1BufferAOffset_[0] + kL1Offset * tileL1L0Param.curAlignM;
        }
        uint64_t kL0Offset = 0;
        for (uint16_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
            UpdateKL0(tileL1L0Param, kL0Offset);
            uint64_t l0Offset = (l0PingPong_ & PING_PONG_MASK) << L0_PING_PONG_SIZE_SHIFT;
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0PingPong_ & PING_PONG_MASK);
            if constexpr (DispatchPolicy::fullLoadMode == 0) {
                CopyInL0A(l0aLocal_[l0Offset], aL1Local_[offsetAl1],
                          scaleAL1Local_[l1BufferScaleAOffset_[scaleL1BufId] + offsetScaleL1], kL0Offset,
                          tileL1L0Param, CeilDivByMxfp(scaleKL1_));
            } else {
                CopyInL0A(l0aLocal_[l0Offset], aL1Local_[offsetAl1],
                          scaleAL1Local_[l1BufferScaleAOffset_[0] +
                                         ((kL1Offset >> MXFP_GROUP_SHIFT) << BLOCK_CUBE_SHIFT)], kL0Offset,
                          tileL1L0Param, CeilDivByMxfp(k_));
            }
            bool needBias = NeedBias(l1Iter, iter1);
            CopyInC2(biasL1Local_[biasL1Offset], biasBt_[biasOffset], biasAlign, needBias);
            CopyInL0B(l0bLocal_[l0Offset], bL1Local_[l1BufferBOffset_[l1BufId]],
                      scaleBL1Local_[l1BufferScaleBOffset_[scaleL1BufId] + offsetScaleL1], kL0Offset,
                      tileL1L0Param);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & PING_PONG_MASK);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & PING_PONG_MASK);
            mmadParams.k = AlignByMxfp(tileL1L0Param.curKL0);
            mmadParams.unitFlag =
                (l1Iter + 1 == kL1Iter_ && iter1 + 1 == kL0Iter) ? FINAL_ACCUMULATION : NON_FINAL_ACCUMULATION;
            mmadParams.cmatrixInitVal = (l1Iter == 0 && iter1 == 0 && !isBias_);
            Mmad(mmadParams, l0cOffset, l0Offset, biasOffset, needBias);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0PingPong_ & PING_PONG_MASK);
            l0PingPong_++;
            kL0Offset += baseK_;
        }
    }

    __aicore__ inline void operator()(
        const AscendC::GlobalTensor<AType>& aGlobal, const AscendC::GlobalTensor<BType>& bGlobal,
        const AscendC::GlobalTensor<fp8_e8m0_t>& scaleAGlobal, const AscendC::GlobalTensor<fp8_e8m0_t>& scaleBGlobal,
        const AscendC::GlobalTensor<BiasType>& biasGlobal, const AscendC::GlobalTensor<CType>& cGlobal,
        const BlockShape& singleShape)
    {
        TileL1L0Param tileL1L0Param;
        tileL1L0Param.curM = Get<IDX_M_TILEIDX>(singleShape);
        tileL1L0Param.curN = Get<IDX_N_TILEIDX>(singleShape);
        GetAlignMN(tileL1L0Param);
        AscendC::MmadParams mmadParams;
        mmadParams.m = tileL1L0Param.curM;
        mmadParams.n = tileL1L0Param.curN;
        mmadParams.disableGemv = true;
        uint64_t l0cOffset = (l0cPingPong_ & PING_PONG_MASK) << HALF_L0C_SIZE_SHIFT;
        uint32_t scalePhase = 0;
        uint64_t kL1Offset = 0;
        for (uint64_t iter0 = 0; iter0 < kL1Iter_; ++iter0) {
            // Load data to L1 and open DB
            uint64_t l1BufId = abL1LoopCnt_ & (l1BufNum_ - 1);
            uint64_t scaleL1BufId = scaleLoopCnt_ & SCALE_BUFFER_MASK;
            uint64_t offsetAl1 = l1BufferAOffset_[l1BufId];
            CopyScalesInL1(scaleAGlobal, scaleBGlobal, tileL1L0Param, kL1Offset, scaleL1BufId, scalePhase);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            UpdateKL1(tileL1L0Param, kL1Offset);
            CopyAInL1(aGlobal, tileL1L0Param, transA ? kL1Offset * m_ : kL1Offset, offsetAl1, kL1Offset);
            if (isBias_ && iter0 == 0) {
                CopyInBias(biasGlobal, biasL1Local_[l1BufferBiasOffset_[scaleL1BufId] >> BIAS_TYPE_SIZE_SHIFT],
                           tileL1L0Param.curN);
            }
            CopyBInL1(bGlobal, tileL1L0Param, l1BufId, kL1Offset);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);

            Iterate(tileL1L0Param, mmadParams, iter0, kL1Offset, l1BufId, scaleL1BufId, offsetAl1, l0cOffset,
                    scalePhase);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            if (scalePhase + 1 == scaleKTileCnt_ || iter0 == kL1Iter_ - 1) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + (scaleL1BufId));
                scaleLoopCnt_++;
                scalePhase = 0;
            } else {
                scalePhase++;
            }
            abL1LoopCnt_++;
            kL1Offset += kL1_;
        }
        // Copy out to GM
        // 数据搬出到GM或ub
        CopyOut(cGlobal, c1Local_[l0cOffset], mmadParams.m, mmadParams.n);
        if (enableL0cPingPong_) {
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
    AscendC::LocalTensor<MxL0AType> l0aLocal_{AscendC::TPosition::A2, 0, L0A_SIZE};
    AscendC::LocalTensor<MxL0BType> l0bLocal_{AscendC::TPosition::B2, 0, L0B_SIZE};
    AscendC::LocalTensor<float> c1Local_{AscendC::TPosition::CO1, 0, AscendC::TOTAL_L0C_SIZE};
    AscendC::LocalTensor<float> biasBt_{AscendC::TPosition::C2, 0, BT_SIZE};
    AscendC::LocalTensor<AType> aL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<BType> bL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<BiasType> biasL1Local_{
        AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE >> BIAS_TYPE_SIZE_SHIFT};
    AscendC::LocalTensor<fp8_e8m0_t> scaleAL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<fp8_e8m0_t> scaleBL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
};
}  // namespace Block
}  // namespace Gemm
}  // namespace Cmct
