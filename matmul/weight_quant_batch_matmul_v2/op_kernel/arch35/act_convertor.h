/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#ifndef ARCH35_ACT_CONVERTOR_H
#define ARCH35_ACT_CONVERTOR_H
#include "act/block/david_ub_antiquant_scmc_load_in_advance_aic_tail_resplit.h"
#include "act/block/david_ub_antiquant_scmc_load_in_advance_aiv_tail_resplit.h"
#include "act/dispatch_policy.h"
#include "act/kernel/david_wqbmm_load_in_advance.h"
#include "act/scheduler/tile_scheduler_tail_resplit.h"
#include "act/scheduler/tile_scheduler_tail_resplit_expanded.h"
#include "act/utils/constant.h"
#include "act/utils/math_utils.h"
#include "act/block/block_decl.h"
#include "act/prologue/block/block_prologue.h"
#include "act/prologue/dispatch_policy.h"
#include "act/kernel/kernel_matmul_a_prefetch_b_antiquant.h"
#include "include/utils/integral_constant.h"

using AscendC::int4b_t;

namespace WeightQuantBatchMatmulV2::Arch35::Act {
template <bool InnerK, bool IsNz>
struct XWeightShape {
    static_assert(AscendC::Std::always_false_v<decltype(InnerK)>, "can not find the specialization.");
};

template <bool InnerK>
struct XWeightShape<InnerK, false> {
    using Type = AscendC::Std::tuple<uint64_t, uint64_t>;
};

template <bool InnerK>
struct XWeightShape<InnerK, true> {
    // k1, n1, n0, k0
    using Type = AscendC::Std::tuple<
        AscendC::Std::tuple<::Act::Gemm::_16, uint64_t>, AscendC::Std::tuple<::Act::Gemm::_16, uint64_t>>;
};

template <bool InnerK, bool IsNz, typename DtypeA, typename DtypeB, bool IsPerGroup>
struct XWeightStride {};

template <typename DtypeA, typename DtypeB, bool IsPerGroup>
struct XWeightStride<false, false, DtypeA, DtypeB, IsPerGroup> {
    // k,m
    // k,n
    DEVICE decltype(auto) operator()(uint64_t outer, uint64_t k)
    {
        return AscendC::Std::make_tuple(::Act::Gemm::_1{}, outer);
    }
};

template <typename DtypeA, typename DtypeB>
struct XWeightStride<true, false, DtypeA, DtypeB, true> {
    // m,k
    // n,k
    DEVICE decltype(auto) operator()(uint64_t outer, uint64_t k)
    {
        return AscendC::Std::make_tuple(k, Act::_1{});
    }
};

template <typename DtypeA, typename DtypeB>
struct XWeightStride<true, false, DtypeA, DtypeB, false> {
    // m,k
    // n,k
    DEVICE decltype(auto) operator()(uint64_t outer, uint64_t k)
    {
        return AscendC::Std::make_tuple(k, ::Act::Gemm::_1{});
    }
};

template <bool InnerK, typename DtypeA, typename DtypeB>
struct XWeightStride<InnerK, true, DtypeA, DtypeB, true> {
    DEVICE decltype(auto) operator()(uint64_t outer, uint64_t k)
    {
        if constexpr (
            (AscendC::Std::is_same_v<DtypeA, half> || AscendC::Std::is_same_v<DtypeA, bfloat16_t>) &&
            AscendC::Std::is_same_v<DtypeB, AscendC::int4b_t>) {
            if constexpr (InnerK) {
                // n, k -> k1, n1, n0(16), k0(16)
                // m, k -> k1, m1, m0(16), k0(16)
                // stride(以m,k为例) m1*m0*k0, m0*k0(256), k0(16), 1
                return AscendC::Std::make_tuple( // 256数据分块
                    CeilDiv(outer, 16UL) * 256, Act::_256{}, Act::_16{}, Act::_1{});
            } else {
                // k, n -> n1, k1, k0(16), n0(16)
                // k, m -> m1, k1, k0(16), m0(16)
                // stride(以k,m为例) k1*k0*m0, k0*m0(256), m0(16), 1
                return AscendC::Std::make_tuple( // 256数据分块
                    CeilDiv(k, 16UL) * 256, Act::_256{}, Act::_16{}, Act::_1{});
            }
        }
    }
};

template <bool InnerK, typename DtypeA, typename DtypeB>
struct XWeightStride<InnerK, true, DtypeA, DtypeB, false> {
    DEVICE decltype(auto) operator()(uint64_t outer, uint64_t k)
    {
        if constexpr (InnerK) {
            // n, k -> k1, n1, n0(16), k0(16)
            // m, k -> k1, m1, m0(16), k0(16)
            // stride(以m,k为例) m1*m0*k0, m0*k0(256), k0(16), 1
            return AscendC::MakeStride(
                AscendC::MakeStride(::Act::Gemm::_16{}, ::Act::Gemm::_256{}),
                AscendC::MakeStride(::Act::Gemm::_1{}, CeilAlign(outer, 16UL) * 16UL));
        } else {
            // k, n -> n1, k1, k0(16), n0(16)
            // k, m -> m1, k1, k0(16), m0(16)
            // stride(以k,m为例) k1*k0*m0, k0*m0(256), m0(16), 1
            return AscendC::MakeStride(
                AscendC::MakeStride(::Act::Gemm::_1{}, CeilAlign(k, 16UL) * 16UL),
                AscendC::MakeStride(::Act::Gemm::_16{}, ::Act::Gemm::_256{}));
        }
    }
};

template <bool Trans, QuantType antiquantType>
struct ScaleOffsetStride {};

template <bool Trans>
struct ScaleOffsetStride<Trans, QuantType::PER_TENSOR> {
    DEVICE decltype(auto) operator()(uint64_t n, uint64_t k, int32_t groupSize)
    {
        return AscendC::Std::make_tuple(::Act::Gemm::_1{});
    }
};

template <bool Trans>
struct ScaleOffsetStride<Trans, QuantType::PER_CHANNEL> {
    DEVICE decltype(auto) operator()(uint64_t n, uint64_t k, int32_t groupSize)
    {
        return AscendC::Std::make_tuple(::Act::Gemm::_1{}, n);
    }
};

template <>
struct ScaleOffsetStride<false, QuantType::PER_GROUP> {
    DEVICE decltype(auto) operator()(uint64_t n, uint64_t k, int32_t groupSize)
    {
        return AscendC::Std::make_tuple(::Act::Gemm::_1{}, n);
    }
};

template <>
struct ScaleOffsetStride<true, QuantType::PER_GROUP> {
    DEVICE decltype(auto) operator()(uint64_t n, uint64_t k, int32_t groupSize)
    {
        return AscendC::Std::make_tuple(groupSize == 0 ? k : (k + groupSize - 1) / groupSize, ::Act::Gemm::_1{});
    }
};

struct TilingKeyParams {
    uint32_t ubMte2InnerSize;
    uint32_t ubMte2BufNum;
    bool transA;
    bool transB;
    QuantType antiquantType;
    QuantType quantType;
    bool hasAntiquantOffset;
    bool biasTypeSameAsX;
    bool isWeightNz;

    template <uint64_t TILING_KEY, typename dtypeB>
    DEVICE static constexpr TilingKeyParams Build()
    {
        constexpr uint32_t CUSTOMIZATION = TILING_KEY / 1000000000UL % 1000UL;
        constexpr uint8_t TRANS = TILING_KEY / 10000UL % 10UL;
        constexpr uint8_t OPTIONAL = TILING_KEY / 10UL % 10UL;

        // CUSTOMIZATION | ubMte2BufNum | ubMte2InnerSize
        // 0             |  2           |  512
        // 1             |  4           |  512
        // 2             |  2           |  1024
        // 3             |  4           |  256
        // 4(b8)         |  2           |  512
        // 4(not b8)     |  4           |  512
        // 5             |  2           |  256
        // 6             |  4           |  1024
        constexpr uint32_t UB_MTE2_INNER_SIZE = CUSTOMIZATION == 0 || CUSTOMIZATION == 1 || CUSTOMIZATION == 4 ? 512 :
                                                CUSTOMIZATION == 2 || CUSTOMIZATION == 6                       ? 1024 :
                                                                                                                 256;
        constexpr bool B8 = IsSameType<dtypeB, int8_t>::value || IsSameType<dtypeB, float8_e5m2_t>::value ||
                            IsSameType<dtypeB, float8_e4m3_t>::value || IsSameType<dtypeB, hifloat8_t>::value;
        constexpr uint32_t UB_MTE2_BUF_NUM =
            CUSTOMIZATION == 0 || CUSTOMIZATION == 2 || (CUSTOMIZATION == 4 && B8) || CUSTOMIZATION == 5 ? 2 : 4;

        return {
            .ubMte2InnerSize = UB_MTE2_INNER_SIZE,
            .ubMte2BufNum = UB_MTE2_BUF_NUM,
            .transA = TRANS == 2 || TRANS == 3,
            .transB = TRANS == 1 || TRANS == 3,
            .antiquantType = static_cast<QuantType>(TILING_KEY / 1000UL % 10UL),
            .quantType = static_cast<QuantType>(TILING_KEY / 100UL % 10UL),
            .hasAntiquantOffset = OPTIONAL == 2 || OPTIONAL == 6,
            .biasTypeSameAsX = OPTIONAL == 0 || OPTIONAL == 2,
            .isWeightNz = (TILING_KEY % 10UL) == 1};
    }
};

// PS bias在编译期不清楚，通过tiling获取
using StrideBias = AscendC::Std::tuple<::Act::Gemm::_1>;
using StrideC = AscendC::Std::tuple<uint64_t, ::Act::Gemm::_1>;

using ProblemShape = AscendC::Std::tuple<uint64_t, uint64_t, uint64_t>;          // m, n, k
using TileShapeL1 = AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>; // m, n, ka, kb
using TileShapeL0 = AscendC::Std::tuple<uint32_t, uint32_t, uint32_t>;           // m, n, k
using TileShapeUb = AscendC::Std::tuple<uint32_t, uint32_t>;                     // n, k

template <bool WeightNz, bool InnerK, bool IsPerGroup>
struct StrideXWeight {
    static_assert(AscendC::Std::always_false_v<decltype(WeightNz)>, "Unsupported (WeightNz, InnerK) combination");
};

template <bool InnerK>
struct StrideXWeight<true, InnerK, true> {
    using Type = AscendC::Std::tuple<uint64_t, Act::_256, Act::_16, Act::_1>;
};

template <>
struct StrideXWeight<false, true, true> {
    using Type = AscendC::Std::tuple<uint64_t, Act::_1>;
};

// n,k k1,n1,n0,k0
template <>
struct StrideXWeight<true, true, false> {
    using Type = AscendC::Std::tuple<
        AscendC::Std::tuple<::Act::Gemm::_16, ::Act::Gemm::_256>, AscendC::Std::tuple<::Act::Gemm::_1, uint64_t>>;
};

template <>
struct StrideXWeight<true, false, false> {
    using Type = AscendC::Std::tuple<
        AscendC::Std::tuple<::Act::Gemm::_1, uint64_t>, AscendC::Std::tuple<::Act::Gemm::_16, ::Act::Gemm::_256>>;
};

template <>
struct StrideXWeight<false, true, false> {
    using Type = AscendC::Std::tuple<uint64_t, ::Act::Gemm::_1>;
};

template <>
struct StrideXWeight<false, false, false> {
    using Type = AscendC::Std::tuple<::Act::Gemm::_1, uint64_t>;
};

template <QuantType AntiquantType, bool InnerK>
struct StrideAntiquant {
    static_assert(
        AscendC::Std::always_false_v<decltype(AntiquantType)>, "Unsupported (AntiquantType, InnerK) combination");
};

template <bool InnerK>
struct StrideAntiquant<QuantType::PER_TENSOR, InnerK> {
    using Type = AscendC::Std::tuple<::Act::Gemm::_1>;
};

template <bool InnerK>
struct StrideAntiquant<QuantType::PER_CHANNEL, InnerK> {
    using Type = AscendC::Std::tuple<::Act::Gemm::_1, uint64_t>;
};

template <>
struct StrideAntiquant<QuantType::PER_GROUP, true> {
    using Type = AscendC::Std::tuple<uint64_t, ::Act::Gemm::_1>;
};

template <>
struct StrideAntiquant<QuantType::PER_GROUP, false> {
    using Type = AscendC::Std::tuple<::Act::Gemm::_1, uint64_t>;
};

template <int32_t UB_MTE2_INNER_SIZE>
struct TileShapeReg {
    static_assert(AscendC::Std::always_false_v<decltype(UB_MTE2_INNER_SIZE)>, "Unsupported UB_MTE2_INNER_SIZE");
};

template <>
// 寄存器k切分为256
struct TileShapeReg<256> {
    using Type = AscendC::Std::tuple<::Act::Gemm::_64, ::Act::Gemm::_256>;
};

template <>
// 寄存器k切分为512
struct TileShapeReg<512> {
    using Type = AscendC::Std::tuple<::Act::Gemm::_32, ::Act::Gemm::_512>;
};

template <>
// 寄存器k切分为1024
struct TileShapeReg<1024> {
    using Type = AscendC::Std::tuple<::Act::Gemm::_16, ::Act::Gemm::_1024>;
};

template <bool IsNz>
struct XWeightShapeObj {};

template <>
struct XWeightShapeObj<false> {
    // k,m
    // k,n
    __aicore__ inline decltype(auto) operator()(uint64_t outer, uint64_t k)
    {
        return AscendC::Std::make_tuple(outer, k);
    }
};

template <>
struct XWeightShapeObj<true> {
    // k, m  m1,k1,k0,n0
    __aicore__ inline decltype(auto) operator()(uint64_t outer, uint64_t k)
    {
        return AscendC::MakeShape(
            AscendC::MakeShape(::Act::Gemm::_16{}, CeilDiv(outer, 16UL)),
            AscendC::MakeShape(::Act::Gemm::_16{}, CeilDiv(k, 16UL)));
    }
};

template <QuantType AntiquantType>
struct ScaleOffsetShapeObj {};

template <>
struct ScaleOffsetShapeObj<QuantType::PER_TENSOR> {
    __aicore__ inline decltype(auto) operator()(uint64_t n, uint64_t k, int32_t groupSize)
    {
        return AscendC::Std::make_tuple(::Act::Gemm::_1{});
    }
};

template <>
struct ScaleOffsetShapeObj<QuantType::PER_CHANNEL> {
    __aicore__ inline decltype(auto) operator()(uint64_t n, uint64_t k, int32_t groupSize)
    {
        return AscendC::Std::make_tuple(n, ::Act::Gemm::_1{});
    }
};

template <>
struct ScaleOffsetShapeObj<QuantType::PER_GROUP> {
    __aicore__ inline decltype(auto) operator()(uint64_t n, uint64_t k, int32_t groupSize)
    {
        return AscendC::Std::make_tuple(n, CeilDiv(k, static_cast<uint64_t>(groupSize)));
    }
};

template <bool trans, QuantType AntiquantType>
struct ScaleOffsetShape {};

template <bool trans>
struct ScaleOffsetShape<trans, QuantType::PER_TENSOR> {
    using Type = AscendC::Std::tuple<::Act::Gemm::_1>;
};

template <bool trans>
struct ScaleOffsetShape<trans, QuantType::PER_CHANNEL> {
    using Type = AscendC::Std::tuple<uint64_t, ::Act::Gemm::_1>;
};

template <bool trans>
struct ScaleOffsetShape<trans, QuantType::PER_GROUP> {
    using Type = AscendC::Std::tuple<uint64_t, uint64_t>;
};

template <uint64_t TILING_KEY>
DEVICE void InvokeActA16W4PergroupKernel(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale, GM_ADDR quantOffset,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr TilingKeyParams params = TilingKeyParams::Build<TILING_KEY, DTYPE_WEIGHT>();

    GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2ASTilingData, tilingDataIn, tiling);

#if defined(__DAV_310R6__)
    constexpr int SUB_BLOCK_NUM = 1;
#else
    constexpr int SUB_BLOCK_NUM = 2;
#endif
    using StrideA = typename StrideXWeight<false, !params.transA, true>::Type;
    using StrideB = typename StrideXWeight<params.isWeightNz, params.transB, true>::Type;
    using StrideAntiquantScale = typename StrideAntiquant<params.antiquantType, params.transB>::Type;
    using StrideBOptionalTuple = AscendC::Std::conditional_t<
        params.hasAntiquantOffset, AscendC::Std::tuple<StrideB, StrideAntiquantScale, StrideAntiquantScale>,
        AscendC::Std::tuple<StrideB, StrideAntiquantScale>>;

    using DtypeBias = AscendC::Std::conditional_t<params.biasTypeSameAsX, DTYPE_X, float>;
    using DispatchPolicy = MainloopDavidWqbmmUbAntiquantScmc<
        2, TileShapeUb, typename TileShapeReg<params.ubMte2InnerSize>::Type, g_coreType, SUB_BLOCK_NUM,
        params.ubMte2BufNum, 2, params.ubMte2InnerSize>;
    using BlockMmad = BlockMmad<
        DispatchPolicy, TileShapeL1, TileShapeL0, DTYPE_X, StrideA, DTYPE_WEIGHT, StrideBOptionalTuple, DtypeBias,
        StrideBias, DTYPE_Y, StrideC>;
    using Kernel = wqbmmv2<ProblemShape, BlockMmad, TileSchedulerTailResplit<SUB_BLOCK_NUM>>;

    typename BlockMmad::Arguments args{
        .aGmAddr = (__gm__ DTYPE_X*)x,
        .strideA =
            XWeightStride<!params.transA, false, DTYPE_X, DTYPE_WEIGHT, true>{}(tilingDataIn.mSize, tilingDataIn.kSize),
        .bGmAddr = (__gm__ DTYPE_WEIGHT*)weight,
        .strideB = XWeightStride<params.transB, params.isWeightNz, DTYPE_X, DTYPE_WEIGHT, true>{}(
            tilingDataIn.nSize, tilingDataIn.kSize),
        .antiquantScaleGmAddr = (__gm__ DTYPE_X*)antiquantScale,
        .strideAntiquantScale = ScaleOffsetStride<params.transB, params.antiquantType>{}(
            tilingDataIn.nSize, tilingDataIn.kSize, tilingDataIn.groupSize),
        .antiquantOffsetGmAddr = (__gm__ DTYPE_X*)antiquantOffset,
        .biasGmAddr = (__gm__ DtypeBias*)bias,
        .strideBias = AscendC::Std::make_tuple(::Act::Gemm::_1{}),
        .cGmAddr = (__gm__ DTYPE_Y*)y,
        .strideC = AscendC::Std::make_tuple(tilingDataIn.nSize, ::Act::Gemm::_1{}),
        .groupSize = tilingDataIn.groupSize,
    };

    auto problemShape = AscendC::Std::make_tuple(tilingDataIn.mSize, tilingDataIn.nSize, tilingDataIn.kSize);
    typename BlockMmad::Params mainloopParams = BlockMmad::GetParams(problemShape, args, tilingDataIn);
    typename Kernel::Params kernelParams{problemShape, mainloopParams, mainloopParams.tileShapeL1};
    Kernel op;
    op(kernelParams);
}

template <
    typename HighBitType, typename ScaleType, bool IsWeightNz, bool bTrans, typename xType, uint32_t ubMte2InnerSize,
    uint32_t ubMte2BufNum, bool hasAntiquantOffset, uint64_t AIV_NUM>
struct ConfigBAntiquantScmc {};

template <
    typename HighBitType, typename ScaleType, bool bTrans, uint32_t ubMte2InnerSize, uint32_t ubMte2BufNum,
    bool hasAntiquantOffset, uint64_t AIV_NUM>
struct ConfigBAntiquantScmc<
    HighBitType, ScaleType, true, bTrans, int8_t, ubMte2InnerSize, ubMte2BufNum, hasAntiquantOffset, AIV_NUM> {
    static constexpr uint64_t UB_OUT_BUF_NUM = QUADRUPLE_BUFFER_NUM;
    static constexpr uint64_t UB_IN_SIZE = 96;
    static constexpr uint64_t UB_OUT_SIZE = 128;
    static constexpr uint64_t SCALE_SIZE = 12;
    static constexpr uint64_t OFFSET_SIZE = 0;
    static constexpr uint64_t VF_N = 64;
    static constexpr uint64_t VF_K = 512;
    using Type = Prologue::BAntiquantScmc<
        Arch::Ascend910_95, HighBitType, ScaleType, !bTrans, AIV_NUM, hasAntiquantOffset, ubMte2BufNum, ubMte2InnerSize,
        VF_N, VF_K, UB_OUT_BUF_NUM, UB_IN_SIZE, UB_OUT_SIZE, SCALE_SIZE, OFFSET_SIZE>;
};

template <
    typename HighBitType, typename ScaleType, bool bTrans, typename xType, uint32_t ubMte2InnerSize,
    uint32_t ubMte2BufNum, bool hasAntiquantOffset, uint64_t AIV_NUM>
struct ConfigBAntiquantScmc<
    HighBitType, ScaleType, true, bTrans, xType, ubMte2InnerSize, ubMte2BufNum, hasAntiquantOffset, AIV_NUM> {
    static constexpr uint64_t UB_OUT_BUF_NUM = QUADRUPLE_BUFFER_NUM;
    static constexpr uint64_t UB_IN_SIZE = 112;
    static constexpr uint64_t UB_OUT_SIZE = 128;
    static constexpr uint64_t SCALE_SIZE = 4;
    static constexpr uint64_t OFFSET_SIZE = 4;
    static constexpr uint64_t VF_N = 64;
    static constexpr uint64_t VF_K = 256;
    using Type = Prologue::BAntiquantScmc<
        Arch::Ascend910_95, HighBitType, ScaleType, !bTrans, AIV_NUM, hasAntiquantOffset, ubMte2BufNum, ubMte2InnerSize,
        VF_N, VF_K, UB_OUT_BUF_NUM, UB_IN_SIZE, UB_OUT_SIZE, SCALE_SIZE, OFFSET_SIZE>;
};

template <
    typename HighBitType, typename ScaleType, bool bTrans, typename xType, uint32_t ubMte2InnerSize,
    uint32_t ubMte2BufNum, bool hasAntiquantOffset, uint64_t AIV_NUM>
struct ConfigBAntiquantScmc<
    HighBitType, ScaleType, false, bTrans, xType, ubMte2InnerSize, ubMte2BufNum, hasAntiquantOffset, AIV_NUM> {
    static constexpr uint64_t UB_OUT_BUF_NUM = DOUBLE_BUFFER_NUM;
    static constexpr uint64_t UB_IN_SIZE = 174;
    static constexpr uint64_t UB_OUT_SIZE = 66;
    static constexpr uint64_t SCALE_SIZE = 4;
    static constexpr uint64_t OFFSET_SIZE = 4;
    static constexpr uint64_t VF_N = bTrans ? 64 : 256;
    static constexpr uint64_t VF_K = bTrans ? 256 : 64;
    using Type = Prologue::BAntiquantScmc<
        Arch::Ascend910_95, HighBitType, ScaleType, bTrans, AIV_NUM, hasAntiquantOffset, ubMte2BufNum, ubMte2InnerSize,
        VF_N, VF_K, UB_OUT_BUF_NUM, UB_IN_SIZE, UB_OUT_SIZE, SCALE_SIZE, OFFSET_SIZE>;
};

template <uint64_t TILING_KEY>
struct ScmcKernel {
    static constexpr TilingKeyParams params = TilingKeyParams::Build<TILING_KEY, DTYPE_WEIGHT>();
#if defined(__DAV_310R6__)
    static constexpr int SUB_BLOCK_NUM = 1;
#else
    static constexpr int SUB_BLOCK_NUM = 2;
#endif

    using ShapeA = typename XWeightShape<!params.transA, false>::Type;
    using StrideA = typename StrideXWeight<false, !params.transA, params.antiquantType == QuantType::PER_GROUP>::Type;
    using AType = GemmType<DTYPE_X, AscendC::Layout<ShapeA, StrideA>>;

    using ShapeB = typename XWeightShape<params.transB, params.isWeightNz>::Type;
    using StrideB =
        typename StrideXWeight<params.isWeightNz, params.transB, params.antiquantType == QuantType::PER_GROUP>::Type;
    using BType = GemmType<DTYPE_WEIGHT, AscendC::Layout<ShapeB, StrideB>>;

    using ShapeScale = typename ScaleOffsetShape<params.transB, params.antiquantType>::Type;
    using StrideAntiquantScale = typename StrideAntiquant<params.antiquantType, params.transB>::Type;
    using ScaleType = GemmType<DTYPE_ANTIQUANT_SCALE, AscendC::Layout<ShapeScale, StrideAntiquantScale>>;

    using ShapeC = AscendC::Std::tuple<uint64_t, uint64_t>;
    using StrideC = AscendC::Std::tuple<uint64_t, ::Act::Gemm::_1>;
    using CType = GemmType<DTYPE_Y, AscendC::Layout<ShapeC, StrideC>>;

    using DtypeBias = AscendC::Std::conditional_t<params.biasTypeSameAsX, DTYPE_X, float>;
    using BiasType =
        GemmType<DtypeBias, AscendC::Layout<AscendC::Std::tuple<uint64_t>, AscendC::Std::tuple<::Act::Gemm::_1>>>;

    using DispatchPolicyMmad = MmadAPrefetchBAntiquantScmc<SUB_BLOCK_NUM>;
    using BlockMmad = Block::BlockMmadAct<DispatchPolicyMmad, TileShapeL1, TileShapeL0, AType, BType, CType, BiasType>;

    using DispatchPolicyPrologue = typename ConfigBAntiquantScmc<
        DTYPE_X, DTYPE_ANTIQUANT_SCALE, params.isWeightNz, params.transB, DTYPE_X, params.ubMte2InnerSize,
        params.ubMte2BufNum, params.hasAntiquantOffset, SUB_BLOCK_NUM>::Type;
    using BlockPrologue = Prologue::Block::BlockPrologue<DispatchPolicyPrologue, BType, ScaleType, TileShapeL1>;

    using Kernel = Kernel::KernelMatmulAPrefetchBAntiquant<
        ProblemShape, BlockMmad, BlockPrologue, Scheduler::TileSchedulerTailResplitExpanded>;

    __aicore__ inline void operator()(
        GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale,
        GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
    {
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2ASTilingData, tilingDataIn, tiling);
        auto problemShape = AscendC::Std::make_tuple(tilingDataIn.mSize, tilingDataIn.nSize, tilingDataIn.kSize);

        typename BlockMmad::Arguments mmadArgs{
            .ptrA = x,
            .ptrC = y,
            .ptrBias = bias,
            .layoutA = AscendC::MakeLayout(
                XWeightShapeObj<false>{}(tilingDataIn.mSize, tilingDataIn.kSize),
                XWeightStride<
                    !params.transA, false, DTYPE_X, DTYPE_WEIGHT, params.antiquantType == QuantType::PER_GROUP>{}(
                    tilingDataIn.mSize, tilingDataIn.kSize)),
            .layoutC = AscendC::MakeLayout(
                AscendC::MakeShape(tilingDataIn.mSize, tilingDataIn.nSize),
                AscendC::MakeStride(tilingDataIn.nSize, ::Act::Gemm::_1{})),
            .layoutBias =
                AscendC::MakeLayout(AscendC::MakeShape(tilingDataIn.nSize), AscendC::MakeStride(::Act::Gemm::_1{}))};
        typename BlockPrologue::Arguments prologueArgs{
            .ptrB = weight,
            .ptrScale = antiquantScale,
            .ptrOffset = antiquantOffset,
            .layoutB = AscendC::MakeLayout(
                XWeightShapeObj<params.isWeightNz>{}(tilingDataIn.nSize, tilingDataIn.kSize),
                XWeightStride<
                    params.transB, params.isWeightNz, DTYPE_X, DTYPE_WEIGHT,
                    params.antiquantType == QuantType::PER_GROUP>{}(tilingDataIn.nSize, tilingDataIn.kSize)),
            .layoutScale = AscendC::MakeLayout(
                ScaleOffsetShapeObj<params.antiquantType>{}(
                    tilingDataIn.nSize, tilingDataIn.kSize, tilingDataIn.groupSize),
                ScaleOffsetStride<params.transB, params.antiquantType>{}(
                    tilingDataIn.nSize, tilingDataIn.kSize, tilingDataIn.groupSize)),
            .antiQuantGroupSize = tilingDataIn.groupSize};

        typename Scheduler::TileSchedulerTailResplitExpanded::Arguments schedulerArgs{};

        typename Kernel::Arguments args{
            .problemShape = problemShape, .mmad = mmadArgs, .prologue = prologueArgs, .scheduler = schedulerArgs};
        auto kernelParams = Kernel::ToUnderlyingArguments(args, &tilingDataIn);
        Kernel op;
        op(kernelParams);
    }
};

template <uint64_t TILING_KEY>
DEVICE void InvokeActKernel(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale, GM_ADDR quantOffset,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    constexpr QuantType ANTIQUANT_TYPE = static_cast<QuantType>(TILING_KEY / 1000UL % 10UL);
    if constexpr (
        ANTIQUANT_TYPE == QuantType::PER_GROUP && (ORIG_DTYPE_X == DT_BF16 || ORIG_DTYPE_X == DT_FLOAT16) &&
        (ORIG_DTYPE_WEIGHT == DT_INT4)) {
        InvokeActA16W4PergroupKernel<TILING_KEY>(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, workspace, tiling);
    } else {
        ScmcKernel<TILING_KEY>{}(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, workspace, tiling);
    }
}
} // namespace WeightQuantBatchMatmulV2::Arch35::Act

#define KERNEL_PARAMS x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, workspace, tiling

#endif