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
 * \file quant_matmul_activation_sigmoid_mul_arch9201.h
 * \brief DAV9201 SigmoidMul MXFP8 epilogue with paired MX groups in each UB row.
 * Adapted from Blaze's block_epilogue_sigmoid_mul_mx_quant.h.
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "tensor_api/tensor.h"
#include "blaze/epilogue/tile/compute.h"
#include "quant_matmul_activation_quant_tiling_data.h"

namespace QMMAQ {
namespace Gemm = Blaze::Gemm;
namespace Tile = Blaze::Epilogue::Tile;

#define QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS \
    template <typename DataTypeOut_, typename DataTypeIn_, typename DataTypeMul_>
#define QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS DataTypeOut_, DataTypeIn_, DataTypeMul_

template <typename DataTypeOut_, typename DataTypeIn_ = float, typename DataTypeMul_ = bfloat16_t>
class SigmoidMulMxQuantArch9201 {
public:
    using DataTypeOut = DataTypeOut_;
    using DataTypeIn = DataTypeIn_;
    using DataTypeMul = DataTypeMul_;
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = asc::te::coord<int64_t, int64_t>;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    struct Params {
        GM_ADDR yGmAddr{nullptr};
        GM_ADDR yScaleGmAddr{nullptr};
        GM_ADDR mulGmAddr{nullptr};
        uint32_t scaleAlg{0};
        Params() = default;
    };

    static_assert(AscendC::IsSameType<DataTypeIn, float>::value,
                  "SigmoidMulMxQuantArch9201 only supports float L0C input.");
    static_assert(AscendC::IsSameType<DataTypeMul, bfloat16_t>::value,
                  "SigmoidMulMxQuantArch9201 only supports BF16 multiplication input.");
    static_assert(AscendC::IsSameType<DataTypeOut, fp8_e4m3fn_t>::value ||
                      AscendC::IsSameType<DataTypeOut, fp8_e5m2_t>::value,
                  "SigmoidMulMxQuantArch9201 only supports FP8 output.");

    __aicore__ inline SigmoidMulMxQuantArch9201()
    {
        if ASCEND_IS_AIV {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        }
    }

    __aicore__ inline ~SigmoidMulMxQuantArch9201()
    {
        if ASCEND_IS_AIV {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        }
    }

    __aicore__ inline void Init(const Params& params);
    __aicore__ inline void operator()(const BlockShape& blockShape, const BlockCoord& blockCoord);
    __aicore__ inline void UpdateGlobalAddr(const BlockCoord& baseOffset);
    __aicore__ inline void UpdateNextProblem(const ProblemShape& problemShape);

private:
    static constexpr uint32_t MX_GROUP_SHIFT = 5;
    static constexpr uint32_t MX_GROUP_SIZE = 32;
    static constexpr uint32_t MX_GROUP_MASK = MX_GROUP_SIZE - 1;
    static constexpr uint32_t MAX_TILE_ELEMENTS = ARCH92_MAX_TILE_ROWS * ARCH92_MAX_CUBE_TILE_COLUMNS;
    static_assert(DAV9201_SIGMOID_N_ALIGN == 2 * MX_GROUP_SIZE);
    static constexpr uint64_t L2_CACHE_SECTOR_BYTES = 128;
    static constexpr uint64_t MUL_L2_BYPASS_BURST_ALIGN_BYTES = 512;
    // Unbiased FP8 exponents shifted into the BF16 exponent-field position.
    static constexpr uint16_t FP8_E4M3_MAX_EXP_BITS = 0x0400;
    static constexpr uint16_t FP8_E5M2_MAX_EXP_BITS = 0x0780;
    static constexpr float FP8_E4M3_MAX_VALUE = 448.0F;
    static constexpr float FP8_E5M2_MAX_VALUE = 57344.0F;
    // Additive bit bias for DYN_DTYPE_RANGE; unused by OCP/CUBLAS.
    static constexpr uint16_t MX_SCALE_ADD_VALUE_BITS = 0x003f;
    static constexpr uint32_t SCALE_ALG_CUBLAS = 1;
    static constexpr int8_t FLOAT_OVERFLOW_MODE_CTRL_BIT = 60;

    // Per-AIV UB layout: up to 128 rows x 256 columns; byte offsets from the UB base, aligned to 32B.
    // Region start                   Byte range [begin, end)  Size     Storage
    // 0                               [     0, 131072)         128 KiB  FP32 matmul input
    // QUANT_OUTPUT_UB_OFFSET          [131072, 163840)          32 KiB  FP8 quantized output
    // QUANT_SCALE_UB_OFFSET           [163840, 164864)           1 KiB  E8M0 scale bytes
    // MUL_OUTPUT_UB_OFFSET            [164864, 230400)          64 KiB  BF16 B, then C in place
    // GROUP_MAX_UB_OFFSET             [230400, 232448)           2 KiB  Group max exponent or abs bits
    // SCALE_RECIPROCAL_UB_OFFSET      [232448, 234496)           2 KiB  BF16 scale reciprocal bits
    // PADDED_QUANT_SCALE_UB_OFFSET    [234496, 238592)           4 KiB  Row-padded E8M0 scales
    // Total: 238592 bytes (233 KiB) per AIV.
    static constexpr uint64_t QUANT_OUTPUT_UB_OFFSET = static_cast<uint64_t>(MAX_TILE_ELEMENTS) * sizeof(DataTypeIn);
    static constexpr uint64_t QUANT_SCALE_UB_OFFSET = QUANT_OUTPUT_UB_OFFSET + MAX_TILE_ELEMENTS * sizeof(int8_t);
    static constexpr uint64_t MUL_OUTPUT_UB_OFFSET = QUANT_SCALE_UB_OFFSET +
                                                     MAX_TILE_ELEMENTS / MX_GROUP_SIZE * sizeof(int8_t);
    static constexpr uint64_t GROUP_MAX_UB_OFFSET = MUL_OUTPUT_UB_OFFSET + MAX_TILE_ELEMENTS * sizeof(bfloat16_t);
    static constexpr uint64_t SCALE_RECIPROCAL_UB_OFFSET = GROUP_MAX_UB_OFFSET +
                                                           MAX_TILE_ELEMENTS / MX_GROUP_SIZE * sizeof(uint16_t);
    static constexpr uint64_t PADDED_QUANT_SCALE_UB_OFFSET = SCALE_RECIPROCAL_UB_OFFSET +
                                                             MAX_TILE_ELEMENTS / MX_GROUP_SIZE * sizeof(uint16_t);
    static_assert(PADDED_QUANT_SCALE_UB_OFFSET + ARCH92_MAX_TILE_ROWS * AscendC::ONE_BLK_SIZE ==
                  DAV9201_SIGMOID_EPILOGUE_UB_BYTES);
    static constexpr uint16_t FP8_MAX_EXP_BITS = AscendC::IsSameType<DataTypeOut, fp8_e4m3fn_t>::value ?
                                                     FP8_E4M3_MAX_EXP_BITS :
                                                     FP8_E5M2_MAX_EXP_BITS;
    static constexpr float INV_FP8_MAX_VALUE = AscendC::IsSameType<DataTypeOut, fp8_e4m3fn_t>::value ?
                                                   1.0F / FP8_E4M3_MAX_VALUE :
                                                   1.0F / FP8_E5M2_MAX_VALUE;

    __aicore__ inline void CopyMulInput(uint16_t mSize, uint32_t nSize, uint32_t nAligned, uint64_t gmOffset);
    __aicore__ inline void ComputeMxQuant(uint32_t elementCount);
    __aicore__ inline void CopyOutputFromUb2Gm(uint16_t rowCount, uint32_t nSize, uint32_t nAligned, uint64_t gmOffset);
    __aicore__ inline void CopyScaleFromUb2Gm(uint16_t rowCount, uint32_t validScaleCols, uint32_t scaleCopyCols,
                                              uint32_t scaleUbStride, uint64_t gmOffset);
    __aicore__ inline void PadMxScaleRows(uint16_t rowCount, uint32_t validScaleCols, uint32_t scaleUbStride,
                                          uint32_t scaleCopyCols);

    static constexpr AscendC::Reg::CastTrait TO_FLOAT = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                         AscendC::Reg::MaskMergeMode::ZEROING,
                                                         AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::Reg::CastTrait TO_BF16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                        AscendC::Reg::MaskMergeMode::ZEROING,
                                                        AscendC::RoundMode::CAST_RINT};

    // B and C share a UB region. Each vector reads B before overwriting the same range with C.
    static __simd_vf__ inline void SigmoidMulVf(__ubuf__ DataTypeIn* gate, __ubuf__ DataTypeMul* mul, uint16_t rows,
                                                uint32_t cols, uint32_t stride)
    {
        constexpr uint32_t lanes = asc_get_vf_len() / sizeof(float);
        const uint16_t repeats = static_cast<uint16_t>((stride + lanes - 1U) / lanes);
        AscendC::Reg::RegTensor<float> one;
        AscendC::Reg::Duplicate(one, 1.0F);
        for (uint16_t row = 0; row < rows; ++row) {
            for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
                const uint32_t col = repeat * lanes;
                const uint32_t remaining = col < cols ? cols - col : 0U;
                const uint32_t paddedRemaining = stride - col;
                uint32_t valid = remaining < lanes ? remaining : lanes;
                uint32_t padded = paddedRemaining < lanes ? paddedRemaining : lanes;
                auto mask = AscendC::Reg::UpdateMask<float>(valid);
                auto storeMask = AscendC::Reg::UpdateMask<float>(padded);
                const uint32_t offset = row * stride + col;
                AscendC::Reg::RegTensor<float> gateValue;
                AscendC::Reg::LoadAlign(gateValue, gate + offset);
                AscendC::Reg::RegTensor<DataTypeMul> mulInput;
                AscendC::Reg::LoadAlign<DataTypeMul, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(mulInput, mul + offset);
                AscendC::Reg::RegTensor<float> mulValue;
                AscendC::Reg::Cast<float, DataTypeMul, TO_FLOAT>(mulValue, mulInput, mask);
                AscendC::Reg::RegTensor<float> denom;
                AscendC::Reg::Muls(denom, gateValue, -1.0F, mask);
                AscendC::Reg::Exp(denom, denom, mask);
                AscendC::Reg::Adds(denom, denom, 1.0F, mask);
                AscendC::Reg::RegTensor<float> sigmoid;
                AscendC::Reg::Div(sigmoid, one, denom, mask);
                AscendC::Reg::RegTensor<float> product;
                AscendC::Reg::Mul(product, sigmoid, mulValue, mask);
                // Clear every padded lane before MX quantization, including an unused scale group.
                AscendC::Reg::RegTensor<bfloat16_t> result;
                AscendC::Reg::Cast<bfloat16_t, float, TO_BF16>(result, product, mask);
                AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(mul + offset, result,
                                                                                             storeMask);
            }
        }
    }

    static __simd_vf__ inline void PadMxScaleRowsVf(__ubuf__ int8_t* src, __ubuf__ int8_t* dst, uint16_t rows,
                                                    uint32_t validCols, uint32_t srcRowStride, uint32_t copyCols)
    {
        auto storeMask = AscendC::Reg::UpdateMask<int8_t>(copyCols);
        auto validMask = AscendC::Reg::UpdateMask<int8_t>(validCols);
        AscendC::Reg::RegTensor<int8_t> zero;
        AscendC::Reg::Duplicate(zero, static_cast<int8_t>(0));
        for (uint16_t row = 0; row < rows; ++row) {
            AscendC::Reg::RegTensor<int8_t> value;
            AscendC::Reg::UnalignRegForLoad unalign;
            __ubuf__ int8_t* rowSource = src + static_cast<uint64_t>(row) * srcRowStride;
            AscendC::Reg::LoadUnAlignPre(unalign, rowSource);
            AscendC::Reg::LoadUnAlign(value, unalign, rowSource);
            AscendC::Reg::Select(value, value, zero, validMask);
            __ubuf__ int8_t* rowDestination = dst + static_cast<uint64_t>(row) * AscendC::ONE_BLK_SIZE;
            AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(rowDestination, value, storeMask);
        }
    }

    const Params* params_{nullptr};
    __gm__ int8_t* quantOutputGmAddr_{nullptr};
    __gm__ int8_t* quantScaleGmAddr_{nullptr};
    __gm__ DataTypeMul* mulGmAddr_{nullptr};

    uint64_t n_{0};
    uint64_t scaleRowStride_{0};
    uint32_t subBlockIdx_{0};
    bool useCublas_{false};
};

QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS
__aicore__ inline void SigmoidMulMxQuantArch9201<QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS>::Init(const Params& params)
{
    if ASCEND_IS_AIC {
        return;
    }
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL_BIT, FLOAT_OVERFLOW_MODE_CTRL_BIT>(0);
    params_ = &params;
    subBlockIdx_ = static_cast<uint32_t>(AscendC::GetSubBlockIdx());
    useCublas_ = params.scaleAlg == SCALE_ALG_CUBLAS;
    UpdateGlobalAddr({0, 0});
}

QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS
__aicore__ inline void SigmoidMulMxQuantArch9201<QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS>::UpdateGlobalAddr(
    const BlockCoord& baseOffset)
{
    if ASCEND_IS_AIV {
        mulGmAddr_ = reinterpret_cast<__gm__ DataTypeMul*>(params_->mulGmAddr) + asc::te::get<0>(baseOffset);
        quantOutputGmAddr_ = reinterpret_cast<__gm__ int8_t*>(params_->yGmAddr) + asc::te::get<0>(baseOffset);
        quantScaleGmAddr_ = reinterpret_cast<__gm__ int8_t*>(params_->yScaleGmAddr) + asc::te::get<1>(baseOffset);
    }
}

QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS
__aicore__ inline void SigmoidMulMxQuantArch9201<QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS>::UpdateNextProblem(
    const ProblemShape& problemShape)
{
    n_ = static_cast<uint64_t>(asc::te::get<Blaze::Gemm::MNK_N>(problemShape));
    const uint64_t scaleGroups = (n_ + MX_GROUP_MASK) >> MX_GROUP_SHIFT;
    scaleRowStride_ = scaleGroups + (scaleGroups & 1U);
}

QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS
__aicore__ inline void SigmoidMulMxQuantArch9201<QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS>::CopyMulInput(uint16_t mSize,
                                                                                                     uint32_t nSize,
                                                                                                     uint32_t nAligned,
                                                                                                     uint64_t gmOffset)
{
    auto srcGmAddr = mulGmAddr_ + gmOffset;
    auto src = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(srcGmAddr),
                                    Gemm::MakeNDExtLayout<DataTypeMul>(mSize, nSize, n_));
    auto dst = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, DataTypeMul>(MUL_OUTPUT_UB_OFFSET),
                                    Gemm::MakeNDExtLayout<DataTypeMul>(mSize, nSize, nAligned));
    // Conservative policy based on measurements without HBM reuse: bypass sector-aligned rows with wide bursts.
    // Use the actual copy width for tail splits, not baseN or the padded UB stride.
    const bool disableMulL2 = ((n_ * sizeof(DataTypeMul)) & (L2_CACHE_SECTOR_BYTES - 1UL)) == 0 &&
                              ((nSize * sizeof(DataTypeMul)) & (MUL_L2_BYPASS_BURST_ALIGN_BYTES - 1UL)) == 0 &&
                              (reinterpret_cast<uintptr_t>(srcGmAddr) & (L2_CACHE_SECTOR_BYTES - 1UL)) == 0;
    src.set_l2_cache_hint(disableMulL2 ? asc::te::cache_mode::disable : asc::te::cache_mode::normal);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    asc::te::copy(dst, src);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
}

QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS
__aicore__ inline void SigmoidMulMxQuantArch9201<QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS>::operator()(
    const BlockShape& blockShape, const BlockCoord& blockCoord)
{
    if ASCEND_IS_AIC {
        return;
    }
    const uint32_t singleM = static_cast<uint32_t>(asc::te::get<Blaze::Gemm::MNK_M>(blockShape));
    const uint32_t halfSingleM = Blaze::Gemm::CeilDiv(singleM, static_cast<uint32_t>(AscendC::GetTaskRation()));
    const uint16_t singleMInVec = static_cast<uint16_t>(subBlockIdx_ == 1 ? singleM - halfSingleM : halfSingleM);
    if (singleMInVec == 0) {
        Gemm::Sync::NotifyCube();
        return;
    }
    const uint64_t mOffset = subBlockIdx_ * halfSingleM;
    const uint32_t singleN = static_cast<uint32_t>(asc::te::get<Blaze::Gemm::MNK_N>(blockShape));
    const uint32_t nAligned = Gemm::CeilAlign(singleN, DAV9201_SIGMOID_N_ALIGN);
    const uint32_t elementCount = static_cast<uint32_t>(singleMInVec) * nAligned;

    CopyMulInput(singleMInVec, singleN, nAligned, asc::te::get<0>(blockCoord) + mOffset * n_);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<SigmoidMulVf>(reinterpret_cast<__ubuf__ DataTypeIn*>(0),
                              reinterpret_cast<__ubuf__ DataTypeMul*>(MUL_OUTPUT_UB_OFFSET), singleMInVec, singleN,
                              nAligned);
    // MX quantization only reads the BF16 result; the FP32 input can be reused by Fixpipe.
    Gemm::Sync::NotifyCube();
    ComputeMxQuant(elementCount);
    // Quantize is the last reader of C; the next tile may now load B into this region.
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);

    const uint32_t scaleUbStride = nAligned >> MX_GROUP_SHIFT;
    const uint32_t validScaleCols = (singleN + MX_GROUP_MASK) >> MX_GROUP_SHIFT;
    const uint32_t scaleOffset = static_cast<uint32_t>(asc::te::get<1>(blockCoord));
    const uint32_t totalScaleCols = static_cast<uint32_t>((n_ + MX_GROUP_MASK) >> MX_GROUP_SHIFT);
    const bool isLastNTile = asc::te::get<0>(blockCoord) % n_ + singleN == n_;
    const bool copyRowPadding = isLastNTile && (totalScaleCols & 1U) != 0U;
    const uint32_t scaleCopyCols = validScaleCols + static_cast<uint32_t>(copyRowPadding);
    if (copyRowPadding) {
        PadMxScaleRows(singleMInVec, validScaleCols, scaleUbStride, scaleCopyCols);
    }
    const uint64_t yOffset = asc::te::get<0>(blockCoord) + mOffset * n_;
    const uint64_t yScaleOffset = scaleOffset + mOffset * scaleRowStride_;
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    CopyOutputFromUb2Gm(singleMInVec, singleN, nAligned, yOffset);
    // Copy valid groups without overlapping the next 32-column tile. The final tile also publishes the row padding.
    CopyScaleFromUb2Gm(singleMInVec, validScaleCols, scaleCopyCols, scaleUbStride, yScaleOffset);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
}

QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS
__aicore__ inline void SigmoidMulMxQuantArch9201<QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS>::CopyOutputFromUb2Gm(
    uint16_t rowCount, uint32_t nSize, uint32_t nAligned, uint64_t gmOffset)
{
    const int64_t nValid = static_cast<int64_t>(nSize);
    const int64_t nUbAligned = static_cast<int64_t>(nAligned);
    auto ubLayout = Gemm::MakeNDExtLayout(static_cast<int64_t>(rowCount), nValid, nUbAligned);
    auto gmLayout = Gemm::MakeNDExtLayout(static_cast<int64_t>(rowCount), nValid, static_cast<int64_t>(n_));
    auto outUb = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(QUANT_OUTPUT_UB_OFFSET),
                                      ubLayout);
    auto outGm = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(quantOutputGmAddr_ + gmOffset),
                                      gmLayout);
    asc::te::copy(outGm, outUb);
}

QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS
__aicore__ inline void SigmoidMulMxQuantArch9201<QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS>::CopyScaleFromUb2Gm(
    uint16_t rowCount, uint32_t validScaleCols, uint32_t scaleCopyCols, uint32_t scaleUbStride, uint64_t gmOffset)
{
    const bool needsScalePadding = scaleCopyCols != validScaleCols;
    const int64_t ubStride = needsScalePadding ? AscendC::ONE_BLK_SIZE : scaleUbStride;
    const uint64_t ubOffset = needsScalePadding ? PADDED_QUANT_SCALE_UB_OFFSET : QUANT_SCALE_UB_OFFSET;
    auto ubLayout = Gemm::MakeNDExtLayout(static_cast<int64_t>(rowCount), static_cast<int64_t>(scaleCopyCols),
                                          ubStride);
    auto gmLayout = Gemm::MakeNDExtLayout(static_cast<int64_t>(rowCount), static_cast<int64_t>(scaleCopyCols),
                                          static_cast<int64_t>(scaleRowStride_));
    auto outUb = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubOffset), ubLayout);
    auto outGm = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(quantScaleGmAddr_ + gmOffset),
                                      gmLayout);
    asc::te::copy(outGm, outUb);
}

QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS
__aicore__ inline void SigmoidMulMxQuantArch9201<QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS>::PadMxScaleRows(
    uint16_t rowCount, uint32_t validScaleCols, uint32_t scaleUbStride, uint32_t scaleCopyCols)
{
    asc_vf_call<PadMxScaleRowsVf>(reinterpret_cast<__ubuf__ int8_t*>(QUANT_SCALE_UB_OFFSET),
                                  reinterpret_cast<__ubuf__ int8_t*>(PADDED_QUANT_SCALE_UB_OFFSET), rowCount,
                                  validScaleCols, scaleUbStride, scaleCopyCols);
}

QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS
__aicore__ inline void SigmoidMulMxQuantArch9201<QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS>::ComputeMxQuant(
    uint32_t elementCount)
{
    const uint32_t scaleCount = elementCount >> MX_GROUP_SHIFT;
    auto dataLayout = Gemm::MakeNDExtLayout<int8_t>(1, static_cast<int64_t>(elementCount),
                                                    static_cast<int64_t>(elementCount));
    auto scaleLayout = Gemm::MakeNDExtLayout<int8_t>(1, static_cast<int64_t>(scaleCount),
                                                     static_cast<int64_t>(scaleCount));
    auto productTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, bfloat16_t>(MUL_OUTPUT_UB_OFFSET), dataLayout);
    // OCP stores BF16 exponent bits; CUBLAS stores absolute BF16 value bits.
    auto groupMaxTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, uint16_t>(GROUP_MAX_UB_OFFSET), scaleLayout);
    auto quantScaleTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(QUANT_SCALE_UB_OFFSET), scaleLayout);
    auto scaleReciprocalTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, uint16_t>(SCALE_RECIPROCAL_UB_OFFSET), scaleLayout);
    auto quantOutputTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(QUANT_OUTPUT_UB_OFFSET), dataLayout);
    const bool useCublas = useCublas_;
    Tile::MxQuantConfig mxQuantConfig{useCublas ? Tile::MxScaleAlg::CUBLAS : Tile::MxScaleAlg::OCP, FP8_MAX_EXP_BITS,
                                      INV_FP8_MAX_VALUE, MX_SCALE_ADD_VALUE_BITS, false};
    Tile::MxQuant<DataTypeOut> mxQuant;
    mxQuant.GroupMaxExp(productTensor, groupMaxTensor, elementCount, useCublas);
    // Wait for the previous MTE3 copies before GenScale/Quantize reuse the scale/output buffers.
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    mxQuant.GenScale(groupMaxTensor, quantScaleTensor, scaleReciprocalTensor, mxQuantConfig, scaleCount);
    // FP8 quantization uses RINT.
    mxQuant.Quantize(productTensor, scaleReciprocalTensor, quantOutputTensor, elementCount);
}

#undef QMMAQ_9201_SIGMOID_MUL_CLASS_TEMPLATE_PARAMS
#undef QMMAQ_9201_SIGMOID_MUL_TEMPLATE_ARGS

} // namespace QMMAQ
