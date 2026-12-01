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
 * \file quant_matmul_activation_mx_quant.h
 * \brief Shared kernel assembly for activation and MX quantization epilogues.
 */
#pragma once
#include "quant_matmul_activation_quant_tiling_data.h"
#include "quant_matmul_activation_quant_tiling_key.h"
#include "blaze/epilogue/block/block_epilogue_gelu_mx_quant.h"
#include "blaze/epilogue/block/block_epilogue_swiglu_mx_quant.h"
#include "blaze/epilogue/block/block_epilogue_swish_mx_quant.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
#include "blaze/epilogue/tile/compute.h"
#include "blaze/gemm/utils/layout_utils.h"
#else
#include "blaze/epilogue/block/block_epilogue_sigmoid_mul_mx_quant.h"
#endif
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "tensor_api/tensor.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#include "cmct/block/block_mmad_mx.h"
#include "cmct/block/block_scheduler_qbmm.h"
#include "cmct/utils/coord_utils.h"
#else
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/gemm/kernel/kernel_qbmm_mx_activation_quant.h"
#endif

namespace QMMAQ {

namespace Epilogue = Blaze::Epilogue::Block;

constexpr uint32_t MX_GROUP_SIZE = 32;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
constexpr uint32_t SIGMOID_N_ALIGN = DAV9201_SIGMOID_N_ALIGN;
#else
constexpr uint32_t SIGMOID_N_ALIGN = MX_GROUP_SIZE;
#endif

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
namespace Gemm = Blaze::Gemm;
namespace Tile = Blaze::Epilogue::Tile;

// DAV9201 uses a 64-column UB stride and a separate buffer for repacked E8M0 rows.
template <typename DataTypeOut>
class SigmoidMulMxQuant {
public:
    using DataTypeIn = float;
    using DataTypeMul = bfloat16_t;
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

    static_assert(AscendC::IsSameType<DataTypeOut, fp8_e4m3fn_t>::value ||
                      AscendC::IsSameType<DataTypeOut, fp8_e5m2_t>::value,
                  "SigmoidMulMxQuant only supports FP8 output.");

    __aicore__ inline SigmoidMulMxQuant()
    {
        if ASCEND_IS_AIV {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        }
    }

    __aicore__ inline ~SigmoidMulMxQuant()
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
    static constexpr uint32_t MX_GROUP_MASK = MX_GROUP_SIZE - 1;
    static constexpr uint32_t MAX_TILE_ELEMENTS = 128 * 256;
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
    // DAV9201 scale repacking uses unaligned vector loads from the compact E8M0 rows.
    static constexpr uint64_t QUANT_OUTPUT_UB_OFFSET = static_cast<uint64_t>(MAX_TILE_ELEMENTS) * sizeof(DataTypeIn);
    static constexpr uint64_t QUANT_SCALE_UB_OFFSET = QUANT_OUTPUT_UB_OFFSET + MAX_TILE_ELEMENTS * sizeof(int8_t);
    static constexpr uint64_t MUL_OUTPUT_UB_OFFSET = QUANT_SCALE_UB_OFFSET +
                                                     MAX_TILE_ELEMENTS / MX_GROUP_SIZE * sizeof(int8_t) +
                                                     DAV9201_SIGMOID_SCALE_READ_TAIL_BYTES;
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
    __aicore__ inline void CopyScaleFromUb2Gm(uint16_t rowCount, uint32_t scaleCopyCols, uint32_t scaleUbStride,
                                              bool repackScaleRows, uint64_t gmOffset);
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
        static_assert(DAV9201_SIGMOID_SCALE_READ_TAIL_BYTES >= asc_get_vf_len() + AscendC::ONE_BLK_SIZE);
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
    bool useCublas_{false};
};

template <typename DataTypeOut>
__aicore__ inline void SigmoidMulMxQuant<DataTypeOut>::Init(const Params& params)
{
    if ASCEND_IS_AIC {
        return;
    }
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL_BIT, FLOAT_OVERFLOW_MODE_CTRL_BIT>(0);
    params_ = &params;
    useCublas_ = params.scaleAlg == SCALE_ALG_CUBLAS;
    UpdateGlobalAddr({0, 0});
}

template <typename DataTypeOut>
__aicore__ inline void SigmoidMulMxQuant<DataTypeOut>::UpdateGlobalAddr(const BlockCoord& baseOffset)
{
    if ASCEND_IS_AIV {
        mulGmAddr_ = reinterpret_cast<__gm__ DataTypeMul*>(params_->mulGmAddr) + asc::te::get<0>(baseOffset);
        quantOutputGmAddr_ = reinterpret_cast<__gm__ int8_t*>(params_->yGmAddr) + asc::te::get<0>(baseOffset);
        quantScaleGmAddr_ = reinterpret_cast<__gm__ int8_t*>(params_->yScaleGmAddr) + asc::te::get<1>(baseOffset);
    }
}

template <typename DataTypeOut>
__aicore__ inline void SigmoidMulMxQuant<DataTypeOut>::UpdateNextProblem(const ProblemShape& problemShape)
{
    n_ = static_cast<uint64_t>(asc::te::get<Blaze::Gemm::MNK_N>(problemShape));
    const uint64_t scaleGroups = (n_ + MX_GROUP_MASK) >> MX_GROUP_SHIFT;
    scaleRowStride_ = scaleGroups + (scaleGroups & 1U);
}

template <typename DataTypeOut>
__aicore__ inline void SigmoidMulMxQuant<DataTypeOut>::CopyMulInput(uint16_t mSize, uint32_t nSize, uint32_t nAligned,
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

template <typename DataTypeOut>
__aicore__ inline void SigmoidMulMxQuant<DataTypeOut>::operator()(const BlockShape& blockShape,
                                                                  const BlockCoord& blockCoord)
{
    if ASCEND_IS_AIC {
        return;
    }
    const uint16_t rowCount = static_cast<uint16_t>(asc::te::get<Blaze::Gemm::MNK_M>(blockShape));
    const uint32_t singleN = static_cast<uint32_t>(asc::te::get<Blaze::Gemm::MNK_N>(blockShape));
    const uint32_t nAligned = Gemm::CeilAlign(singleN, SIGMOID_N_ALIGN);
    const uint32_t elementCount = static_cast<uint32_t>(rowCount) * nAligned;
    const uint64_t yOffset = static_cast<uint64_t>(asc::te::get<0>(blockCoord));

    CopyMulInput(rowCount, singleN, nAligned, yOffset);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<SigmoidMulVf>(reinterpret_cast<__ubuf__ DataTypeIn*>(0),
                              reinterpret_cast<__ubuf__ DataTypeMul*>(MUL_OUTPUT_UB_OFFSET), rowCount, singleN,
                              nAligned);
    // MX quantization only reads the BF16 result; the FP32 input can be reused by Fixpipe.
    Gemm::Sync::NotifyCube();
    ComputeMxQuant(elementCount);
    // Quantize is the last reader of C; the next tile may now load B into this region.
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);

    const uint32_t scaleUbStride = nAligned >> MX_GROUP_SHIFT;
    const uint32_t validScaleCols = (singleN + MX_GROUP_MASK) >> MX_GROUP_SHIFT;
    const uint32_t totalScaleCols = static_cast<uint32_t>((n_ + MX_GROUP_MASK) >> MX_GROUP_SHIFT);
    const bool isLastNTile = yOffset % n_ + singleN == n_;
    const bool copyRowPadding = isLastNTile && (totalScaleCols & 1U) != 0U;
    const uint32_t scaleCopyCols = validScaleCols + static_cast<uint32_t>(copyRowPadding);
    // MTE3 requires compact UB rows or a 32-byte-aligned source stride.
    const bool repackScaleRows = copyRowPadding ||
                                 (scaleUbStride != scaleCopyCols && scaleUbStride % AscendC::ONE_BLK_SIZE != 0U);
    if (repackScaleRows) {
        PadMxScaleRows(rowCount, validScaleCols, scaleUbStride, scaleCopyCols);
    }
    const uint64_t yScaleOffset = static_cast<uint64_t>(asc::te::get<1>(blockCoord));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    CopyOutputFromUb2Gm(rowCount, singleN, nAligned, yOffset);
    // Copy valid groups without overlapping the next 32-column tile. The final tile also publishes the row padding.
    CopyScaleFromUb2Gm(rowCount, scaleCopyCols, scaleUbStride, repackScaleRows, yScaleOffset);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
}

template <typename DataTypeOut>
__aicore__ inline void SigmoidMulMxQuant<DataTypeOut>::CopyOutputFromUb2Gm(uint16_t rowCount, uint32_t nSize,
                                                                           uint32_t nAligned, uint64_t gmOffset)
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

template <typename DataTypeOut>
__aicore__ inline void SigmoidMulMxQuant<DataTypeOut>::CopyScaleFromUb2Gm(uint16_t rowCount, uint32_t scaleCopyCols,
                                                                          uint32_t scaleUbStride, bool repackScaleRows,
                                                                          uint64_t gmOffset)
{
    const int64_t ubStride = repackScaleRows ? AscendC::ONE_BLK_SIZE : scaleUbStride;
    const uint64_t ubOffset = repackScaleRows ? PADDED_QUANT_SCALE_UB_OFFSET : QUANT_SCALE_UB_OFFSET;
    auto ubLayout = Gemm::MakeNDExtLayout(static_cast<int64_t>(rowCount), static_cast<int64_t>(scaleCopyCols),
                                          ubStride);
    auto gmLayout = Gemm::MakeNDExtLayout(static_cast<int64_t>(rowCount), static_cast<int64_t>(scaleCopyCols),
                                          static_cast<int64_t>(scaleRowStride_));
    auto outUb = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(ubOffset), ubLayout);
    auto outGm = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(quantScaleGmAddr_ + gmOffset),
                                      gmLayout);
    asc::te::copy(outGm, outUb);
}

template <typename DataTypeOut>
__aicore__ inline void SigmoidMulMxQuant<DataTypeOut>::PadMxScaleRows(uint16_t rowCount, uint32_t validScaleCols,
                                                                      uint32_t scaleUbStride, uint32_t scaleCopyCols)
{
    asc_vf_call<PadMxScaleRowsVf>(reinterpret_cast<__ubuf__ int8_t*>(QUANT_SCALE_UB_OFFSET),
                                  reinterpret_cast<__ubuf__ int8_t*>(PADDED_QUANT_SCALE_UB_OFFSET), rowCount,
                                  validScaleCols, scaleUbStride, scaleCopyCols);
}

template <typename DataTypeOut>
__aicore__ inline void SigmoidMulMxQuant<DataTypeOut>::ComputeMxQuant(uint32_t elementCount)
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
#endif

template <int EPILOGUE_TYPE, class OutType>
struct MxQuantEpilogueTraits;

template <class OutType>
struct MxQuantEpilogueTraits<TPL_EPILOGUE_GELU, OutType> {
    using BlockEpilogue = Epilogue::BlockEpilogueGeluMxQuant<OutType, float>;
    static constexpr bool CONCAT_N = false;

    template <class TilingData>
    __aicore__ static inline typename BlockEpilogue::Params MakeParams(GM_ADDR y, GM_ADDR yScale, GM_ADDR,
                                                                       const TilingData& data, uint32_t blockN)
    {
        return {y,
                yScale,
                static_cast<uint32_t>(data.baseM),
                blockN,
                static_cast<Epilogue::GeluAlg>(data.activationType),
                static_cast<Epilogue::QuantAlg>(data.scaleAlg),
                static_cast<Epilogue::ROUND_MODE_FP4>(data.roundMode),
                data.dstTypeMax};
    }
};

template <class OutType>
struct MxQuantEpilogueTraits<TPL_EPILOGUE_SWIGLU, OutType> {
    using BlockEpilogue = Epilogue::BlockEpilogueSwigluMxQuant<OutType, float, AscendC::fp8_e8m0_t>;
    // The MMAD produces [gate|linear]; the epilogue consumes N/2 output columns.
    static constexpr bool CONCAT_N = true;

    template <class TilingData>
    __aicore__ static inline typename BlockEpilogue::Params MakeParams(GM_ADDR y, GM_ADDR yScale, GM_ADDR,
                                                                       const TilingData& data, uint32_t blockN)
    {
        return {y, yScale, static_cast<uint32_t>(data.baseM), blockN, static_cast<uint32_t>(data.scaleAlg)};
    }
};

template <class OutType>
struct MxQuantEpilogueTraits<TPL_EPILOGUE_SILU, OutType> {
    using BlockEpilogue = Epilogue::BlockEpilogueSwishMxQuant<OutType, float>;
    static constexpr bool CONCAT_N = false;

    template <class TilingData>
    __aicore__ static inline typename BlockEpilogue::Params MakeParams(GM_ADDR y, GM_ADDR yScale, GM_ADDR,
                                                                       const TilingData& data, uint32_t blockN)
    {
        // SiLU uses scalar-beta Swish with beta fixed to 1.
        return {y, yScale, static_cast<uint32_t>(data.baseM), blockN, static_cast<uint32_t>(data.scaleAlg), 1.0F};
    }
};

template <class OutType>
struct MxQuantEpilogueTraits<TPL_EPILOGUE_SIGMOID_MUL, OutType> {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
    using BlockEpilogue = SigmoidMulMxQuant<OutType>;
#else
    using BlockEpilogue = Epilogue::BlockEpilogueSigmoidMulMxQuant<OutType, float>;
#endif
    static constexpr bool CONCAT_N = false;

    template <class TilingData>
    __aicore__ static inline typename BlockEpilogue::Params MakeParams(GM_ADDR y, GM_ADDR yScale, GM_ADDR x3,
                                                                       const TilingData& data, uint32_t)
    {
        return {y, yScale, x3, static_cast<uint32_t>(data.scaleAlg)};
    }
};

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
namespace CmctGemm = Cmct::Gemm;
namespace Sync = Blaze::Gemm::Sync;

template <class AType, class BType, class OutType, bool TransA, bool TransB, bool WeightNz, int Activation>
class QuantMatmulActivationMxQuantArch92 {
    using EpilogueTraits = MxQuantEpilogueTraits<Activation, OutType>;
    static constexpr bool IS_SWIGLU = EpilogueTraits::CONCAT_N;
    static constexpr bool IS_SIGMOID_MUL = Activation == TPL_EPILOGUE_SIGMOID_MUL;
    static constexpr bool IS_FP4 = AscendC::IsSameType<AType, fp4x2_e2m1_t>::value;
    static constexpr int64_t ACTIVATION_BRANCHES = IS_SWIGLU ? 2 : 1;
    static constexpr int64_t MX_SCALE_PAIR_ELEMENTS = 2 * MX_GROUP_SIZE;
    static constexpr int64_t UB_N_ALIGN = IS_SIGMOID_MUL ? SIGMOID_N_ALIGN : MX_GROUP_SIZE;
    static constexpr uint32_t FP32_INPUT_ELEMENTS = ARCH92_MAX_TILE_ROWS * ARCH92_MAX_CUBE_TILE_COLUMNS;

    using NdA = typename AscendC::Conditional<TransA, CmctGemm::layout::ColumnMajor, CmctGemm::layout::RowMajor>::type;
    using NdB = typename AscendC::Conditional<TransB, CmctGemm::layout::ColumnMajor, CmctGemm::layout::RowMajor>::type;
    using NzB = typename AscendC::Conditional<TransB, CmctGemm::layout::Zn, CmctGemm::layout::Nz>::type;
    using LayoutB = typename AscendC::Conditional<WeightNz, NzB, NdB>::type;
    using LayoutC = CmctGemm::layout::RowMajorAlign;
    static constexpr auto FORMAT_B = CmctGemm::TagToFormat<LayoutB>::format;
    static constexpr auto CMCT_ND_FORMAT = CmctGemm::TagToFormat<CmctGemm::layout::RowMajor>::format;
    using TileShape = AscendC::Shape<CmctGemm::_0, CmctGemm::_0, CmctGemm::_0>;
    using Scheduler = CmctGemm::Block::BlockSchedulerQuantBatchMatmulV3<CmctGemm::MatmulShape, TileShape, TileShape, 0,
                                                                        TransA, TransB, AType>;
    using BlockMmad = CmctGemm::Block::BlockMmadMx<CmctGemm::MatmulWithScale<>, TileShape, TileShape, AType, NdA, BType,
                                                   LayoutB, float, LayoutC, float, LayoutC, void>;
    using Coordinate = CmctGemm::Coordinate<TransA, TransB, CMCT_ND_FORMAT, FORMAT_B, CMCT_ND_FORMAT>;
    using BlockEpilogue = typename EpilogueTraits::BlockEpilogue;
    using MxMode = CmctGemm::QuantBatchMatmul::QuantMode;

    struct Inputs {
        AscendC::GlobalTensor<AType> a;
        AscendC::GlobalTensor<BType> b;
        AscendC::GlobalTensor<AscendC::fp8_e8m0_t> scaleA;
        AscendC::GlobalTensor<AscendC::fp8_e8m0_t> scaleB;
        AscendC::GlobalTensor<float> bias;
    };

public:
    __aicore__ inline void Run(GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR x3,
                               GM_ADDR y, GM_ADDR yScale, const QMMAQArch92TilingData& tiling)
    {
        const auto& data = tiling.matmul;
        const int64_t outputN = data.n / ACTIVATION_BRANCHES;
        const int64_t blockN = data.baseN / ACTIVATION_BRANCHES;
        const CmctGemm::MatmulShape shape{data.m, outputN, data.k, data.batchCount};
        const typename Scheduler::Params schedule{data.baseM, blockN, 1, 1, 1, 1, 0, 0, tiling.windowLen};
        Scheduler scheduler(shape, schedule);

        if ASCEND_IS_AIC {
            AscendC::TPipe pipe;
            BlockMmad cube;
            cube.Init({data.m, data.n, data.k}, {data.baseM, blockN, data.baseK, 0},
                      {data.kL1, data.scaleKL1, data.nBufferNum}, data.isBias, false);
            Inputs input;
            input.a.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(a));
            input.b.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(b));
            input.scaleA.SetGlobalBuffer(reinterpret_cast<__gm__ AscendC::fp8_e8m0_t*>(scaleA));
            input.scaleB.SetGlobalBuffer(reinterpret_cast<__gm__ AscendC::fp8_e8m0_t*>(scaleB));
            if (data.isBias) {
                input.bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias));
            }

            RunCube(data, shape, blockN, scheduler, cube, input);
        }
        if ASCEND_IS_AIV {
            RunVector(data, shape, blockN, scheduler, x3, y, yScale);
        }
    }

private:
    __aicore__ static inline int64_t BroadcastBatchIndex(int64_t index, const uint32_t (&output)[4],
                                                         const uint32_t (&input)[4])
    {
        int64_t offset = 0;
        int64_t stride = 1;
        for (int32_t i = 3; i >= 0; --i) {
            offset += input[i] == 1U ? 0 : (index % output[i]) * stride;
            index /= output[i];
            stride *= input[i];
        }
        return offset;
    }

    __aicore__ inline void RunCube(const QMMAQTilingData& data, const CmctGemm::MatmulShape& shape, int64_t blockN,
                                   Scheduler& scheduler, BlockMmad& cube, const Inputs& input)
    {
        const uint32_t batchA[4]{data.batchA1, data.batchA2, data.batchA3, data.batchA4};
        const uint32_t batchB[4]{data.batchB1, data.batchB2, data.batchB3, data.batchB4};
        const uint32_t batchC[4]{data.batchC1, data.batchC2, data.batchC3, data.batchC4};
        const int64_t scaleK = 2 * CmctGemm::CeilDiv(static_cast<int64_t>(data.k), MX_SCALE_PAIR_ELEMENTS);
        constexpr int32_t weightC0 = IS_FP4 ? CmctGemm::C0_SIZE_B4 : CmctGemm::C0_SIZE_B8;
        Coordinate offset(data.m, data.n, data.k, data.baseM, blockN, data.baseK);
        bool inputInUse = false;

        for (int64_t batch = 0; batch < shape.b; ++batch) {
            const int64_t aBatch = BroadcastBatchIndex(batch, batchC, batchA);
            const int64_t bBatch = BroadcastBatchIndex(batch, batchC, batchB);
            const int64_t aOffset = offset.GetAOffset(0, 0, aBatch);
            const int64_t bOffset = offset.GetBOffset(0, 0, bBatch, weightC0);
            const int64_t biasOffset = data.biasThreeDim ? batch * data.n : 0;
            typename Scheduler::BlockCoord coord;
            while (scheduler.GetTileIdx(coord)) {
                const auto tile = scheduler.template GetBlockShape<MxMode::MX_PERGROUP_MODE, MxMode::MX_PERGROUP_MODE,
                                                                   FORMAT_B>(coord);
                const int64_t columns = CmctGemm::Get<1>(tile);
                const auto rowStride = static_cast<uint32_t>(IS_SWIGLU ? 2 * columns :
                                                                         CmctGemm::CeilAlign(columns, UB_N_ALIGN));
                if (inputInUse) {
                    Sync::WaitForVector();
                }

                for (int64_t branch = 0; branch < ACTIVATION_BRANCHES; ++branch) {
                    const auto global = offset.template GetQuantOffset<MxMode::MX_PERGROUP_MODE, AType>(
                        CmctGemm::Get<0>(coord), CmctGemm::Get<1>(coord), 0, branch * shape.n);
                    AscendC::GlobalTensor<float> biasTile;
                    if (data.isBias) {
                        biasTile = input.bias[biasOffset + CmctGemm::Get<4>(global)];
                    }
                    // The two SwiGLU branches share a row stride. Both are
                    // complete before publishing the slot to Vector.
                    const uint32_t branchOffset = static_cast<uint32_t>(branch * columns);
                    // Leave the fixed FP32 region accessible for the final
                    // unmasked vector load even when the valid tile ends earlier.
                    const AscendC::LocalTensor<float> output(AscendC::TPosition::VECCALC, branchOffset * sizeof(float),
                                                             FP32_INPUT_ELEMENTS - branchOffset);
                    cube(input.a[aOffset + CmctGemm::Get<0>(global)], input.b[bOffset + CmctGemm::Get<1>(global)],
                         input.scaleA[aBatch * data.m * scaleK + CmctGemm::Get<2>(global)],
                         input.scaleB[bBatch * data.n * scaleK + CmctGemm::Get<3>(global)], biasTile, output, tile,
                         rowStride);
                }

                Sync::NotifyVector();
                inputInUse = true;
            }
            scheduler.UpdateNextBatchBlockRoundParams();
        }
        if (inputInUse) {
            Sync::WaitForVector();
        }
    }

    __aicore__ static inline void RunVector(const QMMAQTilingData& data, const CmctGemm::MatmulShape& shape,
                                            int64_t blockN, Scheduler& scheduler, GM_ADDR x3, GM_ADDR y, GM_ADDR yScale)
    {
        const auto params = EpilogueTraits::MakeParams(y, yScale, x3, data, static_cast<uint32_t>(blockN));
        BlockEpilogue vector;
        vector.Init(params);
        if constexpr (IS_SWIGLU) {
            vector.UpdateNextProblem(typename BlockEpilogue::ProblemShape{shape.m, shape.n, shape.k});
        } else {
            vector.UpdateNextProblem(typename BlockEpilogue::ProblemShape{shape.m, shape.n, shape.k, shape.b});
        }

        const int64_t scaleRow = 2 * CmctGemm::CeilDiv(shape.n, MX_SCALE_PAIR_ELEMENTS);
        for (int64_t batch = 0; batch < shape.b; ++batch) {
            const int64_t outputBatchBytes = batch * shape.m * shape.n / (IS_FP4 ? 2 : 1);
            vector.UpdateGlobalAddr({outputBatchBytes, batch * shape.m * scaleRow});

            typename Scheduler::BlockCoord coord;
            while (scheduler.GetTileIdx(coord)) {
                const auto tile = scheduler.template GetBlockShape<MxMode::MX_PERGROUP_MODE, MxMode::MX_PERGROUP_MODE,
                                                                   FORMAT_B>(coord);
                const int64_t row = CmctGemm::Get<0>(coord) * data.baseM;
                const int64_t col = CmctGemm::Get<1>(coord) * blockN;
                Sync::WaitForCube();
                vector({CmctGemm::Get<0>(tile), CmctGemm::Get<1>(tile), 0, 0},
                       {row * shape.n + col, row * scaleRow + col / MX_GROUP_SIZE});
                // GELU and SiLU release the FP32 input from inside their epilogues.
                if constexpr (IS_SWIGLU) {
                    Sync::NotifyCube();
                }
            }
            scheduler.UpdateNextBatchBlockRoundParams();
        }
    }
};
#else

__aicore__ inline int64_t GetMxQuantBatchCount(const QMMAQTilingData& data) { return data.batchCount; }

__aicore__ inline int64_t GetMxQuantBatchCount(const QMMAQWithoutBatchTilingData&) { return 1; }

template <class BatchParams>
__aicore__ inline BatchParams MakeQbmmTilingParams(const QMMAQTilingData& data)
{
    return {data.batchA1,
            data.batchA2,
            data.batchA3,
            data.batchA4,
            data.batchB1,
            data.batchB2,
            data.batchB3,
            data.batchB4,
            data.batchC1,
            data.batchC2,
            data.batchC3,
            data.batchC4,
            static_cast<uint32_t>(data.biasThreeDim),
            static_cast<uint32_t>(data.baseM),
            static_cast<uint32_t>(data.baseN),
            static_cast<uint32_t>(data.baseK),
            static_cast<uint32_t>(data.isBias),
            static_cast<uint32_t>(data.dbL0C),
            static_cast<uint32_t>(data.weightMustHitL2)};
}

template <class BatchParams>
__aicore__ inline BatchParams MakeQbmmTilingParams(const QMMAQWithoutBatchTilingData& data)
{
    return {1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            static_cast<uint32_t>(data.baseM),
            static_cast<uint32_t>(data.baseN),
            static_cast<uint32_t>(data.baseK),
            static_cast<uint32_t>(data.isBias),
            static_cast<uint32_t>(data.dbL0C),
            static_cast<uint32_t>(data.weightMustHitL2)};
}

template <int EPILOGUE_TYPE, uint64_t FULL_LOAD_MODE, class AType, class BType, class OutType, class LayoutA,
          class LayoutB, class LayoutC, class TilingData>
__aicore__ inline void QuantMatmulActivationMxQuantKernel(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1Scale,
                                                          GM_ADDR x2Scale, GM_ADDR x3, GM_ADDR y, GM_ADDR yScale,
                                                          const TilingData& data)
{
    static_assert(AscendC::IsSameType<TilingData, QMMAQTilingData>::value ||
                      AscendC::IsSameType<TilingData, QMMAQWithoutBatchTilingData>::value,
                  "Unsupported QuantMatmulActivationQuant tiling data type.");

    using EpilogueTraits = MxQuantEpilogueTraits<EPILOGUE_TYPE, OutType>;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, FULL_LOAD_MODE, LayoutA,
                                                                                LayoutB, AType>;
    using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<
        FULL_LOAD_MODE, false, Blaze::Gemm::KernelMmadWithScaleMxActivationQuant,
        Blaze::Gemm::L0C2UB_MODE_DUAL_DST_SPLIT_M, 0, EpilogueTraits::CONCAT_N>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, float, LayoutC,
                                                    float, LayoutC>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad,
                                                            typename EpilogueTraits::BlockEpilogue, BlockScheduler>;

    const uint32_t blockN = static_cast<uint32_t>(data.baseN) / (EpilogueTraits::CONCAT_N ? 2U : 1U);
    MatmulKernel{}(
        typename MatmulKernel::Params{{data.m, data.n, data.k, GetMxQuantBatchCount(data)},
                                      {x1, x2, y, bias, x1Scale, x2Scale},
                                      EpilogueTraits::MakeParams(y, yScale, x3, data, blockN),
                                      {data.kL1, data.scaleKL1, static_cast<uint64_t>(data.nBufferNum)},
                                      {data.baseM, data.baseN, data.mTailTile, data.nTailTile, data.mBaseTailSplitCnt,
                                       data.nBaseTailSplitCnt, data.mTailMain, data.nTailMain},
                                      MakeQbmmTilingParams<typename MatmulKernel::QBMMTiling>(data)});
}

#endif

} // namespace QMMAQ
