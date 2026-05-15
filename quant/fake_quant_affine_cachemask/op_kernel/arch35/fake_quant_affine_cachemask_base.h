/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file fake_quant_affine_cachemask_base.h
 * \brief Common CastTrait constants for FakeQuantAffineCachemask MicroAPI VF kernels.
 *
 * 集中放置所有 per_tensor / per_channel kernel 在 __VEC_SCOPE__ 内调用
 * AscendC::MicroAPI::Cast 时需要的 CastTrait，仿 quantize.h 风格。
 *
 * 命名约定：CAST_TRAIT_<SRC>_TO_<DST>[_RINT]
 *   带 _RINT  : 浮点 → 整数 / 浮点窄化时显式 round-half-to-even (CAST_RINT)
 *   不带 _RINT: 类型变换无 round 语义（如 int → fp，或 fp32→half 我们仍用 CAST_RINT
 *               与旧版语义对齐：fake-quant mask Cast 链上必须 CAST_RINT，y 输出窄化也用 CAST_RINT）
 */

#ifndef FAKE_QUANT_AFFINE_CACHEMASK_BASE_H_
#define FAKE_QUANT_AFFINE_CACHEMASK_BASE_H_

#include "kernel_operator.h"

namespace NsFakeQuantAffineCachemask {

struct FakeQuantBase {
    // ---- 计算主路径：fp32 ↔ int32（round 部分） ----
    constexpr static AscendC::MicroAPI::CastTrait CAST_TRAIT_FP32_TO_INT32_RINT = {
        AscendC::MicroAPI::RegLayout::UNKNOWN,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};

    constexpr static AscendC::MicroAPI::CastTrait CAST_TRAIT_INT32_TO_FP32 = {
        AscendC::MicroAPI::RegLayout::UNKNOWN,
        AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};

    // ---- mask 输出三跳 cast：fp32 → int16 → half → uint8 ----
    constexpr static AscendC::MicroAPI::CastTrait CAST_TRAIT_FP32_TO_INT16 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};

    constexpr static AscendC::MicroAPI::CastTrait CAST_TRAIT_INT16_TO_HALF = {
        AscendC::MicroAPI::RegLayout::UNKNOWN,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};

    constexpr static AscendC::MicroAPI::CastTrait CAST_TRAIT_HALF_TO_UINT8 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};

    // ---- fp16 输入升精度 / 输出窄化（per-tensor + per-channel fp16 路径共用） ----
    //
    // f16↔fp32 的 vcvt 内建对 RegLayout 的取值有限制，必须落在 PART_EVEN / PART_ODD
    // (= RegLayout::ZERO / ONE) 上，否则 dav_3510 上 static_assert 报错
    // "current cast api RegLayout Mode is not supported on current device"。
    // RoundMode 在 widening cast 上无意义（half→fp32 是无损扩位），与 quantize.h 对齐保留 UNKNOWN。
    constexpr static AscendC::MicroAPI::CastTrait CAST_TRAIT_HALF_TO_FP32 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::UNKNOWN};

    // fp32 → half: round-half-to-even；fake-quant 的 y 输出仍是浮点，用 CAST_RINT
    constexpr static AscendC::MicroAPI::CastTrait CAST_TRAIT_FP32_TO_HALF = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};
};

}  // namespace NsFakeQuantAffineCachemask

#endif  // FAKE_QUANT_AFFINE_CACHEMASK_BASE_H_
