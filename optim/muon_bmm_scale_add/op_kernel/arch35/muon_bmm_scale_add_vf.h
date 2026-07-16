/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef MUON_BMM_SCALE_ADD_VF_H_
#define MUON_BMM_SCALE_ADD_VF_H_

#include "kernel_operator.h"

namespace MuonBmmScaleAdd::Arch35 {

namespace MicroAPI = AscendC::MicroAPI;

static constexpr MicroAPI::CastTrait BF16_TO_FP32 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
static constexpr MicroAPI::CastTrait FP32_TO_BF16 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                                     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template <bool HAS_BETA>
__simd_vf__ inline void MuonBmmScaleAddEpilogue(__ubuf__ float* acc, __ubuf__ bfloat16_t* bias,
                                                __ubuf__ bfloat16_t* out, uint32_t elementCount, float alpha,
                                                float beta)
{
    constexpr uint32_t VEC_ELEM = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    uint32_t maskCount = VEC_ELEM;
    auto mask = MicroAPI::UpdateMask<float>(maskCount);
    for (uint32_t offset = 0; offset < elementCount; offset += VEC_ELEM) {
        maskCount = elementCount - offset < VEC_ELEM ? elementCount - offset : VEC_ELEM;
        mask = MicroAPI::UpdateMask<float>(maskCount);
        MicroAPI::RegTensor<float> accReg;
        MicroAPI::RegTensor<bfloat16_t> biasReg;
        MicroAPI::RegTensor<float> biasF32;
        MicroAPI::RegTensor<float> result;
        MicroAPI::RegTensor<bfloat16_t> outReg;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(accReg, acc + offset);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(biasReg, bias + offset);
        MicroAPI::Cast<float, bfloat16_t, BF16_TO_FP32>(biasF32, biasReg, mask);
        MicroAPI::Muls<float, float, MicroAPI::MaskMergeMode::ZEROING>(result, biasF32, alpha, mask);
        if constexpr (HAS_BETA) {
            MicroAPI::Muls<float, float, MicroAPI::MaskMergeMode::ZEROING>(accReg, accReg, beta, mask);
        }
        MicroAPI::Add<float, MicroAPI::MaskMergeMode::ZEROING>(result, result, accReg, mask);
        MicroAPI::Cast<bfloat16_t, float, FP32_TO_BF16>(outReg, result, mask);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(out + offset, outReg, mask);
    }
}

} // namespace MuonBmmScaleAdd::Arch35

#endif // MUON_BMM_SCALE_ADD_VF_H_
