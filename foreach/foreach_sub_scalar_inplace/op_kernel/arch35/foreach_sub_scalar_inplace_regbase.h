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
 * \file foreach_sub_scalar_inplace_regbase.h
 * \brief
 */
#ifndef FOREACH_SUB_SCALAR_INPLACE_REGBASE_H
#define FOREACH_SUB_SCALAR_INPLACE_REGBASE_H

#include "../../foreach_utils/arch35/foreach_regbase_unary.h"

namespace ForeachSubScalarInplace {
using namespace AscendC;
// In-place foreach mul-scalar: reuses the shared ForeachRegbaseUnary base; the apt entry feeds x
// as both inputs and outputs. Compute mirrors the shipped foreach_sub_scalar regbase (standard
// vector API): half/bfloat16 compute in float via Cast, float/int32 multiply directly.
template <typename T, typename ScalarT, typename Tiling>
class ForeachSubScalarInplaceRegbase
    : public ForeachRegbaseUnary<T, Tiling, ForeachSubScalarInplaceRegbase<T, ScalarT, Tiling>>
{
public:
    using Base = ForeachRegbaseUnary<T, Tiling, ForeachSubScalarInplaceRegbase<T, ScalarT, Tiling>>;
    using Base::Process;
    __aicore__ inline ForeachSubScalarInplaceRegbase() : Base(*this){};
    __aicore__ inline void Init(
        GM_ADDR inputs, GM_ADDR scalar, GM_ADDR outputs, GM_ADDR workspace, const Tiling* tilingData, TPipe* tPipe)
    {
        Base::Init(inputs, outputs, workspace, tilingData, tPipe);
        inScalarGM_.SetGlobalBuffer((__gm__ ScalarT*)scalar, 1);
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            scalarVal_ = inScalarGM_.GetValue(0);
            tPipe->InitBuffer(castBuf_, tilingData->inputsTensorUbSize * sizeof(float));
            castLocal_ = castBuf_.Get<float>();
        } else {
            scalarVal_ = T(inScalarGM_.GetValue(0));
        }
    }

    __aicore__ inline void Compute(LocalTensor<T> inLocal, LocalTensor<T> outLocal, int64_t dataCount)
    {
        // y = x - scalar, implemented as Adds(x, -scalar)
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            Cast(this->castLocal_, inLocal, RoundMode::CAST_NONE, dataCount);
            Adds(this->castLocal_, this->castLocal_, -float(this->scalarVal_), dataCount);
            Cast(outLocal, this->castLocal_, RoundMode::CAST_RINT, dataCount);
        } else {
            Adds(outLocal, inLocal, (T)(-this->scalarVal_), dataCount);
        }
    }

private:
    GlobalTensor<ScalarT> inScalarGM_;
    TBuf<TPosition::VECCALC> castBuf_;
    LocalTensor<float> castLocal_;
    ScalarT scalarVal_ = 0;
};
} // namespace ForeachSubScalarInplace

#endif // FOREACH_SUB_SCALAR_INPLACE_REGBASE_H
