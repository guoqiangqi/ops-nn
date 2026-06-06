/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file foreach_a_cos_inplace_regbase.h
 * \brief
 */
#ifndef FOREACH_A_COS_INPLACE_REGBASE_H
#define FOREACH_A_COS_INPLACE_REGBASE_H

#include "lib/math/kernel_operator_acos_intf.h"
#include "../../foreach_utils/arch35/foreach_regbase_unary.h"

namespace ForeachACosInplace {
using namespace AscendC;
// In-place foreach acos: x = acos(x), valid input range [-1, 1]. half/float compute directly;
// bfloat16 computes in float (Acos supports only half/float).
template <typename T, typename Tiling>
class ForeachACosInplaceRegbase
    : public ForeachRegbaseUnary<T, Tiling, ForeachACosInplaceRegbase<T, Tiling>>
{
public:
    using Base = ForeachRegbaseUnary<T, Tiling, ForeachACosInplaceRegbase<T, Tiling>>;
    using Base::Process;
    __aicore__ inline ForeachACosInplaceRegbase() : Base(*this){};
    __aicore__ inline void Init(
        GM_ADDR inputs, GM_ADDR outputs, GM_ADDR workspace, const Tiling* tilingData, TPipe* tPipe)
    {
        Base::Init(inputs, outputs, workspace, tilingData, tPipe);
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            tPipe->InitBuffer(castBuf_, tilingData->inputsTensorUbSize * sizeof(float));
            castLocal_ = castBuf_.template Get<float>();
        }
    }

    __aicore__ inline void Compute(LocalTensor<T> inLocal, LocalTensor<T> outLocal, int64_t dataCount)
    {
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            Cast(castLocal_, inLocal, RoundMode::CAST_NONE, dataCount);
            Acos(castLocal_, castLocal_, static_cast<uint32_t>(dataCount));
            Cast(outLocal, castLocal_, RoundMode::CAST_RINT, dataCount);
        } else {
            Acos(outLocal, inLocal, static_cast<uint32_t>(dataCount));
        }
    }

private:
    TBuf<TPosition::VECCALC> castBuf_;
    LocalTensor<float> castLocal_;
};
} // namespace ForeachACosInplace

#endif // FOREACH_A_COS_INPLACE_REGBASE_H
