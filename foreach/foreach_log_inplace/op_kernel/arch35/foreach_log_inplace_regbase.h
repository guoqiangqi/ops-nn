/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file foreach_log_inplace_regbase.h
 * \brief
 */
#ifndef FOREACH_LOG_INPLACE_REGBASE_H
#define FOREACH_LOG_INPLACE_REGBASE_H

#include "lib/math/kernel_operator_log_intf.h"
#include "../../foreach_utils/arch35/foreach_regbase_unary.h"

namespace ForeachLogInplace {
using namespace AscendC;
// In-place foreach log: x = log(x), valid input range (0, inf). half/float compute directly;
// bfloat16 computes in float (Acos supports only half/float).
template <typename T, typename Tiling>
class ForeachLogInplaceRegbase
    : public ForeachRegbaseUnary<T, Tiling, ForeachLogInplaceRegbase<T, Tiling>>
{
public:
    using Base = ForeachRegbaseUnary<T, Tiling, ForeachLogInplaceRegbase<T, Tiling>>;
    using Base::Process;
    __aicore__ inline ForeachLogInplaceRegbase() : Base(*this){};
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
            Log(castLocal_, castLocal_, static_cast<uint32_t>(dataCount));
            Cast(outLocal, castLocal_, RoundMode::CAST_RINT, dataCount);
        } else {
            Log(outLocal, inLocal, static_cast<uint32_t>(dataCount));
        }
    }

private:
    TBuf<TPosition::VECCALC> castBuf_;
    LocalTensor<float> castLocal_;
};
} // namespace ForeachLogInplace

#endif // FOREACH_LOG_INPLACE_REGBASE_H
