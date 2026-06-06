/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file foreach_sub_list_inplace_regbase.h
 * \brief
 */
#ifndef FOREACH_SUB_LIST_INPLACE_REGBASE_H
#define FOREACH_SUB_LIST_INPLACE_REGBASE_H

#include "../../foreach_utils/arch35/foreach_regbase_binary.h"

namespace ForeachSubListInplace {
using namespace AscendC;
// In-place foreach sub-list: y(=x1) = x1 - alpha * x2. half/bfloat16 compute in float
// (bf16 scalar cast is unsupported on dav-3510); float/int compute directly.
template <typename T, typename ScalarT, typename Tiling>
class ForeachSubListInplaceRegbase
    : public ForeachRegbaseBinary<T, Tiling, ForeachSubListInplaceRegbase<T, ScalarT, Tiling>>
{
public:
    using Base = ForeachRegbaseBinary<T, Tiling, ForeachSubListInplaceRegbase<T, ScalarT, Tiling>>;
    using Base::Process;
    __aicore__ inline ForeachSubListInplaceRegbase() : Base(*this){};
    __aicore__ inline void Init(
        GM_ADDR tensor1, GM_ADDR tensor2, GM_ADDR alpha, GM_ADDR outputs, GM_ADDR workspace,
        const Tiling* tilingData, TPipe* tPipe)
    {
        Base::Init(tensor1, tensor2, outputs, workspace, tilingData, tPipe);
        inScalarGM_.SetGlobalBuffer((__gm__ ScalarT*)alpha, 1);
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            alphaFloat_ = float(inScalarGM_.GetValue(0));
            tPipe->InitBuffer(castBuf1_, tilingData->inputsTensorUbSize * sizeof(float));
            tPipe->InitBuffer(castBuf2_, tilingData->inputsTensorUbSize * sizeof(float));
            cast1_ = castBuf1_.template Get<float>();
            cast2_ = castBuf2_.template Get<float>();
        } else {
            alphaVal_ = T(inScalarGM_.GetValue(0));
        }
    }

    __aicore__ inline void Compute(
        LocalTensor<T> in1Local, LocalTensor<T> in2Local, LocalTensor<T> outLocal, int64_t dataCount)
    {
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            Cast(cast1_, in1Local, RoundMode::CAST_NONE, dataCount);
            Cast(cast2_, in2Local, RoundMode::CAST_NONE, dataCount);
            Muls(cast2_, cast2_, alphaFloat_, dataCount);
            PipeBarrier<PIPE_V>();
            Sub(cast1_, cast1_, cast2_, dataCount);
            Cast(outLocal, cast1_, RoundMode::CAST_RINT, dataCount);
        } else {
            Muls(in2Local, in2Local, alphaVal_, dataCount);
            PipeBarrier<PIPE_V>();
            Sub(outLocal, in1Local, in2Local, dataCount);
        }
    }

private:
    GlobalTensor<ScalarT> inScalarGM_;
    TBuf<TPosition::VECCALC> castBuf1_;
    TBuf<TPosition::VECCALC> castBuf2_;
    LocalTensor<float> cast1_;
    LocalTensor<float> cast2_;
    float alphaFloat_ = 0;
    T alphaVal_ = 0;
};
} // namespace ForeachSubListInplace

#endif // FOREACH_SUB_LIST_INPLACE_REGBASE_H
