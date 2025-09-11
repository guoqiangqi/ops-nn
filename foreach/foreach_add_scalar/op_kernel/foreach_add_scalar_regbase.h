/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file foreach_add_scalar_regbase.h
 * \brief
 */
#ifndef FOREACH_ADD_SCALAR_REGBASE_H
#define FOREACH_ADD_SCALAR_REGBASE_H

#include "../foreach_utils/arch35/foreach_regbase_unary.h"

namespace ForeachAddScalar {
using namespace AscendC;
template <typename T, typename ScalarT, typename Tiling>
class ForeachAddScalarRegbase : public ForeachRegbaseUnary<T, Tiling, ForeachAddScalarRegbase<T, ScalarT, Tiling>> {
public:
    using Base = ForeachRegbaseUnary<T, Tiling, ForeachAddScalarRegbase<T, ScalarT, Tiling>>;
    using Base::Process;
    __aicore__ inline ForeachAddScalarRegbase() : Base(*this){};
    __aicore__ inline void Init(
        GM_ADDR inputs, GM_ADDR scalar, GM_ADDR outputs, GM_ADDR workspace, const Tiling* tilingData, TPipe* tPipe)
    {
        Base::Init(inputs, outputs, workspace, tilingData, tPipe);
        inScalarGM.SetGlobalBuffer((__gm__ ScalarT*)scalar, 1);
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            scalarVal = inScalarGM.GetValue(0);
            tPipe->InitBuffer(castBuf, tilingData->inputsTensorUbSize * sizeof(float));
            castLocal = castBuf.Get<float>();
        } else {
            scalarVal = T(inScalarGM.GetValue(0));
        }
    }

    __aicore__ inline void Compute(LocalTensor<T> inLocal, LocalTensor<T> outLocal, int64_t dataCount)
    {
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            Cast(this->castLocal, inLocal, RoundMode::CAST_NONE, dataCount);
            Adds(this->castLocal, this->castLocal, float(this->scalarVal), dataCount);
            Cast(outLocal, this->castLocal, RoundMode::CAST_RINT, dataCount);
        } else {
            Adds(outLocal, inLocal, this->scalarVal, dataCount);
        }
    }

private:
    GlobalTensor<ScalarT> inScalarGM;
    TBuf<TPosition::VECCALC> castBuf;
    LocalTensor<float> castLocal;
    ScalarT scalarVal = 0;
};
} // namespace ForeachAddScalar

#endif // FOREACH_ADD_SCALAR_REGBASE_H