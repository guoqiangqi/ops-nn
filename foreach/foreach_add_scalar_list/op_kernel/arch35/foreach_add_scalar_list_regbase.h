/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file foreach_add_scalar_list_regbase.h
 * \brief
 */
#ifndef FOREACH_ADD_SCALAR_LIST_REGBASE_H
#define FOREACH_ADD_SCALAR_LIST_REGBASE_H

#include "../../foreach_utils/arch35/foreach_regbase_unary_scalar_list.h"
#include "../../inc/platform.h"
#include "kernel_operator.h"

namespace ForeachAddScalarList {
using namespace AscendC;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::UpdateMask;
constexpr int32_t VL_SIZE = platform::GetVRegSize();
template <typename T, typename ScalarT, typename Tiling>
class ForeachAddScalarListRegbase
    : public ForeachRegbaseUnaryScalarList<T, Tiling, ForeachAddScalarListRegbase<T, ScalarT, Tiling>> {
public:
    using Base = ForeachRegbaseUnaryScalarList<T, Tiling, ForeachAddScalarListRegbase<T, ScalarT, Tiling>>;
    using Base::Process;
    __aicore__ inline ForeachAddScalarListRegbase() : Base(*this){};
    __aicore__ inline void Init(
        GM_ADDR tensor1, GM_ADDR scalars, GM_ADDR outputs, GM_ADDR workspace, const Tiling* tilingData, TPipe* tPipe)
    {
        Base::Init(tensor1, outputs, workspace, tilingData, tPipe);
        inScalarGM_.SetGlobalBuffer((__gm__ ScalarT*)scalars);
        tPipe->InitBuffer(castBuf, inputsTensorUbSize_ * sizeof(float));
        inputsTensorUbSize_ = tilingData->inputsTensorUbSize;
    }

    __aicore__ inline void Compute(
        LocalTensor<T> inLocal, LocalTensor<T> outLocal, int64_t tensorIndex, int64_t dataCount)
    {
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            scalarVal = inScalarGM_.GetValue(tensorIndex);
            castLocal = castBuf.Get<float>();
            Cast(this->castLocal, inLocal, RoundMode::CAST_NONE, dataCount);
            Adds(this->castLocal, this->castLocal, float(this->scalarVal), dataCount);
            Cast(outLocal, this->castLocal, RoundMode::CAST_RINT, dataCount);
        } else {
            scalarVal = T(inScalarGM_.GetValue(tensorIndex));
            Adds(outLocal, inLocal, this->scalarVal, dataCount);
        }
    }

private:
    GlobalTensor<ScalarT> inScalarGM_;
    TBuf<TPosition::VECCALC> castBuf;
    LocalTensor<float> castLocal;
    ScalarT scalarVal = 0;
    uint64_t inputsTensorUbSize_;
};
} // namespace ForeachAddScalarList

#endif // FOREACH_ADD_SCALAR_LIST_REGBASE_H