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
 * \file max_pool_with_argmax_data_move.h
 * \brief
 */

#ifndef MAX_POOL_WITH_ARGMAX_DATA_MOVE_H_
#define MAX_POOL_WITH_ARGMAX_DATA_MOVE_H_

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"

namespace PoolUtils {
namespace DataMove {

using namespace AscendC;

struct MaxPoolWithArgmaxCopyInParams {
    int64_t nOutputActual;
    int64_t hInputActual;
    int64_t wInputActual;
    int64_t cOutputActual;
    int64_t cOutputActualAlign;
    int64_t cInput;
    int64_t hInput;
    int64_t wInput;
    int64_t topOffset;
    int64_t downOffset;
    int64_t leftOffset;
    int64_t rightOffset;
    int64_t nInputAxisOffset;
    int64_t hInputAxisOffset;
    int64_t wInputAxisOffset;
    int64_t cInputAxisOffset;
    int64_t xLocalUbOffset;
};

struct MaxPoolWithArgmaxCopyOutParams {
    int64_t nOutputActual;
    int64_t hOutputActual;
    int64_t wOutputActual;
    int64_t cOutputActual;
    int64_t cOutputActualAlign;
    int64_t nOutputAxisOffset;
    int64_t hOutputAxisOffset;
    int64_t wOutputAxisOffset;
    int64_t cOutputAxisOffset;
};

template <typename T1>
__aicore__ inline void CopyIn(TQue<QuePosition::VECIN, 2>& inputQue, const GlobalTensor<T1>& xGm,
                              const MaxPoolWithArgmaxCopyInParams& params)
{
    LocalTensor<T1> xLocal = inputQue.AllocTensor<T1>();

    int64_t nOutputActual = params.nOutputActual;
    int64_t hInputWithPad = (params.hInputActual + params.topOffset + params.downOffset);
    int64_t wInputWithPad = (params.wInputActual + params.leftOffset + params.rightOffset);
    int64_t cOutputActualAlign = params.cOutputActualAlign;
    int64_t xGmOffset = params.nInputAxisOffset + params.hInputAxisOffset + params.wInputAxisOffset +
                        params.cInputAxisOffset;

    LoopModeParams loopParams;
    loopParams.loop2Size = params.nOutputActual;
    loopParams.loop2SrcStride = params.hInput * params.wInput * params.cInput * sizeof(T1);
    loopParams.loop2DstStride = hInputWithPad * wInputWithPad * params.cOutputActualAlign * sizeof(T1);

    loopParams.loop1Size = params.hInputActual;
    loopParams.loop1SrcStride = params.wInput * params.cInput * sizeof(T1);
    loopParams.loop1DstStride = wInputWithPad * params.cOutputActualAlign * sizeof(T1);

    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = params.wInputActual;
    copyExtParams.blockLen = params.cOutputActual * sizeof(T1);
    copyExtParams.srcStride = (params.cInput - params.cOutputActual) * sizeof(T1);
    copyExtParams.dstStride = 0;
    DataCopyPadExtParams<T1> copyPadExtparams;
    copyPadExtparams.isPad = false;
    DataCopyPad(xLocal[params.xLocalUbOffset], xGm[xGmOffset], copyExtParams, copyPadExtparams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    inputQue.EnQue(xLocal);
}

template <typename T1, typename T2>
__aicore__ inline void CopyOut(TQue<QuePosition::VECOUT, 2>& maxValueQue, TQue<QuePosition::VECOUT, 2>& argmaxQue,
                               const GlobalTensor<T1>& yGm, const GlobalTensor<T2>& argmaxGm,
                               const MaxPoolWithArgmaxCopyOutParams& params)
{
    LocalTensor<T1> maxValueLocal = maxValueQue.DeQue<T1>();
    LocalTensor<T2> argmaxLocal = argmaxQue.DeQue<T2>();

    {
        DataCopyExtParams copyOutParamT;
        copyOutParamT.blockCount = params.nOutputActual * params.hOutputActual * params.wOutputActual;
        copyOutParamT.blockLen = params.cOutputActual * sizeof(T1);
        copyOutParamT.srcStride =
            (params.cOutputActualAlign - params.cOutputActual) * sizeof(T1) / Ops::Base::GetUbBlockSize();
        copyOutParamT.dstStride = 0;

        DataCopyPad(yGm[params.nOutputAxisOffset + params.hOutputAxisOffset + params.wOutputAxisOffset +
                        params.cOutputAxisOffset],
                    maxValueLocal, copyOutParamT);
    }

    {
        DataCopyExtParams copyOutParamT;
        copyOutParamT.blockCount = params.nOutputActual * params.hOutputActual * params.wOutputActual;
        copyOutParamT.blockLen = params.cOutputActual * sizeof(T2);
        copyOutParamT.srcStride =
            (params.cOutputActualAlign - params.cOutputActual) * sizeof(T2) / Ops::Base::GetUbBlockSize();
        copyOutParamT.dstStride = 0;
        DataCopyPad(argmaxGm[params.nOutputAxisOffset + params.hOutputAxisOffset + params.wOutputAxisOffset +
                             params.cOutputAxisOffset],
                    argmaxLocal, copyOutParamT);
    }
    maxValueQue.FreeTensor(maxValueLocal);
    argmaxQue.FreeTensor(argmaxLocal);
}

template <typename T1, typename T2>
__aicore__ inline void CopyResultToUb(__ubuf__ T1* maxValueLocal, __ubuf__ T2* argmaxLocal, __ubuf__ T1* maxValueHelp,
                                      __ubuf__ T2* argmaxHelp)
{
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T1> vreg0;
        AscendC::Reg::RegTensor<T2> argmaxUpdateVreg;
        AscendC::Reg::MaskReg pregAllT1 = AscendC::Reg::CreateMask<T1, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg pregAllT2 = AscendC::Reg::CreateMask<T2, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::LoadAlign(vreg0, maxValueHelp);
        AscendC::Reg::LoadAlign(argmaxUpdateVreg, argmaxHelp);
        AscendC::Reg::StoreAlign(maxValueLocal, vreg0, pregAllT1);
        AscendC::Reg::StoreAlign(argmaxLocal, argmaxUpdateVreg, pregAllT2);
    }
}

} // namespace DataMove
} // namespace PoolUtils

#endif // MAX_POOL_WITH_ARGMAX_DATA_MOVE_H_
