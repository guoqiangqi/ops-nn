/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file smooth_l1_loss_grad_v2_dag.h
 * \brief RegBase custom VF node for smooth_l1_loss_grad_v2.
 *        Fuses Sub, Muls(invertSigma), Clamp, Mul(dout), Muls(norm) into a single VF_CALL node.
 *        Formula: gradient = norm * dout * clamp((predict - label) * invertSigma, -1.0, 1.0)
 */

#ifndef CANN_CUSTOM_OPS_SMOOTH_L1_LOSS_GRAD_V2_DAG_H
#define CANN_CUSTOM_OPS_SMOOTH_L1_LOSS_GRAD_V2_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#endif

// ── Scalar indices (must match tiling SetScalar order) ──
constexpr int SCALAR_SIGMA_IDX = 0;
constexpr int SCALAR_NEG_SIGMA_IDX = 1;
constexpr int SCALAR_INVERT_SIGMA_IDX = 2;
constexpr int SCALAR_NORM_IDX = 3;

namespace SmoothL1LossGradV2Op {
using namespace Ops::Base;

#ifdef __CCE_AICORE__
using namespace AscendC;
constexpr static uint32_t SL1_VEC_LEN = AscendC::GetVecLen();

constexpr static MicroAPI::CastTrait SL1_CAST_B16_TO_B32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <typename T, typename PromteT>
__aicore__ inline void CalcSmoothL1LossGradV2VF(
    __ubuf__ T *predictAddr,
    __ubuf__ T *labelAddr,
    __ubuf__ T *doutAddr,
    __ubuf__ PromteT *outAddr,
    PromteT invertSigma,
    PromteT norm,
    uint16_t repeatTimes,
    uint32_t oneRepeat,
    uint32_t totalLen)
{
    constexpr PromteT oneFloat = static_cast<PromteT>(1.0f);
    constexpr PromteT negOneFloat = static_cast<PromteT>(-1.0f);

    MicroAPI::MaskReg pregUp;
    MicroAPI::RegTensor<PromteT> regPredict;
    MicroAPI::RegTensor<PromteT> regLabel;
    MicroAPI::RegTensor<PromteT> regDout;
    MicroAPI::RegTensor<PromteT> regOne;
    MicroAPI::RegTensor<PromteT> regNegOne;

    for (uint16_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
        pregUp = MicroAPI::UpdateMask<PromteT>(totalLen);

        // Load predict and label (raw type T, cast to PromteT if needed)
        if constexpr (IsSameType<PromteT, float>::value && !IsSameType<T, PromteT>::value) {
            MicroAPI::RegTensor<T> regTmp;
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regTmp, predictAddr, (int32_t)oneRepeat);
            MicroAPI::Cast<PromteT, T, SL1_CAST_B16_TO_B32>(regPredict, regTmp, pregUp);
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regTmp, labelAddr, (int32_t)oneRepeat);
            MicroAPI::Cast<PromteT, T, SL1_CAST_B16_TO_B32>(regLabel, regTmp, pregUp);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regPredict, predictAddr, (int32_t)oneRepeat);
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regLabel, labelAddr, (int32_t)oneRepeat);
        }

        // x = predict - label
        MicroAPI::Sub(regPredict, regPredict, regLabel, pregUp);

        // x = x * invertSigma
        MicroAPI::Muls(regPredict, regPredict, invertSigma, pregUp);

        // clamp(x, -1.0, 1.0) = max(-1.0, min(1.0, x))
        MicroAPI::Duplicate(regOne, oneFloat, pregUp);
        MicroAPI::Min(regPredict, regPredict, regOne, pregUp);
        MicroAPI::Duplicate(regNegOne, negOneFloat, pregUp);
        MicroAPI::Max(regPredict, regPredict, regNegOne, pregUp);

        // Load dout (raw type T, cast to PromteT if needed)
        if constexpr (IsSameType<PromteT, float>::value && !IsSameType<T, PromteT>::value) {
            MicroAPI::RegTensor<T> regTmp;
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regTmp, doutAddr, (int32_t)oneRepeat);
            MicroAPI::Cast<PromteT, T, SL1_CAST_B16_TO_B32>(regDout, regTmp, pregUp);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regDout, doutAddr, (int32_t)oneRepeat);
        }

        // result = clamped * dout
        MicroAPI::Mul(regPredict, regPredict, regDout, pregUp);

        // result = result * norm
        MicroAPI::Muls(regPredict, regPredict, norm, pregUp);

        // Store in compute type PromteT
        MicroAPI::DataCopy<PromteT, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            outAddr, regPredict, (int32_t)oneRepeat, pregUp);
    }
}
#endif

// Custom op: VF_CALL 调起融合 VF
// 5 nodes total: 3 CopyInBrc + CalcSmoothL1LossGradV2Op + Cast + CopyOut
template <typename T, typename PromteT = float>
struct CalcSmoothL1LossGradV2Op : public Vec::ElemwiseQuinaryOP<PromteT, T, T, T, PromteT, PromteT> {
    __aicore__ inline CalcSmoothL1LossGradV2Op(LocalTensor<PromteT> &result,
                                                LocalTensor<T> &predict,
                                                LocalTensor<T> &label,
                                                LocalTensor<T> &dout,
                                                PromteT &invertSigma,
                                                PromteT &norm,
                                                int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = SL1_VEC_LEN / sizeof(PromteT);
        uint32_t totalLen = count;
        uint16_t repeatTimes = (uint16_t)CeilDiv<uint32_t>(totalLen, oneRepeat);

        VF_CALL<CalcSmoothL1LossGradV2VF<T, PromteT>>(
            (__ubuf__ T *)predict.GetPhyAddr(),
            (__ubuf__ T *)label.GetPhyAddr(),
            (__ubuf__ T *)dout.GetPhyAddr(),
            (__ubuf__ PromteT *)result.GetPhyAddr(),
            invertSigma, norm, repeatTimes, oneRepeat, totalLen);
#endif
    }
};

// ── Tensor dout DAG ──
// 5 nodes: 3 CopyInBrc + CalcSmoothL1LossGradV2Op + Cast + CopyOut
template <typename T, typename PromteT = float>
struct SmoothL1LossGradV2OpDag {
    using OpPredict = Bind<Vec::CopyInBrc<T>, Placeholder::In0<T>>;
    using OpLabel = Bind<Vec::CopyInBrc<T>, Placeholder::In1<T>>;
    using OpDout = Bind<Vec::CopyInBrc<T>, Placeholder::In2<T>>;

    using OpCalc = Bind<CalcSmoothL1LossGradV2Op<T, PromteT>, OpPredict, OpLabel, OpDout,
                        Placeholder::Var<PromteT, SCALAR_INVERT_SIGMA_IDX>,
                        Placeholder::Var<PromteT, SCALAR_NORM_IDX>>;
    using OpResultCast = Bind<Vec::Cast<T, PromteT, 1>, OpCalc>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResultCast>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// ── Scalar dout DAG ──
// 5 nodes: 2 CopyInBrc + Duplicate + CalcSmoothL1LossGradV2Op + Cast + CopyOut
template <typename T, typename PromteT = float>
struct SmoothL1LossGradV2OpScalarDag {
    using OpPredict = Bind<Vec::CopyInBrc<T>, Placeholder::In0<T>>;
    using OpLabel = Bind<Vec::CopyInBrc<T>, Placeholder::In1<T>>;
    using OpDout = Bind<Vec::Duplicate<T>, Placeholder::In2<T, Placeholder::ScalarAttr<true>>>;

    using OpCalc = Bind<CalcSmoothL1LossGradV2Op<T, PromteT>, OpPredict, OpLabel, OpDout,
                        Placeholder::Var<PromteT, SCALAR_INVERT_SIGMA_IDX>,
                        Placeholder::Var<PromteT, SCALAR_NORM_IDX>>;
    using OpResultCast = Bind<Vec::Cast<T, PromteT, 1>, OpCalc>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResultCast>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace SmoothL1LossGradV2Op

#endif // CANN_CUSTOM_OPS_SMOOTH_L1_LOSS_GRAD_V2_DAG_H
