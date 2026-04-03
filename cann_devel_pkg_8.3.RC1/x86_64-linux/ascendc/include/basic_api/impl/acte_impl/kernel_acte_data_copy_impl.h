/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_acte_data_copy_impl.h
 * \brief
 */
#ifndef IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_IMPL_H
#define IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_IMPL_H

#include "kernel_acte_data_copy_routing.h"

namespace AscendC {

template <typename T, typename U, typename Coord = Std::tuple<>>
static constexpr bool VerifyingDatacopyTemplate = Std::is_tuple_v<Coord> &&
    ((ACTE::IsGlobalTensorTraitV<U> && ACTE::IsLocalTensorTraitV<T>) ||
    (ACTE::IsLocalTensorTraitV<U> && ACTE::IsLocalTensorTraitV<T>));

template <typename T, typename U, const DataCopyConfig& config>
__aicore__ inline typename Std::enable_if<VerifyingDatacopyTemplate<T, U>, void>::type
DataCopy(const T& dst, const U& src)
{
    constexpr TPosition dstTPos = ACTE::GetTensorTraitType<T>::tPos;
    constexpr TPosition srcTPos = ACTE::GetTensorTraitType<U>::tPos;
    using Tensor2Tensor =
        typename ACTE::DataCopyTensor2Tensor<dstTPos, srcTPos, __NPU_ARCH__, ACTE::TWO_DIM_DATA>::type;
    Tensor2Tensor{}.template Run<T, U, config>(dst, src);
}

template <typename T, typename U, typename Coord, const DataCopyConfig& config>
__aicore__ inline typename Std::enable_if<VerifyingDatacopyTemplate<T, U, Coord>, void>::type
DataCopy(const T& dst, const U& src, const Coord& coord)
{
    auto index = Crd2Idx(coord, src.GetTensorTrait().GetLayout());
    if constexpr (ACTE::IsIntegralConstantV<decltype(index)>) {
        DataCopy<T, U, config>(dst, src[decltype(index)()]);
    } else {
        DataCopy<T, U, config>(dst, src[index]);
    }
}

} // namespace AscendC

#endif // IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_IMPL_H