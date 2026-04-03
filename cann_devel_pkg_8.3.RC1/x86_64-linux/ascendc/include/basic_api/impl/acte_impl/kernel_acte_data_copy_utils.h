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
 * \file kernel_acte_data_copy_utils.h
 * \brief
 */
#ifndef IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_UTILS_H
#define IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_UTILS_H

#include "kernel_operator_tensor_trait.h"
#include "kernel_struct_data_copy.h"

namespace AscendC {
namespace ACTE {

constexpr size_t TWO_DIM_DATA = 2;

struct ArchVersion {
    static constexpr uint32_t V3101 = 3101;
};

// GetSizeOfBits
template <typename T>
constexpr auto GetSizeOfBits = Std::Int<SizeOfBits<typename T::LiteType>::value>{};

// GetLayoutRank
template <typename IntTuple>
__aicore__ inline constexpr auto GetShapeRank() {
    if constexpr (Std::is_tuple<IntTuple>::value) {
        return Std::Int<Std::tuple_size<IntTuple>::value>{};
    } else {
        return Std::Int<1>{};
    }
}

template <typename T>
constexpr auto GetLayoutRank = decltype(GetShapeRank<GetShapeType<T>>())::value;

// is_localTensorTrait is_globalTensorTrait
template <typename T>
struct IsGlobalTensorTrait : Std::false_type {};

template <typename T, TPosition pos, typename ShapeType, typename StrideType>
struct IsGlobalTensorTrait<GlobalTensor<TensorTrait<T, pos, Layout<ShapeType, StrideType>>>> : Std::true_type {};

template <typename T>
constexpr bool IsGlobalTensorTraitV = IsGlobalTensorTrait<T>::value;

template <typename T>
struct IsLocalTensorTrait : Std::false_type {};

template <typename T, TPosition pos, typename ShapeType, typename StrideType>
struct IsLocalTensorTrait<LocalTensor<TensorTrait<T, pos, Layout<ShapeType, StrideType>>>> : Std::true_type {};

template <typename T>
constexpr bool IsLocalTensorTraitV = IsLocalTensorTrait<T>::value;

// GetTypeFromTensor
template <typename T>
struct GetTypeFromTensor;

template <typename T, TPosition pos, typename Shape, typename Stride>
struct GetTypeFromTensor<LocalTensor<TensorTrait<T, pos, Layout<Shape, Stride>>>> {
     using TraitType = TensorTrait<T, pos, Layout<Shape, Stride>>;
};

template <typename T, TPosition pos, typename Shape, typename Stride>
struct GetTypeFromTensor<GlobalTensor<TensorTrait<T, pos, Layout<Shape, Stride>>>> {
     using TraitType = TensorTrait<T, pos, Layout<Shape, Stride>>;
};

template <typename T>
using GetTensorTraitType = Std::remove_cvref_t<typename GetTypeFromTensor<T>::TraitType>;

// is_integral_constant
template <typename T>
struct IsIntegralConstant : Std::false_type {};

template <size_t Value>
struct IsIntegralConstant<Std::Int<Value>> : Std::true_type {};

template <typename T>
constexpr bool IsIntegralConstantV = IsIntegralConstant<T>::value;

} // namespace ACTE
} // namespace AscendC

#endif // IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_UTILS_H