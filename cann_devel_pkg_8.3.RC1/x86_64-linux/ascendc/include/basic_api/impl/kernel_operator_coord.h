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
 * \file kernel_operator_coord.h
 * \brief
 */
#ifndef TIKCFW_IMPL_KERNEL_OPERATOR_COORD_H
#define TIKCFW_IMPL_KERNEL_OPERATOR_COORD_H

#include "kernel_operator_layout.h"

namespace AscendC {

namespace CoordImpl {
template <size_t v>
using Int = Std::integral_constant<size_t, v>;
using IntZero = Int<0>;
}

#define COORD_BINARY_OP(OP) \
template <auto t, auto u> \
__aicore__ inline constexpr CoordImpl::Int<(t OP u)> operator OP (CoordImpl::Int<t>, CoordImpl::Int<u>) { \
    return {}; \
}

COORD_BINARY_OP(+);
COORD_BINARY_OP(-);
COORD_BINARY_OP(*);
COORD_BINARY_OP(/);
COORD_BINARY_OP(%);

#undef COORD_BINARY_OP

template <typename... Coords>
using Coord = Std::tuple<Coords...>;

template <typename... Ts>
__aicore__ inline constexpr Coord<Ts...> MakeCoord(Ts const&... t) {
    return {t...};
}

template <typename TupleType>
using tuple_sequence = Std::make_index_sequence<Std::tuple_size_v<Std::remove_cvref_t<TupleType>>>;

template <typename T, typename F, typename G, size_t... I>
__aicore__ inline constexpr auto TupleApply(T&& t, F&& f, G&& g, Std::index_sequence<I...>)
{
    return g(f(Std::get<I>(static_cast<T&&>(t)))...);
}

template <typename T, typename F, typename G>
__aicore__ inline constexpr auto TransformApply(T&& t, F&& f, G&& g)
{
    if constexpr (Std::is_tuple_v<Std::remove_cvref_t<T>>) {
        return TupleApply(static_cast<T&&>(t), f, g, tuple_sequence<T>{});
    } else {
        return g(f(static_cast<T&&>(t)));
    }
}

struct MultipliesUnaryLeftFold {
    template <typename... T>
    __aicore__ inline constexpr auto operator()(T&&... t) const {
        return (... * t);
    }
};

struct Product {
    template <typename IntTuple>
    __aicore__ inline constexpr auto operator()(const IntTuple& intT) const
    {
        if constexpr (Std::is_tuple_v<IntTuple>) {
            if constexpr (Std::tuple_size_v<IntTuple> == 0) {
                return CoordImpl::Int<1>{};
            } else {
                return TransformApply(intT, Product{}, MultipliesUnaryLeftFold{});
            }
        } else if constexpr (Std::is_integral<IntTuple>::value) {
            return intT;
        } else {
            static_assert(sizeof(IntTuple) == 0, "Invalid Product parameters");
        }
    }
};

template <typename CoordType, typename ShapeType, typename StrideType>
__aicore__ inline constexpr auto Crd2Idx(const CoordType& coord, const ShapeType& shape, const StrideType& stride);

template <typename CoordType, typename ShapeType, typename StrideType, size_t... Is>
__aicore__ inline constexpr auto Crd2IdxTTT(const CoordType& coord, const ShapeType& shape, const StrideType& stride,
    Std::index_sequence<Is...>)
{
    return (... + Crd2Idx(Std::get<Is>(coord), Std::get<Is>(shape), Std::get<Is>(stride)));
}

template <typename CInt, typename STuple, typename DTuple, size_t I0, size_t... Is>
__aicore__ inline constexpr auto Crd2IdxITT(const CInt& coord, const STuple& shape, const DTuple& stride,
    Std::index_sequence<I0,Is...>)
{
    if constexpr (sizeof...(Is) == 0) {  // Avoid recursion and mod on single/last iter
        return Crd2Idx(coord, Std::get<I0>(shape), Std::get<I0>(stride));
    } else if constexpr (Std::is_constant<0, CInt>::value) {
        return Crd2Idx(CoordImpl::IntZero{}, Std::get<I0>(shape), Std::get<I0>(stride)) +
            (CoordImpl::IntZero{} + ... + Crd2Idx(CoordImpl::IntZero{}, Std::get<Is>(shape), Std::get<Is>(stride)));
    } else { // General case
        auto prod = Product{}(Std::get<I0>(shape));
        auto div = coord / prod;
        auto mod = coord % prod;
        return Crd2Idx(mod, Std::get<I0>(shape), Std::get<I0>(stride)) +
            Crd2IdxITT(div, shape, stride, Std::index_sequence<Is...>{});
    }
}

template <typename CoordType, typename ShapeType, typename StrideType>
__aicore__ inline constexpr auto Crd2Idx(const CoordType& coord, const ShapeType& shape, const StrideType& stride)
{
    if constexpr (Std::is_tuple_v<CoordType>) {
        if constexpr (Std::is_tuple_v<ShapeType>) { // tuple tuple tuple
            static_assert(Std::tuple_size_v<CoordType> == Std::tuple_size_v<ShapeType>, "Shape and Coord Mismatched Ranks");
            static_assert(Std::tuple_size_v<CoordType> == Std::tuple_size_v<StrideType>, "Stride and Coord Mismatched Ranks");
            return Crd2IdxTTT(coord, shape, stride, tuple_sequence<CoordType>{});
        } else { // tuple "int" "int"
            static_assert(sizeof(CoordType) == 0, "Invalid parameters, ShapeType is not tuple!");
        }
    } else {
        if constexpr (Std::is_tuple_v<ShapeType>) { // "int" tuple tuple
            static_assert(Std::tuple_size_v<ShapeType> == Std::tuple_size_v<StrideType>, "Shape and Stride Mismatched Ranks");
            return Crd2IdxITT(coord, shape, stride, tuple_sequence<ShapeType>{});
        } else { // "int" "int" "int"
            return coord * stride;
        }
    }
}

template <typename CoordType, typename ShapeType, typename StrideType>
__aicore__ inline constexpr auto Crd2Idx(const CoordType& coord, const Layout<ShapeType, StrideType>& layout)
{
    return Crd2Idx(coord, layout.GetShape(), layout.GetStride());
}

} // namespace AscendC
#endif
