/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MATMUL_EMU_TLA_LAYOUT_HPP
#define MATMUL_EMU_TLA_LAYOUT_HPP

#include <tuple>

#include "../catlass/matmul_emu_catlass.hpp"
#include "../catlass/arch/matmul_emu_arch.hpp"
#include "../catlass/layout/matmul_emu_layout.hpp"

#define TLA_REQUIRES(...) typename std::enable_if<(__VA_ARGS__)>::type* = nullptr

#define TLA_REQUIRES_T(...) typename std::enable_if<(__VA_ARGS__)>::type

namespace tla {

// using std::remove_cvref;
template <class T>
struct remove_cvref {
    using type = std::remove_cv_t<std::remove_reference_t<T>>;
};

// using std::remove_cvref_t;
template <class T>
using remove_cvref_t = typename remove_cvref<T>::type;

// tuple_size, tuple_element
template <class T, class = void>
struct tuple_size;

template <class T>
struct tuple_size<T, std::void_t<typename std::tuple_size<T>::type>>
    : std::integral_constant<size_t, std::tuple_size<T>::value> {};

template <class T>
constexpr size_t tuple_size_v = tuple_size<T>::value;

} // end namespace tla

namespace tla {
//
// Common Operations
//

template <class T, class U, TLA_REQUIRES(std::is_arithmetic<T>::value&& std::is_arithmetic<U>::value)>
CATLASS_HOST_DEVICE constexpr auto max(T const& t, U const& u)
{
    return t < u ? u : t;
}

template <class T, class U, TLA_REQUIRES(std::is_arithmetic<T>::value&& std::is_arithmetic<U>::value)>
CATLASS_HOST_DEVICE constexpr auto min(T const& t, U const& u)
{
    return t < u ? t : u;
}

template <class T, class U, TLA_REQUIRES(std::is_arithmetic<T>::value&& std::is_arithmetic<U>::value)>
CATLASS_HOST_DEVICE constexpr auto add(T const& t, U const& u)
{
    return t + u;
}

// A constant value: short name and type-deduction for fast compilation
template <auto v>
struct C {
    using type = C<v>;
    static constexpr auto value = v;
    using value_type = decltype(v);
    CATLASS_HOST_DEVICE constexpr operator value_type() const noexcept { return value; }
    CATLASS_HOST_DEVICE constexpr value_type operator()() const noexcept { return value; }
};

// Deprecate
template <class T, T v>
using constant = C<v>;

template <bool b>
using bool_constant = C<b>;

using true_type = bool_constant<true>;
using false_type = bool_constant<false>;

template <class T>
using is_std_integral = std::is_integral<T>;

// A more std:: conforming integral_constant that enforces type but interops with C<v>
template <class T, T v>
struct integral_constant : C<v> {
    using type = integral_constant<T, v>;
    static constexpr T value = v;
    using value_type = T;
    CATLASS_HOST_DEVICE constexpr value_type operator()() const noexcept { return value; }
};

// Use tla::is_std_integral<T> to match built-in integral types (int, int64_t, unsigned, etc)
// Use tla::is_integral<T> to match both built-in integral types AND static integral types.

template <class T>
struct is_integral : bool_constant<is_std_integral<T>::value> {};
template <auto v>
struct is_integral<C<v>> : true_type {};
template <class T, T v>
struct is_integral<integral_constant<T, v>> : true_type {};

// is_static detects if an (abstract) value is defined completely by its type (no members)
template <class T>
struct is_static : bool_constant<std::is_empty<remove_cvref_t<T>>::value> {};

// is_constant detects if a type is a static integral type and if v is equal to a value

template <auto n, class T>
struct is_constant : false_type {};
template <auto n, class T>
struct is_constant<n, T const> : is_constant<n, T> {};
template <auto n, class T>
struct is_constant<n, T const&> : is_constant<n, T> {};
template <auto n, class T>
struct is_constant<n, T&> : is_constant<n, T> {};
template <auto n, class T>
struct is_constant<n, T&&> : is_constant<n, T> {};
template <auto n, auto v>
struct is_constant<n, C<v>> : bool_constant<v == n> {};
template <auto n, class T, T v>
struct is_constant<n, integral_constant<T, v>> : bool_constant<v == n> {};

//
// Specializations
//

template <int v>
using Int = C<v>;
using _0 = Int<0>;
using _64 = Int<64>;
using _128 = Int<128>;
using _256 = Int<256>;
using _512 = Int<512>;

//
// Underscore placeholder (for slicing semantics)
//
// Usage:
// - `tla::_` is an empty tag value that can be used inside `tla::Coord` / tensor indexing
//   to indicate "take the whole dimension" (full slice).
struct Underscore {
    using type = Underscore;
};

constexpr Underscore _{};

template <class T>
struct is_underscore : false_type {};
template <>
struct is_underscore<Underscore> : true_type {};
template <class T>
struct is_underscore<T const> : is_underscore<T> {};
template <class T>
struct is_underscore<T const&> : is_underscore<T> {};
template <class T>
struct is_underscore<T&> : is_underscore<T> {};
template <class T>
struct is_underscore<T&&> : is_underscore<T> {};

/***************/
/** Operators **/
/***************/

#define TLA_LEFT_UNARY_OP(OP)                                 \
    template <auto t>                                         \
    CATLASS_HOST_DEVICE constexpr C<(OP t)> operator OP(C<t>) \
    {                                                         \
        return {};                                            \
    }
#define TLA_BINARY_OP(OP)                                             \
    template <auto t, auto u>                                         \
    CATLASS_HOST_DEVICE constexpr C<(t OP u)> operator OP(C<t>, C<u>) \
    {                                                                 \
        return {};                                                    \
    }

TLA_LEFT_UNARY_OP(+);
TLA_LEFT_UNARY_OP(-);
TLA_LEFT_UNARY_OP(~);
TLA_LEFT_UNARY_OP(!);
TLA_LEFT_UNARY_OP(*);

TLA_BINARY_OP(+);
TLA_BINARY_OP(-);
TLA_BINARY_OP(*);
TLA_BINARY_OP(/);
TLA_BINARY_OP(%);
TLA_BINARY_OP(&);
TLA_BINARY_OP(|);
TLA_BINARY_OP(^);
TLA_BINARY_OP(<<);
TLA_BINARY_OP(>>);

#undef TLA_BINARY_OP
#undef TLA_LEFT_UNARY_OP
#undef TLA_RIGHT_UNARY_OP

//
// Named functions from math.hpp
//

#define TLA_NAMED_UNARY_FN(OP)                  \
    template <auto t>                           \
    CATLASS_HOST_DEVICE constexpr auto OP(C<t>) \
    {                                           \
        return C<OP(t)>{};                      \
    }
#define TLA_NAMED_BINARY_FN(OP)                                         \
    template <auto t, auto u>                                           \
    CATLASS_HOST_DEVICE constexpr auto OP(C<t>, C<u>)                   \
    {                                                                   \
        return C<OP(t, u)>{};                                           \
    }                                                                   \
    template <auto t, class U, TLA_REQUIRES(is_std_integral<U>::value)> \
    CATLASS_HOST_DEVICE constexpr auto OP(C<t>, U u)                    \
    {                                                                   \
        return OP(t, u);                                                \
    }                                                                   \
    template <class T, auto u, TLA_REQUIRES(is_std_integral<T>::value)> \
    CATLASS_HOST_DEVICE constexpr auto OP(T t, C<u>)                    \
    {                                                                   \
        return OP(t, u);                                                \
    }

TLA_NAMED_BINARY_FN(max);
TLA_NAMED_BINARY_FN(min);
TLA_NAMED_BINARY_FN(add);

#undef TLA_NAMED_UNARY_FN
#undef TLA_NAMED_BINARY_FN

template <typename T, T... Ns>
struct IntegerSequence {
    using value_type = T;
    static constexpr size_t size() { return sizeof...(Ns); }
};

template <typename Sequence, typename T, size_t N, typename = void>
struct MakeIntegerSequenceImpl;

template <typename T, typename NS>
struct MakeIntegerSequenceImpl<NS, T, 0> {
    typedef NS type;
};

template <typename T, T... Ns, size_t N>
struct MakeIntegerSequenceImpl<IntegerSequence<T, Ns...>, T, N, TLA_REQUIRES_T(N > 0)> {
    typedef typename MakeIntegerSequenceImpl<IntegerSequence<T, N - 1, Ns...>, T, N - 1>::type type;
};

template <typename T, T N>
using MakeIntegerSequence = typename MakeIntegerSequenceImpl<IntegerSequence<T>, T, N>::type;

// index_sequence
template <size_t... Ints>
using index_sequence = IntegerSequence<size_t, Ints...>;

template <size_t N>
using make_index_sequence = MakeIntegerSequence<size_t, N>;

// int_sequence
template <int... Ints>
using int_sequence = IntegerSequence<int, Ints...>;

template <int N>
using make_int_sequence = MakeIntegerSequence<int, N>;

// Shortcuts
template <int... Ints>
using seq = int_sequence<Ints...>;

template <int N>
using make_seq = make_int_sequence<N>;

template <class Tuple>
using tuple_seq = make_seq<tuple_size<tla::remove_cvref_t<Tuple>>::value>;

} // namespace tla

namespace tla {

namespace detail {

// EBO stands for "empty base optimization."
template <size_t N, class T, bool IsEmpty = std::is_empty<T>::value>
struct EBO;

// Specialization for types T that are empty;
template <size_t N, class T>
struct EBO<N, T, true> {
    CATLASS_HOST_DEVICE constexpr EBO() {}

    CATLASS_HOST_DEVICE constexpr EBO(T const&) {}
};

template <size_t N, class T>
CATLASS_HOST_DEVICE constexpr T getv(EBO<N, T, true> const&)
{
    return {};
}

// Specialization for types T that are not empty;
template <size_t N, class T>
struct EBO<N, T, false> {
    CATLASS_HOST_DEVICE constexpr EBO() : t_{} {}

    CATLASS_HOST_DEVICE constexpr EBO(T const& t) : t_{t} {}

    T t_;
};

template <size_t N, class T>
CATLASS_HOST_DEVICE constexpr T const& getv(EBO<N, T, false> const& x)
{
    return x.t_;
}

template <size_t N, class T>
CATLASS_HOST_DEVICE constexpr T& getv(EBO<N, T, false>& x)
{
    return x.t_;
}

// TupleBase
template <class IdxSeq, class... T>
struct TupleBase;

template <size_t... I, class... T>
struct TupleBase<index_sequence<I...>, T...> : EBO<I, T>... {
    CATLASS_HOST_DEVICE constexpr TupleBase() {}

    CATLASS_HOST_DEVICE constexpr TupleBase(T const&... t) : EBO<I, T>(t)... {}
};

} // end namespace detail

// tla::tuple class.
template <class... T>
struct tuple : detail::TupleBase<make_index_sequence<sizeof...(T)>, T...> {
    CATLASS_HOST_DEVICE constexpr tuple() {}

    CATLASS_HOST_DEVICE constexpr tuple(T const&... t)
        : detail::TupleBase<make_index_sequence<sizeof...(T)>, T...>(t...)
    {}
};

template <>
struct tuple<> {};

// get for tla::tuple
template <size_t I, class... T>
CATLASS_HOST_DEVICE constexpr decltype(auto) get(tuple<T...> const& t) noexcept
{
    static_assert(I < sizeof...(T), "Index out of range");
    return detail::getv<I>(t);
}

template <size_t I, class... T>
CATLASS_HOST_DEVICE constexpr decltype(auto) get(tuple<T...>& t) noexcept
{
    static_assert(I < sizeof...(T), "Index out of range");
    return detail::getv<I>(t);
}

template <size_t I, class... T>
CATLASS_HOST_DEVICE constexpr decltype(auto) get(tuple<T...>&& t) noexcept
{
    static_assert(I < sizeof...(T), "Index out of range");
    return detail::getv<I>(static_cast<tuple<T...>&&>(t));
}

namespace detail {

template <class T>
auto has_tuple_size(T*) -> bool_constant<(0 <= tuple_size<T>::value)>;
auto has_tuple_size(...) -> false_type;

} // end namespace detail

template <class T>
struct is_tuple : decltype(detail::has_tuple_size((T*)0)){};

template <class... T>
struct tuple_size<tla::tuple<T...>> : std::integral_constant<size_t, sizeof...(T)> {};

template <class... T>
struct tuple_size<const tla::tuple<T...>> : std::integral_constant<size_t, sizeof...(T)> {};

// make_tuple
template <class... T>
CATLASS_HOST_DEVICE constexpr tuple<T...> MakeTuple(T const&... t)
{
    return {t...};
}

} // end namespace tla

namespace tla {
//
// Apply (Unpack)
// (t, f) => f(t_0,t_1,...,t_n)
//

namespace detail {

template <class T, class F, int... I>
CATLASS_HOST_DEVICE constexpr auto apply(T&& t, F&& f, seq<I...>)
{
    return f(get<I>(static_cast<T&&>(t))...);
}

template <class T, class F, class G, int... I>
CATLASS_HOST_DEVICE constexpr auto tapply(T&& t, F&& f, G&& g, seq<I...>)
{
    return g(f(get<I>(static_cast<T&&>(t)))...);
}

template <class T0, class T1, class F, class G, int... I>
CATLASS_HOST_DEVICE constexpr auto tapply(T0&& t0, T1&& t1, F&& f, G&& g, seq<I...>)
{
    return g(f(get<I>(static_cast<T0&&>(t0)), get<I>(static_cast<T1&&>(t1)))...);
}

} // end namespace detail

template <class T, class F>
CATLASS_HOST_DEVICE constexpr auto apply(T&& t, F&& f)
{
    return detail::apply(static_cast<T&&>(t), f, tuple_seq<T>{});
}

template <class T, class F, class G>
CATLASS_HOST_DEVICE constexpr auto transform_apply(T&& t, F&& f, G&& g)
{
    if constexpr (is_tuple<remove_cvref_t<T>>::value) {
        return detail::tapply(static_cast<T&&>(t), f, g, tuple_seq<T>{});
    } else {
        return g(f(static_cast<T&&>(t)));
    }
}

template <class T0, class T1, class F, class G>
CATLASS_HOST_DEVICE constexpr auto transform_apply(T0&& t0, T1&& t1, F&& f, G&& g)
{
    if constexpr (is_tuple<remove_cvref_t<T0>>::value) {
        return detail::tapply(static_cast<T0&&>(t0), static_cast<T1&&>(t1), f, g, tuple_seq<T0>{});
    } else {
        return g(f(static_cast<T0&&>(t0), static_cast<T1&&>(t1)));
    }
}

template <class T, class F>
CATLASS_HOST_DEVICE constexpr void for_each(T&& t, F&& f)
{
    if constexpr (is_tuple<remove_cvref_t<T>>::value) {
        return detail::apply(t, [&](auto&&... a) { (f(static_cast<decltype(a)&&>(a)), ...); }, tuple_seq<T>{});
    } else {
        return f(static_cast<T&&>(t));
    }
}

struct UnpackedMakeTuple {
    template <class... T>
    CATLASS_HOST_DEVICE constexpr auto operator()(T const&... a) const
    {
        return tla::MakeTuple(a...);
    }
};

template <class T0, class T1, class F>
CATLASS_HOST_DEVICE constexpr auto transform(T0 const& t0, T1 const& t1, F&& f)
{
    if constexpr (is_tuple<T0>::value) {
        static_assert(tuple_size<T0>::value == tuple_size<T1>::value, "Mismatched tuple_size");
        return detail::tapply(t0, t1, f, UnpackedMakeTuple{}, tuple_seq<T0>{});
    } else {
        return f(t0, t1);
    }
}

template <size_t I, class T, TLA_REQUIRES(tla::is_integral<tla::remove_cvref_t<T>>::value)>
CATLASS_HOST_DEVICE constexpr decltype(auto) get(T&& t) noexcept
{
    static_assert(I == 0, "Index out of range");
    return static_cast<T&&>(t);
}

template <size_t I0, size_t I1, size_t... Is, class T>
CATLASS_HOST_DEVICE constexpr decltype(auto) get(T&& t) noexcept
{
    return get<I1, Is...>(get<I0>(static_cast<T&&>(t)));
}

// max
template <class T0, class... Ts>
CATLASS_HOST_DEVICE constexpr auto max(T0 const& t0, Ts const&... ts);

struct UnpackedMax {
    template <class... T>
    CATLASS_HOST_DEVICE constexpr auto operator()(T const&... v) const
    {
        return tla::max(v...);
    }
};

template <class T0, class... Ts>
CATLASS_HOST_DEVICE constexpr auto max(T0 const& t0, Ts const&... ts)
{
    if constexpr (is_tuple<T0>::value) {
        return tla::max(tla::apply(t0, UnpackedMax{}), ts...);
    } else if constexpr (sizeof...(Ts) == 0) {
        return t0;
    } else {
        return tla::max(t0, tla::max(ts...));
    }
}

// rank
template <int... Is, class Tuple>
CATLASS_HOST_DEVICE constexpr auto rank(Tuple const& t)
{
    if constexpr (sizeof...(Is) == 0) {
        if constexpr (is_tuple<Tuple>::value) {
            return Int<tuple_size<Tuple>::value>{};
        } else {
            return Int<1>{};
        }
    } else {
        return rank(get<Is...>(t));
    }
}

template <class Tuple>
using rank_t = decltype(rank(std::declval<Tuple>()));

template <class Tuple>
constexpr auto rank_v = rank_t<Tuple>::value;

// depth
template <int... Is, class Tuple>
CATLASS_HOST_DEVICE constexpr auto depth(Tuple const& t);

struct UnpackedDepth {
    template <class... T>
    CATLASS_HOST_DEVICE constexpr auto operator()(T const&... v) const
    {
        return tla::max(depth(v)...);
    }
};

template <int... Is, class Tuple>
CATLASS_HOST_DEVICE constexpr auto depth(Tuple const& t)
{
    if constexpr (sizeof...(Is) == 0) {
        if constexpr (is_tuple<Tuple>::value) {
            return Int<1>{} + tla::apply(t, UnpackedDepth{});
        } else {
            return Int<0>{};
        }
    } else {
        return depth(get<Is...>(t));
    }
}

template <class Tuple>
using depth_t = decltype(depth(std::declval<Tuple>()));

template <class Tuple>
constexpr auto depth_v = depth_t<Tuple>::value;

struct MultipliesUnaryLfold {
    template <class... T>
    CATLASS_HOST_DEVICE constexpr auto operator()(T const&... v) const
    {
        return (... * v);
    }
};

// Implementation of product as a function object
struct Product {
    template <class IntTuple>
    CATLASS_HOST_DEVICE constexpr auto operator()(IntTuple const& a) const
    {
        if constexpr (is_tuple<IntTuple>::value) {
            if constexpr (tuple_size<IntTuple>::value == 0) {
                return Int<1>{};
            } else {
                return tla::transform_apply(a, Product{}, MultipliesUnaryLfold{});
            }
        } else if constexpr (tla::is_integral<IntTuple>::value) {
            return a;
        }
    }
};

namespace detail {

template <size_t N, typename Sequence>
struct MakeZeroTupleImpl;

template <size_t N, size_t... Is>
struct MakeZeroTupleImpl<N, tla::index_sequence<Is...>> {
    using type = tla::tuple<tla::Int<Is * 0>...>;
};

template <size_t N>
using MakeZeroTuple = typename MakeZeroTupleImpl<N, tla::make_index_sequence<N>>::type;

} // end namespace detail

// Add
template <class IntTupleA, class IntTupleB>
CATLASS_HOST_DEVICE constexpr auto Add(IntTupleA const& a, IntTupleB const& b);

struct UnpackedAdd {
    template <class IntTupleA, class IntTupleB>
    CATLASS_HOST_DEVICE constexpr auto operator()(IntTupleA const& x, IntTupleB const& y) const
    {
        return Add(x, y);
    }
};

template <class IntTupleA, class IntTupleB>
CATLASS_HOST_DEVICE constexpr auto Add(IntTupleA const& a, IntTupleB const& b)
{
    if constexpr (is_tuple<IntTupleA>::value && is_tuple<IntTupleB>::value) {
        static_assert(tuple_size<IntTupleA>::value == tuple_size<IntTupleB>::value, "Mismatched ranks");
        return transform(a, b, UnpackedAdd{});
    } else {
        return tla::add(a, b);
    }
}

} // end namespace tla

namespace tla {
// Aliases

template <class... Shapes>
using Shape = tla::tuple<Shapes...>;

template <class... Strides>
using Stride = tla::tuple<Strides...>;

template <class... Coords>
using Coord = tla::tuple<Coords...>;

template <class... Ts>
CATLASS_HOST_DEVICE constexpr Shape<Ts...> MakeShape(Ts const&... t)
{
    return {t...};
}
template <class... Ts>
CATLASS_HOST_DEVICE constexpr Stride<Ts...> MakeStride(Ts const&... t)
{
    return {t...};
}
template <class... Ts>
CATLASS_HOST_DEVICE constexpr Coord<Ts...> MakeCoord(Ts const&... t)
{
    return {t...};
}

namespace detail {

// Type trait to generate OriginShape type with rank=R, depth=1, element type=uint32_t
template <int Rank, class Sequence = void>
struct MakeOriginShapeTypeImpl;

template <int Rank, size_t... Is>
struct MakeOriginShapeTypeImpl<Rank, tla::index_sequence<Is...>> {
    template <size_t>
    using repeat_type = uint32_t;
    using type = Shape<repeat_type<Is>...>;
};

template <class Stride>
using MakeOriginShapeType = typename MakeOriginShapeTypeImpl<rank_v<Stride>,
                                                             tla::make_index_sequence<rank_v<Stride>>>::type;

struct UnpackedMakeOriginShapeU32 {
    template <class... T>
    CATLASS_HOST_DEVICE constexpr auto operator()(T const&... a) const
    {
        return MakeShape(static_cast<uint32_t>(a)...);
    }
};

} // namespace detail

//
// Layout
//
// 自动推导 OriginShape 类型为 Shape<uint32_t...>，rank=rank_v<Stride>
template <class Shape, class Stride, class OriginShape = detail::MakeOriginShapeType<Stride>>
struct Layout : private tla::tuple<Shape, Stride, OriginShape> {
    // NOTE: This defaults static Shapes/Strides correctly, but not dynamic
    CATLASS_HOST_DEVICE constexpr Layout(Shape const& shape = {}, Stride const& stride = {},
                                         OriginShape const& originShape = {})
        : tla::tuple<Shape, Stride, OriginShape>(shape, stride, originShape)
    {}

    //
    // Accessors
    //

    static constexpr int rank = rank_v<Stride>;
    static constexpr int depth = depth_v<Stride>;

    template <int... I>
    CATLASS_HOST_DEVICE constexpr decltype(auto) shape()
    {
        return get<0, I...>(static_cast<tla::tuple<Shape, Stride, OriginShape>&>(*this));
    }

    template <int... I>
    CATLASS_HOST_DEVICE constexpr decltype(auto) shape() const
    {
        return get<0, I...>(static_cast<tla::tuple<Shape, Stride, OriginShape> const&>(*this));
    }

    template <int... I>
    CATLASS_HOST_DEVICE constexpr decltype(auto) stride()
    {
        return get<1, I...>(static_cast<tla::tuple<Shape, Stride, OriginShape>&>(*this));
    }

    template <int... I>
    CATLASS_HOST_DEVICE constexpr decltype(auto) stride() const
    {
        return get<1, I...>(static_cast<tla::tuple<Shape, Stride, OriginShape> const&>(*this));
    }

    template <int... I>
    CATLASS_HOST_DEVICE constexpr decltype(auto) originShape()
    {
        return get<2, I...>(static_cast<tla::tuple<Shape, Stride, OriginShape>&>(*this));
    }

    template <int... I>
    CATLASS_HOST_DEVICE constexpr decltype(auto) originShape() const
    {
        return get<2, I...>(static_cast<tla::tuple<Shape, Stride, OriginShape> const&>(*this));
    }

    template <class Coord>
    CATLASS_HOST_DEVICE constexpr auto operator()(Coord const& coord) const
    {
        return crd2offset(coord, shape(), stride());
    }
};

// Layout construction

template <class Shape, class Stride, class OriginShape>
CATLASS_HOST_DEVICE constexpr auto MakeLayout(Shape const& shape, Stride const& stride, OriginShape const& originShape)
{
    static_assert(is_tuple<Shape>::value || is_integral<Shape>::value);
    static_assert(is_tuple<Stride>::value || is_integral<Stride>::value);
    static_assert(is_tuple<OriginShape>::value || is_integral<OriginShape>::value);
    return Layout<Shape, Stride, OriginShape>(shape, stride, originShape);
}

template <class Shape, class Stride>
CATLASS_HOST_DEVICE constexpr auto MakeLayout(Shape const& shape, Stride const& stride)
{
    static_assert(is_tuple<Shape>::value || is_integral<Shape>::value);
    static_assert(is_tuple<Stride>::value || is_integral<Stride>::value);
    // 计算默认的 originShape：将 shape 扁平化为 depth=1，并将每个维度归一化为 uint32_t
    return MakeLayout(shape, stride, tla::transform_apply(shape, Product{}, detail::UnpackedMakeOriginShapeU32{}));
}

// Convenience tags for common layouts

template <class LayoutTag>
CATLASS_HOST_DEVICE constexpr auto MakeLayoutFromTag(LayoutTag const& tag)
{
    static_assert(
        std::is_same_v<LayoutTag, Catlass::layout::RowMajor> ||
            std::is_same_v<LayoutTag, Catlass::layout::ColumnMajor> ||
            std::is_same_v<LayoutTag, Catlass::layout::VectorLayout> ||
            std::is_same_v<LayoutTag, Catlass::layout::zN> || std::is_same_v<LayoutTag, Catlass::layout::nZ> ||
            std::is_same_v<LayoutTag, Catlass::layout::L0C>,
        "Unsupported LayoutTag for MakeLayoutFromTag, only support Catlass::layout::RowMajor or"
        "Catlass::layout::ColumnMajor or Catlass::layout::VectorLayout or Catlass::layout::zN or Catlass::layout::nZ "
        "or Catlass::layout::L0C");

    if constexpr (std::is_same_v<LayoutTag, Catlass::layout::VectorLayout>) {
        return MakeLayout(MakeShape(tag.shape(0)), MakeStride(tag.stride(0)), MakeShape(tag.shape(0)));
    } else if constexpr (std::is_same_v<LayoutTag, Catlass::layout::RowMajor>) {
        return MakeLayout(MakeShape(tag.shape(0), tag.shape(1)), MakeStride(tag.stride(0), Int<1>{}),
                          MakeShape(tag.shape(0), tag.shape(1)));
    } else if constexpr (std::is_same_v<LayoutTag, Catlass::layout::ColumnMajor>) {
        return MakeLayout(MakeShape(tag.shape(0), tag.shape(1)), MakeStride(Int<1>{}, tag.stride(1)),
                          MakeShape(tag.shape(0), tag.shape(1)));
    } else { // zN or nZ or L0C
        return MakeLayout(
            MakeShape(MakeShape(tag.shape(0), tag.shape(1)), MakeShape(tag.shape(2), tag.shape(3))),
            MakeStride(MakeStride(tag.stride(0), tag.stride(1)), MakeStride(tag.stride(2), tag.stride(3))),
            MakeShape(tag.orgShape(0), tag.orgShape(1)));
    }
}

// Return the shape of a mode
template <int... Is, class Shape, class Stride, class OriginShape>
CATLASS_HOST_DEVICE constexpr decltype(auto) shape(Layout<Shape, Stride, OriginShape>& layout)
{
    return layout.template shape<Is...>();
}

template <int... Is, class Shape, class Stride, class OriginShape>
CATLASS_HOST_DEVICE constexpr decltype(auto) shape(Layout<Shape, Stride, OriginShape> const& layout)
{
    return layout.template shape<Is...>();
}

// Return the stride of a mode
template <int... Is, class Shape, class Stride, class OriginShape>
CATLASS_HOST_DEVICE constexpr decltype(auto) stride(Layout<Shape, Stride, OriginShape>& layout)
{
    return layout.template stride<Is...>();
}

template <int... Is, class Shape, class Stride, class OriginShape>
CATLASS_HOST_DEVICE constexpr decltype(auto) stride(Layout<Shape, Stride, OriginShape> const& layout)
{
    return layout.template stride<Is...>();
}

template <int... Is, class Shape, class Stride, class OriginShape>
CATLASS_HOST_DEVICE constexpr decltype(auto) originShape(Layout<Shape, Stride, OriginShape>& layout)
{
    return layout.template originShape<Is...>();
}

template <int... Is, class Shape, class Stride, class OriginShape>
CATLASS_HOST_DEVICE constexpr decltype(auto) originShape(Layout<Shape, Stride, OriginShape> const& layout)
{
    return layout.template originShape<Is...>();
}

// Return the rank of layout
template <int... Is, class Shape, class Stride, class OriginShape>
CATLASS_HOST_DEVICE constexpr auto rank(Layout<Shape, Stride, OriginShape> const& layout)
{
    return rank(shape<Is...>(layout));
}

// Return the depth of the layout
template <int... Is, class Shape, class Stride, class OriginShape>
CATLASS_HOST_DEVICE constexpr auto depth(Layout<Shape, Stride, OriginShape> const& layout)
{
    return depth(shape<Is...>(layout));
}

// Return the offset of coord
template <class Coord, class Shape, class Stride>
CATLASS_HOST_DEVICE constexpr auto crd2offset(Coord const& coord, Shape const& shape, Stride const& stride);

namespace detail {

template <class Coord, class Shape, class Stride, int... Is>
CATLASS_HOST_DEVICE constexpr auto crd2offset_ttt(Coord const& coord, Shape const& shape, Stride const& stride,
                                                  seq<Is...>)
{
    return (... + crd2offset(get<Is>(coord), get<Is>(shape), get<Is>(stride)));
}

template <class CInt, class STuple, class DTuple, int I0, int... Is>
CATLASS_HOST_DEVICE constexpr auto crd2offset_itt(CInt const& coord, STuple const& shape, DTuple const& stride,
                                                  seq<I0, Is...>)
{
    if constexpr (sizeof...(Is) == 0) { // Avoid recursion and mod on single/last iter
        return crd2offset(coord, get<I0>(shape), get<I0>(stride));
    } else if constexpr (is_constant<0, CInt>::value) {
        return crd2offset(_0{}, get<I0>(shape), get<I0>(stride)) +
               (_0{} + ... + crd2offset(_0{}, get<Is>(shape), get<Is>(stride)));
    } else { // General case
        return crd2offset(coord % Product{}(get<I0>(shape)), get<I0>(shape), get<I0>(stride)) +
               crd2offset_itt(coord / Product{}(get<I0>(shape)), shape, stride, seq<Is...>{});
    }
}

} // end namespace detail

template <class Coord, class Shape, class Stride>
CATLASS_HOST_DEVICE constexpr auto crd2offset(Coord const& coord, Shape const& shape, Stride const& stride)
{
    if constexpr (is_tuple<Coord>::value) {
        if constexpr (is_tuple<Shape>::value) { // tuple tuple tuple
            static_assert(tuple_size<Coord>::value == tuple_size<Shape>::value, "Mismatched Ranks");
            static_assert(tuple_size<Coord>::value == tuple_size<Stride>::value, "Mismatched Ranks");
            return detail::crd2offset_ttt(coord, shape, stride, tuple_seq<Coord>{});
        } else { // tuple "int" "int"
            static_assert(sizeof(Coord) == 0, "Invalid parameters");
        }
    } else {
        if constexpr (is_tuple<Shape>::value) { // "int" tuple tuple
            static_assert(tuple_size<Shape>::value == tuple_size<Stride>::value, "Mismatched Ranks");
            return detail::crd2offset_itt(coord, shape, stride, tuple_seq<Shape>{});
        } else { // "int" "int" "int"
            return coord * stride;
        }
    }
}

template <class Layout>
struct is_layout : false_type {};
template <class Shape, class Stride, class OriginShape>
struct is_layout<Layout<Shape, Stride, OriginShape>> : true_type {};

// Layout Check
namespace detail {

template <class Layout, class Enable = void>
struct isVector {
    static bool const value = false;
};

template <class Layout>
struct isVector<Layout, std::enable_if_t<Layout::depth == 1 && Layout::rank == 1>> {
    static bool const value = (stride<0>(Layout{}) == 1);
};

template <class Layout, class Enable = void>
struct isRowMajor {
    static bool const value = false;
};

template <class Layout>
struct isRowMajor<Layout, std::enable_if_t<Layout::depth == 1 && Layout::rank == 2>> {
    static bool const value = (stride<1>(Layout{}) == 1);
};

template <class Layout, class Enable = void>
struct isColumnMajor {
    static bool const value = false;
};

template <class Layout>
struct isColumnMajor<Layout, std::enable_if_t<Layout::depth == 1 && Layout::rank == 2>> {
    static bool const value = (stride<0>(Layout{}) == 1);
};

template <class Element, class Layout, class Enable1 = void, class Enable2 = void>
struct iszN {
    static bool const value = false;
};

template <class Element, class Layout>
struct iszN<
    Element, Layout, std::enable_if_t<Layout::depth == 2 && Layout::rank == 2>,
    std::enable_if_t<rank_v<decltype(shape<0>(Layout{}))> == 2 && rank_v<decltype(shape<1>(Layout{}))> == 2 &&
                     rank_v<decltype(stride<0>(Layout{}))> == 2 && rank_v<decltype(stride<1>(Layout{}))> == 2>> {
    static constexpr uint32_t ELE_NUM_PER_C0 = Catlass::BytesToBits(Catlass::BYTE_PER_C0) /
                                               Catlass::SizeOfBits<Element>::value;
    static constexpr uint32_t ELE_NUM_PER_FRACTAL = Catlass::BytesToBits(Catlass::BYTE_PER_FRACTAL) /
                                                    Catlass::SizeOfBits<Element>::value;
    static bool const value = (shape<0, 0>(Layout{}) == Catlass::C0_NUM_PER_FRACTAL &&
                               shape<1, 0>(Layout{}) == ELE_NUM_PER_C0 && stride<1, 0>(Layout{}) == 1 &&
                               stride<0, 1>(Layout{}) == ELE_NUM_PER_FRACTAL);
};

/*
For matmul m axis is not c0 Aligned.
Exp: oriShape(m, k) : (127, 256)
zNUnAlign shape:((127, 1), (16, 256/16))  zN shape: ((16, Ceil(127/16)), (16, 256/16))
*/
template <class Element, class Layout, class Enable1 = void, class Enable2 = void>
struct iszNUnAlign {
    static bool const value = false;
};

template <class Element, class Layout>
struct iszNUnAlign<
    Element, Layout, std::enable_if_t<Layout::depth == 2 && Layout::rank == 2>,
    std::enable_if_t<rank_v<decltype(shape<0>(Layout{}))> == 2 && rank_v<decltype(shape<1>(Layout{}))> == 2>> {
    static constexpr uint32_t ELE_NUM_PER_C0 = Catlass::BytesToBits(Catlass::BYTE_PER_C0) /
                                               Catlass::SizeOfBits<Element>::value;
    static bool const value = (shape<0, 1>(Layout{}) == 1 && shape<1, 0>(Layout{}) == ELE_NUM_PER_C0 &&
                               stride<0, 0>(Layout{}) == ELE_NUM_PER_C0 && stride<1, 0>(Layout{}) == 1);
};

template <class Element, class Layout, class Enable = void>
struct iszZ {
    static bool const value = false;
};

template <class Element, class Layout>
struct iszZ<Element, Layout, std::enable_if_t<Layout::depth == 2 && Layout::rank == 2>> {
    static constexpr uint32_t ELE_NUM_PER_C0 = Catlass::BytesToBits(Catlass::BYTE_PER_C0) /
                                               Catlass::SizeOfBits<Element>::value;
    static constexpr uint32_t ELE_NUM_PER_FRACTAL = Catlass::BytesToBits(Catlass::BYTE_PER_FRACTAL) /
                                                    Catlass::SizeOfBits<Element>::value;
    static bool const value = (shape<0, 0>(Layout{}) == Catlass::C0_NUM_PER_FRACTAL &&
                               shape<1, 0>(Layout{}) == ELE_NUM_PER_C0 && stride<1, 0>(Layout{}) == 1 &&
                               stride<1, 1>(Layout{}) == ELE_NUM_PER_FRACTAL);
};

template <class Element, class Layout, class Enable1 = void, class Enable2 = void>
struct isnZ {
    static bool const value = false;
};

template <class Element, class Layout>
struct isnZ<
    Element, Layout, std::enable_if_t<Layout::depth == 2 && Layout::rank == 2>,
    std::enable_if_t<rank_v<decltype(stride<0>(Layout{}))> == 2 && rank_v<decltype(stride<1>(Layout{}))> == 2>> {
    static constexpr uint32_t ELE_NUM_PER_C0 = Catlass::BytesToBits(Catlass::BYTE_PER_C0) /
                                               Catlass::SizeOfBits<Element>::value;
    static constexpr uint32_t ELE_NUM_PER_FRACTAL = Catlass::BytesToBits(Catlass::BYTE_PER_FRACTAL) /
                                                    Catlass::SizeOfBits<Element>::value;
    static bool const value = (shape<0, 0>(Layout{}) == ELE_NUM_PER_C0 &&
                               shape<1, 0>(Layout{}) == Catlass::C0_NUM_PER_FRACTAL && stride<0, 0>(Layout{}) == 1 &&
                               stride<1, 1>(Layout{}) == ELE_NUM_PER_FRACTAL);
};

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
template <class Element, class Layout, class Enable1 = void, class Enable2 = void>
struct isMxScaleForRowMajorA {
    static bool const value = false;
};

template <class Layout>
struct isMxScaleForRowMajorA<
    float8_e8m0_t, Layout, std::enable_if_t<Layout::depth == 2 && Layout::rank == 2>,
    std::enable_if_t<rank_v<decltype(stride<0>(Layout{}))> == 1 && rank_v<decltype(stride<1>(Layout{}))> == 2 &&
                     !is_constant<2, decltype(stride<0>(Layout{}))>::value &&
                     ((rank_v<decltype(shape<0>(Layout{}))> == 1 && rank_v<decltype(shape<1>(Layout{}))> == 2) ||
                      (rank_v<decltype(shape<0>(Layout{}))> == 2 && rank_v<decltype(shape<1>(Layout{}))> == 2))>> {
    static bool const value = true;
};

template <class Element, class Layout, class Enable1 = void, class Enable2 = void>
struct isMxScaleForColumnMajorA {
    static bool const value = false;
};

template <class Layout>
struct isMxScaleForColumnMajorA<
    float8_e8m0_t, Layout, std::enable_if_t<Layout::depth == 2 && Layout::rank == 2>,
    std::enable_if_t<rank_v<decltype(stride<0>(Layout{}))> == 1 && rank_v<decltype(stride<1>(Layout{}))> == 2 &&
                     is_constant<2, decltype(stride<0>(Layout{}))>::value &&
                     ((rank_v<decltype(shape<0>(Layout{}))> == 1 && rank_v<decltype(shape<1>(Layout{}))> == 2) ||
                      (rank_v<decltype(shape<0>(Layout{}))> == 2 && rank_v<decltype(shape<1>(Layout{}))> == 2))>> {
    static bool const value = true;
};

template <class Element, class Layout, class Enable1 = void, class Enable2 = void, class Enable3 = void>
struct isMxScaleForRowMajorB {
    static bool const value = false;
};

template <class Layout>
struct isMxScaleForRowMajorB<
    float8_e8m0_t, Layout, std::enable_if_t<Layout::depth == 2 && Layout::rank == 2>,
    std::enable_if_t<rank_v<decltype(stride<0>(Layout{}))> == 2 && rank_v<decltype(stride<1>(Layout{}))> == 1>,
    std::enable_if_t<!is_constant<2, decltype(stride<0, 1>(Layout{}))>::value &&
                     ((rank_v<decltype(shape<0>(Layout{}))> == 2 && rank_v<decltype(shape<1>(Layout{}))> == 1) ||
                      (rank_v<decltype(shape<0>(Layout{}))> == 2 && rank_v<decltype(shape<1>(Layout{}))> == 2))>> {
    static bool const value = true;
};

template <class Element, class Layout, class Enable1 = void, class Enable2 = void, class Enable3 = void>
struct isMxScaleForColumnMajorB {
    static bool const value = false;
};

template <class Layout>
struct isMxScaleForColumnMajorB<
    float8_e8m0_t, Layout, std::enable_if_t<Layout::depth == 2 && Layout::rank == 2>,
    std::enable_if_t<rank_v<decltype(stride<0>(Layout{}))> == 2 && rank_v<decltype(stride<1>(Layout{}))> == 1>,
    std::enable_if_t<is_constant<2, decltype(stride<0, 1>(Layout{}))>::value &&
                     ((rank_v<decltype(shape<0>(Layout{}))> == 2 && rank_v<decltype(shape<1>(Layout{}))> == 1) ||
                      (rank_v<decltype(shape<0>(Layout{}))> == 2 && rank_v<decltype(shape<1>(Layout{}))> == 2))>> {
    static bool const value = true;
};

template <class Element, class Layout, class Enable1 = void, class Enable2 = void>
struct isMxScaleForzZ {
    static bool const value = false;
};

template <class Layout>
struct isMxScaleForzZ<
    float8_e8m0_t, Layout, std::enable_if_t<Layout::depth == 2 && Layout::rank == 2>,
    std::enable_if_t<rank_v<decltype(shape<0>(Layout{}))> == 2 && rank_v<decltype(shape<1>(Layout{}))> == 2 &&
                     rank_v<decltype(stride<0>(Layout{}))> == 2 && rank_v<decltype(stride<1>(Layout{}))> == 2>> {
    // TagToLayout zZ for e8m0 uses BYTE_PER_C0 (32) in shape, not MX MakeMxScaleLayout's 2; match by rank only.
    static bool const value = true;
};

template <class Element, class Layout, class Enable1 = void, class Enable2 = void>
struct isMxScaleFornN {
    static bool const value = false;
};

template <class Layout>
struct isMxScaleFornN<
    float8_e8m0_t, Layout, std::enable_if_t<Layout::depth == 2 && Layout::rank == 2>,
    std::enable_if_t<rank_v<decltype(shape<0>(Layout{}))> == 2 && rank_v<decltype(shape<1>(Layout{}))> == 2 &&
                     rank_v<decltype(stride<0>(Layout{}))> == 2 && rank_v<decltype(stride<1>(Layout{}))> == 2>> {
    static bool const value = true;
};
#endif

} // end namespace detail

// Advanced Layout constructions

// Make a vector layout.
template <class T>
CATLASS_HOST_DEVICE constexpr auto MakeLayout(T const& len)
{
    return MakeLayout(MakeShape(len), MakeStride(Int<1>{}), MakeShape(len));
}

// Make a inner layout with Rows and Cols.
template <class Element, class LayoutTag, class T, class U>
CATLASS_HOST_DEVICE constexpr auto MakeLayout(T const& rows, U const& cols)
{
    static_assert(std::is_same_v<LayoutTag, Catlass::layout::RowMajor> ||
                      std::is_same_v<LayoutTag, Catlass::layout::ColumnMajor> ||
                      std::is_same_v<LayoutTag, Catlass::layout::VectorLayout> ||
                      std::is_same_v<LayoutTag, Catlass::layout::zN> ||
                      std::is_same_v<LayoutTag, Catlass::layout::nZ> ||
                      std::is_same_v<LayoutTag, Catlass::layout::zZ> || std::is_same_v<LayoutTag, Catlass::layout::L0C>,
                  "Unsupported LayoutTag for MakeLayout, only RowMajor/ColumnMajor/VectorLayout/zN/nZ/zZ/L0C");

    constexpr uint32_t ELE_NUM_PER_C0 = Catlass::BytesToBits(Catlass::BYTE_PER_C0) /
                                        Catlass::SizeOfBits<Element>::value;
    constexpr uint32_t ELE_NUM_PER_FRACTAL = Catlass::BytesToBits(Catlass::BYTE_PER_FRACTAL) /
                                             Catlass::SizeOfBits<Element>::value;

    if constexpr (std::is_same_v<LayoutTag, Catlass::layout::VectorLayout>) {
        return MakeLayout(MakeShape(cols), MakeStride(Int<1>{}), MakeShape(cols));
    } else if constexpr (std::is_same_v<LayoutTag, Catlass::layout::RowMajor>) {
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
        if constexpr (std::is_same_v<Element, float4_e2m1x2_t> || std::is_same_v<Element, float4_e1m2x2_t>) {
            return MakeLayout(MakeShape(rows, cols), MakeStride((int64_t)RoundUp(cols, 2), Int<1>{}),
                              MakeShape(rows, cols));
        }
#endif
        return MakeLayout(MakeShape(rows, cols), MakeStride((int64_t)cols, Int<1>{}), MakeShape(rows, cols));
    } else if constexpr (std::is_same_v<LayoutTag, Catlass::layout::ColumnMajor>) {
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
        if constexpr (std::is_same_v<Element, float4_e2m1x2_t> || std::is_same_v<Element, float4_e1m2x2_t>) {
            return MakeLayout(MakeShape(rows, cols), MakeStride(Int<1>{}, (int64_t)RoundUp(rows, 2)),
                              MakeShape(rows, cols));
        }
#endif
        return MakeLayout(MakeShape(rows, cols), MakeStride(Int<1>{}, (int64_t)rows), MakeShape(rows, cols));
    } else if constexpr (std::is_same_v<LayoutTag, Catlass::layout::zN>) {
        return MakeLayout(
            MakeShape(MakeShape(Int<Catlass::C0_NUM_PER_FRACTAL>{}, CeilDiv(rows, Int<Catlass::C0_NUM_PER_FRACTAL>{})),
                      MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(cols, Int<ELE_NUM_PER_C0>{}))),
            MakeStride(
                MakeStride(Int<ELE_NUM_PER_C0>{}, Int<ELE_NUM_PER_FRACTAL>{}),
                MakeStride(Int<1>{}, RoundUp((int64_t)rows, Int<Catlass::C0_NUM_PER_FRACTAL>{}) * ELE_NUM_PER_C0)),
            MakeShape(rows, cols));
    } else if constexpr (std::is_same_v<LayoutTag, Catlass::layout::zZ>) {
        return MakeLayout(
            MakeShape(MakeShape(Int<Catlass::C0_NUM_PER_FRACTAL>{}, CeilDiv(rows, Int<Catlass::C0_NUM_PER_FRACTAL>{})),
                      MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(cols, Int<ELE_NUM_PER_C0>{}))),
            MakeStride(MakeStride(Int<ELE_NUM_PER_C0>{},
                                  RoundUp((int64_t)cols, Int<ELE_NUM_PER_C0>{}) * Catlass::C0_NUM_PER_FRACTAL),
                       MakeStride(Int<1>{}, Int<ELE_NUM_PER_FRACTAL>{})),
            MakeShape(rows, cols));
    } else if constexpr (std::is_same_v<LayoutTag, Catlass::layout::L0C>) {
        constexpr uint32_t ELE_NUM_PER_FRACTAL = 256;
        return MakeLayout(
            MakeShape(MakeShape(Int<Catlass::C0_NUM_PER_FRACTAL>{}, CeilDiv(rows, Int<Catlass::C0_NUM_PER_FRACTAL>{})),
                      MakeShape(Int<Catlass::C0_NUM_PER_FRACTAL>{}, CeilDiv(cols, Int<Catlass::C0_NUM_PER_FRACTAL>{}))),
            MakeStride(MakeStride(Int<Catlass::C0_NUM_PER_FRACTAL>{}, Int<ELE_NUM_PER_FRACTAL>{}),
                       MakeStride(Int<1>{}, RoundUp((int64_t)rows, Int<Catlass::C0_NUM_PER_FRACTAL>{}) *
                                                Catlass::C0_NUM_PER_FRACTAL)),
            MakeShape(rows, cols));
    } else {
        return MakeLayout(
            MakeShape(MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(rows, Int<ELE_NUM_PER_C0>{})),
                      MakeShape(Int<Catlass::C0_NUM_PER_FRACTAL>{}, CeilDiv(cols, Int<Catlass::C0_NUM_PER_FRACTAL>{}))),
            MakeStride(
                MakeStride(Int<1>{}, RoundUp((int64_t)cols, Int<Catlass::C0_NUM_PER_FRACTAL>{}) * ELE_NUM_PER_C0),
                MakeStride(Int<ELE_NUM_PER_C0>{}, Int<ELE_NUM_PER_FRACTAL>{})),
            MakeShape(rows, cols));
    }
}

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
template <class Element, class LayoutTag, bool isMxScaleB, class T, class U>
CATLASS_HOST_DEVICE constexpr auto MakeMxScaleLayout(T const& rows, U const& cols)
{
    static_assert(std::is_same_v<Element, float8_e8m0_t> && (std::is_same_v<LayoutTag, Catlass::layout::RowMajor> ||
                                                             std::is_same_v<LayoutTag, Catlass::layout::ColumnMajor> ||
                                                             std::is_same_v<LayoutTag, Catlass::layout::zZ> ||
                                                             std::is_same_v<LayoutTag, Catlass::layout::nN>),
                  "only support RowMajor, ColumnMajor, zZ, nN in fp8_e8m0_t dtype");

    constexpr uint32_t ELE_NUM_PER_C0 = 2;
    constexpr uint32_t ELE_NUM_PER_FRACTAL = 32;

    if constexpr (std::is_same_v<LayoutTag, Catlass::layout::RowMajor>) {
        if constexpr (!isMxScaleB) {
            return MakeLayout(
                MakeShape(rows, MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(cols, Int<ELE_NUM_PER_C0>{}))),
                MakeStride(RoundUp(cols, Int<ELE_NUM_PER_C0>{}), MakeStride(Int<1>{}, Int<ELE_NUM_PER_C0>{})),
                MakeShape(rows, cols));
        } else {
            return MakeLayout(MakeShape(MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(rows, Int<ELE_NUM_PER_C0>{})), cols),
                              MakeStride(MakeStride(Int<1>{}, cols * ELE_NUM_PER_C0), Int<ELE_NUM_PER_C0>{}),
                              MakeShape(rows, cols));
        }
    } else if constexpr (std::is_same_v<LayoutTag, Catlass::layout::ColumnMajor>) {
        if constexpr (!isMxScaleB) {
            return MakeLayout(MakeShape(rows, MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(cols, Int<ELE_NUM_PER_C0>{}))),
                              MakeStride(Int<ELE_NUM_PER_C0>{}, MakeStride(Int<1>{}, rows * ELE_NUM_PER_C0)),
                              MakeShape(rows, cols));
        } else {
            return MakeLayout(
                MakeShape(MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(rows, Int<ELE_NUM_PER_C0>{})), cols),
                MakeStride(MakeStride(Int<1>{}, Int<ELE_NUM_PER_C0>{}), RoundUp(rows, Int<ELE_NUM_PER_C0>{})),
                MakeShape(rows, cols));
        }
    } else if constexpr (std::is_same_v<LayoutTag, Catlass::layout::zZ>) {
        return MakeLayout(
            MakeShape(MakeShape(Int<Catlass::C0_NUM_PER_FRACTAL>{}, CeilDiv(rows, Int<Catlass::C0_NUM_PER_FRACTAL>{})),
                      MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(cols, Int<ELE_NUM_PER_C0>{}))),
            MakeStride(MakeStride(Int<ELE_NUM_PER_C0>{},
                                  RoundUp((int64_t)cols, Int<ELE_NUM_PER_C0>{}) * Catlass::C0_NUM_PER_FRACTAL),
                       MakeStride(Int<1>{}, Int<ELE_NUM_PER_FRACTAL>{})),
            MakeShape(rows, cols));
    } else {
        return MakeLayout(
            MakeShape(MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(rows, Int<ELE_NUM_PER_C0>{})),
                      MakeShape(Int<Catlass::C0_NUM_PER_FRACTAL>{}, CeilDiv(cols, Int<Catlass::C0_NUM_PER_FRACTAL>{}))),
            MakeStride(MakeStride(Int<1>{}, Int<ELE_NUM_PER_FRACTAL>{}),
                       MakeStride(Int<ELE_NUM_PER_C0>{},
                                  RoundUp((int64_t)rows, Int<ELE_NUM_PER_C0>{}) * Catlass::C0_NUM_PER_FRACTAL)),
            MakeShape(rows, cols));
    }
}
#endif

namespace detail {

template <class OriginBase, class TileShape, class Coord, int... Is>
CATLASS_HOST_DEVICE constexpr auto CropOriginShape(OriginBase const& originBase, TileShape const& tileShape,
                                                   Coord const& coord, seq<Is...>)
{
    return MakeShape(tla::min(static_cast<uint32_t>(get<Is>(tileShape)),
                              (static_cast<uint32_t>(get<Is>(coord)) < static_cast<uint32_t>(get<Is>(originBase))) ?
                                  (static_cast<uint32_t>(get<Is>(originBase)) - static_cast<uint32_t>(get<Is>(coord))) :
                                  0u)...);
}

} // namespace detail

/// 创建 tile layout：使用指定的 tile 尺寸用于内存布局计算，同时携带实际逻辑尺寸（origin_shape）。
/// coord 是元素坐标，用于计算实际的 originShape（处理边界情况）。
/// Supports layouts of any rank (rank >= 1) for depth==1 layouts.
/// For depth>1 (fractal) layouts, currently only rank-2 is supported.
template <class Layout, class TileShape, class Coord>
CATLASS_HOST_DEVICE constexpr auto GetTileLayout(Layout const& layout, TileShape const& tileShape, Coord const& coord)
{
    static_assert(is_tuple<TileShape>::value && depth_v<TileShape> == 1 && rank_v<TileShape> >= 1,
                  "GetTileLayout: TileShape must be a flat tuple with rank >= 1.");
    static_assert(is_tuple<Coord>::value && depth_v<Coord> == 1 && rank_v<Coord> == rank_v<TileShape>,
                  "GetTileLayout: Coord must have the same rank as TileShape.");

    // 统一计算 tail tile 的逻辑尺寸（originShape 裁剪）
    auto tileOriginShape = detail::CropOriginShape(layout.originShape(), tileShape, coord, tuple_seq<TileShape>{});

    // depth==1 的布局（vector/matrix/tensor）：tile shape 直接作为 memory-layout shape
    // 支持任意 rank >= 1（但必须与 layout.rank 匹配）
    if constexpr (Layout::depth == 1) {
        static_assert(Layout::rank == rank_v<TileShape>,
                      "GetTileLayout: for depth==1 layouts, TileShape rank must match layout rank.");
        return MakeLayout(tileShape, layout.stride(), tileOriginShape);
    } else {
        // depth>1 的布局（fractal layout）：目前只支持 rank=2
        // 因为 fractal layout 通常用于矩阵（rank-2），需要把 (rows, cols) 转为同结构嵌套 shape
        static_assert(rank_v<TileShape> == 2,
                      "GetTileLayout: for depth>1 (fractal) layouts, TileShape must be rank-2 (rows, cols).");

        const uint32_t rows = get<0>(tileShape);
        const uint32_t cols = get<1>(tileShape);

        // MakeMxScaleLayout RowMajor A 等：第一维为行长度，第二维为 (C0, ceil(cols/C0))；与 catlass_dev
        // `MakeLayoutTile` 中 rank(shape<0>)==1 && rank(shape<1>)==2 分支一致。
        if constexpr (Layout::depth == 2 && Layout::rank == 2 && rank_v<decltype(shape<0>(Layout{}))> == 1 &&
                      rank_v<decltype(shape<1>(Layout{}))> == 2) {
            constexpr uint32_t ELE_NUM_PER_C0 = decltype(shape<1, 0>(layout))::value;
            return MakeLayout(MakeShape(rows, MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(cols, Int<ELE_NUM_PER_C0>{}))),
                              layout.stride(), tileOriginShape);
        }
        // MakeMxScaleLayout B 侧等：shape 为 ((C0, ceil(rows/C0)), cols)；与 catlass_dev `MakeLayoutTile` 中
        // rank(shape<0>)==2 && rank(shape<1>)==1 分支一致。
        else if constexpr (Layout::depth == 2 && Layout::rank == 2 && rank_v<decltype(shape<0>(Layout{}))> == 2 &&
                           rank_v<decltype(shape<1>(Layout{}))> == 1) {
            constexpr uint32_t ELE_NUM_PER_C0 = decltype(shape<0, 0>(layout))::value;
            return MakeLayout(MakeShape(MakeShape(Int<ELE_NUM_PER_C0>{}, CeilDiv(rows, Int<ELE_NUM_PER_C0>{})), cols),
                              layout.stride(), tileOriginShape);
        }
        // 典型 fractal（zN/nZ 等）：shape<0,0>、shape<1,0> 均为编译期常量；嵌套 ((r0,...),(c0,...))。
        else if constexpr (is_static<decltype(shape<0, 0>(layout))>::value &&
                           is_static<decltype(shape<1, 0>(layout))>::value) {
            constexpr uint32_t dstInnerShapeRow = decltype(shape<0, 0>(layout))::value;
            constexpr uint32_t dstInnerShapeCol = decltype(shape<1, 0>(layout))::value;
            return MakeLayout(MakeShape(MakeShape(Int<dstInnerShapeRow>{}, CeilDiv<dstInnerShapeRow>(rows)),
                                        MakeShape(Int<dstInnerShapeCol>{}, CeilDiv<dstInnerShapeCol>(cols))),
                              layout.stride(), tileOriginShape);
        }
        // 内层块尺寸非编译期常量：运行期从 layout 读取再分块。
        else {
            const uint32_t dstInnerShapeRow = shape<0, 0>(layout);
            const uint32_t dstInnerShapeCol = shape<1, 0>(layout);
            return MakeLayout(MakeShape(MakeShape(dstInnerShapeRow, CeilDiv(rows, dstInnerShapeRow)),
                                        MakeShape(dstInnerShapeCol, CeilDiv(cols, dstInnerShapeCol))),
                              layout.stride(), tileOriginShape);
        }
    }
}

template <class T, class U>
CATLASS_HOST_DEVICE constexpr auto MakeLayoutL0C(T const& rows, U const& cols)
{
    constexpr uint32_t ELE_NUM_PER_FRACTAL = 256;
    return MakeLayout(
        MakeShape(MakeShape(Int<Catlass::C0_NUM_PER_FRACTAL>{}, CeilDiv(rows, Int<Catlass::C0_NUM_PER_FRACTAL>{})),
                  MakeShape(Int<Catlass::C0_NUM_PER_FRACTAL>{}, CeilDiv(cols, Int<Catlass::C0_NUM_PER_FRACTAL>{}))),
        MakeStride(MakeStride(Int<Catlass::C0_NUM_PER_FRACTAL>{}, Int<ELE_NUM_PER_FRACTAL>{}),
                   MakeStride(Int<1>{}, RoundUp((int64_t)rows, Int<Catlass::C0_NUM_PER_FRACTAL>{}) *
                                            Catlass::C0_NUM_PER_FRACTAL)),
        MakeShape(rows, cols));
}

//
// Layout transforms
//
namespace detail {

// Prepend one leading dimension to a layout type
// This is the general form of "make batched layout":
// - Given a base layout type of rank R, create a new layout of rank R+1 by
//   prefixing (batchShape, batchStride, batchOrigin) to the existing shape/stride/originShape.
//   intentionally preserve the *types* of each stride element from the original layout
template <class Layout, class NewShapeT = uint32_t, class NewStrideT = int64_t, class NewOriginT = uint32_t,
          class Seq = tla::make_seq<Layout::rank>>
struct PrependDimLayout;

template <class Layout, class NewShapeT, class NewStrideT, class NewOriginT, int... Is>
struct PrependDimLayout<Layout, NewShapeT, NewStrideT, NewOriginT, tla::seq<Is...>> {
    using ShapeOld = tla::remove_cvref_t<decltype(std::declval<Layout const&>().shape())>;
    using StrideOld = tla::remove_cvref_t<decltype(std::declval<Layout const&>().stride())>;
    using OriginOld = tla::remove_cvref_t<decltype(std::declval<Layout const&>().originShape())>;

    using ShapeNew = tla::Shape<NewShapeT, tla::remove_cvref_t<decltype(tla::get<Is>(std::declval<ShapeOld>()))>...>;
    using StrideNew = tla::Stride<NewStrideT,
                                  tla::remove_cvref_t<decltype(tla::get<Is>(std::declval<StrideOld>()))>...>;
    using OriginNew = tla::Shape<NewOriginT, tla::remove_cvref_t<decltype(tla::get<Is>(std::declval<OriginOld>()))>...>;

    using type = tla::Layout<ShapeNew, StrideNew, OriginNew>;
};

} // namespace detail

template <class Layout, class NewShapeT = uint32_t, class NewStrideT = int64_t, class NewOriginT = uint32_t>
using PrependDimLayout_t = typename detail::PrependDimLayout<Layout, NewShapeT, NewStrideT, NewOriginT>::type;

template <class Layout>
using MakeBatchedLayout_t = PrependDimLayout_t<Layout>;

//
// Underscore slicing utilities
//
namespace detail {

// Safe "element type at index I" helper that avoids instantiating get<I> for invalid indices.
template <class Coord, int I, class Enable = void>
struct coord_elem_type {
    using type = void;
};
template <class Coord, int I>
struct coord_elem_type<Coord, I,
                       std::enable_if_t<(I >= 0) && (I < (int)tla::tuple_size<tla::remove_cvref_t<Coord>>::value)>> {
    using type = tla::remove_cvref_t<decltype(tla::get<I>(std::declval<Coord>()))>;
};

template <class Coord, int I>
struct coord_elem_is_underscore : tla::is_underscore<typename coord_elem_type<Coord, I>::type> {};

// Count underscores.
template <class Coord, int I, class Enable = void>
struct underscore_count_from : tla::integral_constant<int, 0> {};
template <class Coord, int I>
struct underscore_count_from<Coord, I, std::enable_if_t<(I >= 0)>> {
    static constexpr int value = (coord_elem_is_underscore<Coord, I>::value ? 1 : 0) +
                                 underscore_count_from<Coord, I - 1>::value;
};
template <class Coord>
struct underscore_count
    : tla::integral_constant<
          int, underscore_count_from<Coord, (int)tla::tuple_size<tla::remove_cvref_t<Coord>>::value - 1>::value> {};

// Build index sequences for underscore dims (stable 0..R-1 recursion).
template <class Coord, int I, int R, int... Is>
struct underscore_indices_impl;
template <class Coord, int R, int... Is>
struct underscore_indices_impl<Coord, R, R, Is...> {
    using type = seq<Is...>;
};
template <class Coord, int I, int R, int... Is>
struct underscore_indices_impl
    : std::conditional_t<coord_elem_is_underscore<Coord, I>::value, underscore_indices_impl<Coord, I + 1, R, Is..., I>,
                         underscore_indices_impl<Coord, I + 1, R, Is...>> {};

template <class Coord>
using underscore_indices = typename underscore_indices_impl<
    Coord, 0, (int)tla::tuple_size<tla::remove_cvref_t<Coord>>::value>::type;

// Replace every tla::_ with 0 for offset computation.
template <class T>
CATLASS_HOST_DEVICE constexpr decltype(auto) underscore_to_zero(T const& x)
{
    if constexpr (tla::is_underscore<T>::value) {
        return tla::_0{};
    } else {
        return x;
    }
}

template <class Coord, int... I>
CATLASS_HOST_DEVICE constexpr auto replace_underscore_with_zero_impl(Coord const& c, seq<I...>)
{
    return tla::MakeCoord(underscore_to_zero(tla::get<I>(c))...);
}

template <class Coord>
CATLASS_HOST_DEVICE constexpr auto replace_underscore_with_zero(Coord const& c)
{
    static_assert(tla::is_tuple<tla::remove_cvref_t<Coord>>::value, "Coord must be tla::tuple for underscore slicing.");
    return replace_underscore_with_zero_impl(c, tuple_seq<Coord>{});
}

// Build a layout from selected top-level indices of `layout`.
template <class Layout, int... Is>
CATLASS_HOST_DEVICE constexpr auto select_layout(Layout const& layout, seq<Is...>)
{
    auto shape_new = tla::MakeTuple(tla::get<Is>(layout.shape())...);
    auto stride_new = tla::MakeTuple(tla::get<Is>(layout.stride())...);
    auto origin_new = tla::MakeTuple(tla::get<Is>(layout.originShape())...);
    return tla::MakeLayout(shape_new, stride_new, origin_new);
}

} // namespace detail

//
// slice_and_offset
//
// A lightweight helper that factors underscore slicing into:
// - a projected layout (keeping only underscored dimensions, in-order), and
// - a base offset computed at the fixed indices (underscored dims treated as 0).
//
// Notes:
// - `coord_arg` must be a one-level `tla::tuple` and contain at least one `tla::_`.
// - This function does not perform runtime bounds checks against originShape(); out-of-bounds is undefined behavior.
// - Returned `offset` is an element offset intended for `BuiltinTensor::operator[](offset)` view creation.
template <class CoordArg, class Layout, class BaseCoord>
CATLASS_HOST_DEVICE constexpr auto slice_and_offset(CoordArg const& coord_arg, Layout const& layout,
                                                    BaseCoord const& base_coord)
{
    static_assert(tla::is_tuple<tla::remove_cvref_t<CoordArg>>::value, "slice_and_offset expects a tuple CoordArg.");
    static_assert(depth_v<CoordArg> == 1, "slice_and_offset only supports one-level CoordArg (no nested tuples).");
    static_assert((int)tla::tuple_size<tla::remove_cvref_t<CoordArg>>::value == (int)Layout::rank,
                  "slice_and_offset requires CoordArg rank == Layout::rank.");
    static_assert(tla::is_tuple<tla::remove_cvref_t<BaseCoord>>::value, "slice_and_offset expects a tuple BaseCoord.");
    static_assert((int)tla::tuple_size<tla::remove_cvref_t<BaseCoord>>::value == (int)Layout::rank,
                  "slice_and_offset requires BaseCoord rank == Layout::rank.");

    constexpr int k = detail::underscore_count<CoordArg>::value;
    static_assert(k > 0, "slice_and_offset requires at least one underscore.");
    static_assert(k <= Layout::rank, "Invalid underscore count.");

    // Compute base offset using zeros for underscores
    auto coord0 = detail::replace_underscore_with_zero(coord_arg);
    auto full0 = Add(base_coord, coord0);
    auto offset = (int64_t)layout(full0);

    // Determine output dims (underscored dims) and build projected layout.
    using Us = detail::underscore_indices<CoordArg>;
    auto layout_proj = detail::select_layout(layout, Us{});

    return tla::MakeTuple(layout_proj, offset);
}

// Convenience overload (no base_coord): assume base_coord == 0.
template <class CoordArg, class Layout>
CATLASS_HOST_DEVICE constexpr auto slice_and_offset(CoordArg const& coord_arg, Layout const& layout)
{
    using Z = detail::MakeZeroTuple<Layout::rank>;
    return slice_and_offset(coord_arg, layout, Z{});
}

//
// Tensor
//

namespace detail {

template <class A, class B, int... Is>
CATLASS_DEVICE constexpr auto HadamardU32(A const& a, B const& b, seq<Is...>)
{
    return MakeCoord((static_cast<uint32_t>(get<Is>(a)) * static_cast<uint32_t>(get<Is>(b)))...);
}

template <class TensorT, class CoordT, class ShapeT, int R>
CATLASS_DEVICE constexpr auto GetTileImpl(TensorT const& tensor, CoordT const& coord, ShapeT const& shape, Int<R>)
{
    static_assert(is_tuple<CoordT>::value && depth_v<CoordT> == 1 && rank_v<CoordT> == R, "Coord rank mismatch.");
    static_assert(is_tuple<ShapeT>::value && depth_v<ShapeT> == 1 && rank_v<ShapeT> == R, "Shape rank mismatch.");

    auto layoutNew = GetTileLayout(tensor.layout(), shape, coord);
    auto coordNew = Add(tensor.coord(), coord);
    return MakeTensor(tensor.data(), layoutNew, coordNew, Catlass::Arch::PositionType<TensorT::position>{});
}

template <class TensorT, class TileCoord, class TileShape, int R>
CATLASS_DEVICE constexpr auto TileViewImpl(TensorT const& tensor, TileCoord const& tileCoord,
                                           TileShape const& tileShape, Int<R>)
{
    static_assert(is_tuple<TileCoord>::value && depth_v<TileCoord> == 1 && rank_v<TileCoord> == R,
                  "TileCoord rank mismatch.");
    static_assert(is_tuple<TileShape>::value && depth_v<TileShape> == 1 && rank_v<TileShape> == R,
                  "TileShape rank mismatch.");

    auto elementOffset = HadamardU32(tileCoord, tileShape, tuple_seq<TileCoord>{});
    auto layoutNew = GetTileLayout(tensor.layout(), tileShape, elementOffset);
    auto coordNew = Add(tensor.coord(), elementOffset);
    return MakeTensor(tensor.data(), layoutNew, coordNew, Catlass::Arch::PositionType<TensorT::position>{});
}

} // namespace detail

template <class BuiltinTensor, class Layout_, class Coord_, AscendC::TPosition Position>
struct Tensor {
    using Element = typename BuiltinTensor::PrimType;
    using Layout = Layout_;
    using Coord = Coord_;
    static constexpr AscendC::TPosition position = Position;

    CATLASS_HOST_DEVICE constexpr Tensor() {}

    CATLASS_HOST_DEVICE constexpr Tensor(BuiltinTensor const& builtinTensor, Layout const& layout,
                                         Coord const& coord = {})
        : rep_(builtinTensor, layout, coord)
    {}

    //
    // Accessors
    //

    static constexpr int rank = Layout::rank;

    CATLASS_HOST_DEVICE constexpr decltype(auto) tensor() const { return *this; }

    CATLASS_HOST_DEVICE constexpr decltype(auto) data() const { return get<0>(rep_); }

    CATLASS_HOST_DEVICE constexpr decltype(auto) data() { return get<0>(rep_); }

    CATLASS_HOST_DEVICE constexpr decltype(auto) layout() const { return get<1>(rep_); }

    CATLASS_HOST_DEVICE constexpr decltype(auto) coord() const { return get<2>(rep_); }

    CATLASS_HOST_DEVICE constexpr decltype(auto) shape() const { return layout().shape(); }

    CATLASS_HOST_DEVICE constexpr decltype(auto) stride() const { return layout().stride(); }

    CATLASS_HOST_DEVICE constexpr decltype(auto) originShape() const { return layout().originShape(); }

    //
    // Indexing / slicing
    //
    // - No underscore: returns `data()[layout()(coord()+coord_arg)]`
    // - Underscores (0..rank, one-level coord): returns a subtensor view over the underscored dimensions (kept
    // in-order)
    //   Notes:
    //   - Coord must be one-level (no nested tuples in coord elements).
    //   - Fixed (non-underscore) indices are expected to be within originShape(). This implementation does not
    //     generally perform runtime bounds checks/cropping; out-of-bounds indices result in undefined behavior.
    template <class CoordArg>
    CATLASS_HOST_DEVICE constexpr decltype(auto) operator()(CoordArg const& coord_arg) const
    {
        if constexpr (tla::is_tuple<tla::remove_cvref_t<CoordArg>>::value) {
            static_assert(depth_v<CoordArg> == 1,
                          "Underscore slicing only supports one-level Coord (no nested tuples).");
            static_assert(tla::tuple_size<tla::remove_cvref_t<CoordArg>>::value == Layout::rank,
                          "Tensor::operator()(coord): Coord rank must equal tensor rank (Layout::rank).");

            constexpr int k = detail::underscore_count<CoordArg>::value;
            if constexpr (k > 0) {
                static_assert(k <= Layout::rank, "Invalid underscore count.");

                auto sliced = tla::slice_and_offset(coord_arg, layout(), coord());
                auto layout_proj = tla::get<0>(sliced);
                auto offset = (int64_t)tla::get<1>(sliced);

                using CoordZ = detail::MakeZeroTuple<(size_t)k>;
                auto data_new = data()[static_cast<uint64_t>(offset)];
                return Tensor<decltype(data_new), decltype(layout_proj), CoordZ, position>(data_new, layout_proj,
                                                                                           CoordZ{});
            } else {
                // No underscore: point view at coord() + coord_arg
                auto full = Add(coord(), coord_arg);
                return data()[layout()(full)];
            }
        } else {
            // Scalar coordinate convenience (rank-1): treat it as a 1D coord tuple.
            static_assert(Layout::rank == 1, "Tensor::operator()(scalar) is only supported for rank-1 tensors.");
            auto full = Add(coord(), MakeCoord(coord_arg));
            return data()[layout()(full)];
        }
    }

    template <class Coord0, class Coord1, class... Coords>
    CATLASS_HOST_DEVICE constexpr decltype(auto) operator()(Coord0 const& c0, Coord1 const& c1,
                                                            Coords const&... cs) const
    {
        return operator()(MakeCoord(c0, c1, cs...));
    }

    tla::tuple<BuiltinTensor, Layout, Coord> rep_;
};

template <class BuiltinTensor, class Layout, class PositionType>
CATLASS_HOST_DEVICE constexpr auto MakeTensor(BuiltinTensor const& builtinTensor, Layout const& layout, PositionType)
{
    using Coord = detail::MakeZeroTuple<Layout::rank>;
    return Tensor<BuiltinTensor, Layout, Coord, PositionType::value>(builtinTensor, layout);
}

template <class BuiltinTensor, class Layout, class Coord, class PositionType>
CATLASS_HOST_DEVICE constexpr auto MakeTensor(BuiltinTensor const& builtinTensor, Layout const& layout,
                                              Coord const& coord, PositionType)
{
    return Tensor<BuiltinTensor, Layout, Coord, PositionType::value>(builtinTensor, layout, coord);
}

// Get a tile from tensor, automatically handling boundary cases (tail tile).
// coord is element coordinate; shape is tile size for memory layout.
// The returned Tensor's layout.shape() is used for memory layout calculation,
// and layout.originShape() is the actual logical size (may be smaller than shape).
// Supports tensors of any rank (rank >= 1).
template <class Tensor, class Coord, class Shape>
CATLASS_DEVICE constexpr auto GetTile(Tensor const& tensor, Coord const& coord, Shape const& shape)
{
    static_assert(Tensor::rank >= 1, "GetTile requires tensor rank >= 1.");
    static_assert(Tensor::rank == rank_v<Coord> && Tensor::rank == rank_v<Shape>,
                  "GetTile: coord and shape must have the same rank as the tensor.");
    return detail::GetTileImpl(tensor, coord, shape, Int<Tensor::rank>{});
}

// 从 tensor 中获取一个 tile，自动处理边界情况（tail tile）。
// tileCoord 是 tile 单位坐标；tileShape 是用于内存布局的 tile 尺寸。
// 返回的 Tensor 的 layout.shape() 用于内存布局计算，layout.originShape() 是实际逻辑尺寸（可能小于 tileShape）。
// TileView(tensor, tileCoord, tileShape) = GetTile(tensor, tileCoord ⊙ tileShape, tileShape)
// Supports tensors of any rank (rank >= 1).
template <class TensorT, class TileCoord, class TileShape>
CATLASS_DEVICE constexpr auto TileView(TensorT const& tensor, TileCoord const& tileCoord, TileShape const& tileShape)
{
    static_assert(TensorT::rank >= 1, "TileView requires tensor rank >= 1.");
    static_assert(TensorT::rank == rank_v<TileCoord> && TensorT::rank == rank_v<TileShape>,
                  "TileView: tileCoord and tileShape must have the same rank as the tensor.");
    return detail::TileViewImpl(tensor, tileCoord, tileShape, Int<TensorT::rank>{});
}

// 创建一个与另一个 Tensor 类似的 Tensor：
// 目标 layout 根据 LayoutTagDst 构造，从 LikeTensor::Element 推断 ElementDst，从 likeTensor 的 originShape 提取尺寸。
template <class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType>
CATLASS_HOST_DEVICE constexpr auto MakeTensorLike(BuiltinTensor const& builtinTensor, LikeTensor const& likeTensor,
                                                  PositionType)
{
    using ElementDst = typename LikeTensor::Element;
    static_assert(std::is_same_v<typename BuiltinTensor::PrimType, ElementDst>,
                  "BuiltinTensor element type must match LikeTensor element type");
    return MakeTensorLike<LayoutTagDst, ElementDst>(builtinTensor, likeTensor, PositionType{});
}

// 创建一个与另一个 Tensor 类似的 Tensor：
// 使用 layoutBase 的 shape/stride，但继承 likeTensor 的 originShape，从 LikeTensor::Element 推断 ElementDst。
template <class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType, class LayoutBase>
CATLASS_HOST_DEVICE constexpr auto MakeTensorLike(BuiltinTensor const& builtinTensor, LikeTensor const& likeTensor,
                                                  PositionType, LayoutBase const& layoutBase)
{
    using ElementDst = typename LikeTensor::Element;
    static_assert(std::is_same_v<typename BuiltinTensor::PrimType, ElementDst>,
                  "BuiltinTensor element type must match LikeTensor element type");
    return MakeTensorLike<LayoutTagDst, ElementDst>(builtinTensor, likeTensor, PositionType{}, layoutBase);
}

// 创建一个与另一个 Tensor 类似的 Tensor：
// 目标 layout 根据 LayoutTagDst 构造，从 LikeTensor::Element 推断 ElementDst，从 likeTensor 的 originShape
// 提取尺寸。(调用MakeLayout，可能会因分型布局合法要求对shape进行以分型为粒度的向上取整) 允许 BuiltinTensor 的元素类型与
// LikeTensor 的元素类型不同（例如 L0C 使用 ElementAccumulator 而不是 ElementC）。
template <class LayoutTagDst, class ElementDst, class BuiltinTensor, class LikeTensor, class PositionType>
CATLASS_HOST_DEVICE constexpr auto MakeTensorLike(BuiltinTensor const& builtinTensor, LikeTensor const& likeTensor,
                                                  PositionType)
{
    static_assert(LikeTensor::rank == 1 || LikeTensor::rank == 2,
                  "MakeTensorLike<LayoutTag, Element>(..., likeTensor) expects rank-1 or rank-2 likeTensor.");
    static_assert(std::is_same_v<typename BuiltinTensor::PrimType, ElementDst>,
                  "BuiltinTensor element type must match specified ElementDst type");
    // 根据目标布局格式（LayoutTagDst）和指定的元素类型构造 layout
    if constexpr (LikeTensor::rank == 1) {
        auto layoutNominal = MakeLayout<ElementDst, LayoutTagDst>(get<0>(likeTensor.layout().originShape()));
        using Coord0 = detail::MakeZeroTuple<decltype(layoutNominal)::rank>;
        return Tensor<BuiltinTensor, decltype(layoutNominal), Coord0, PositionType::value>(builtinTensor,
                                                                                           layoutNominal);
    } else {
        static_assert(LikeTensor::rank == 2,
                      "MakeTensorLike<LayoutTag, Element>(..., likeTensor) expects rank-1 or rank-2 likeTensor.");
        auto layoutNominal = MakeLayout<ElementDst, LayoutTagDst>(get<0>(likeTensor.layout().originShape()),
                                                                  get<1>(likeTensor.layout().originShape()));
        using Coord0 = detail::MakeZeroTuple<decltype(layoutNominal)::rank>;
        return Tensor<BuiltinTensor, decltype(layoutNominal), Coord0, PositionType::value>(builtinTensor,
                                                                                           layoutNominal);
    }
}

// 创建一个与另一个 Tensor 类似的 Tensor：
// 使用 layoutBase 的 shape/stride，但继承 likeTensor 的 originShape。允许 BuiltinTensor 的元素类型与 LikeTensor
// 的元素类型不同。
template <class LayoutTagDst, class ElementDst, class BuiltinTensor, class LikeTensor, class PositionType,
          class LayoutBase>
CATLASS_HOST_DEVICE constexpr auto MakeTensorLike(BuiltinTensor const& builtinTensor, LikeTensor const& likeTensor,
                                                  PositionType, LayoutBase const& layoutBase)
{
    static_assert(
        LikeTensor::rank == 1 || LikeTensor::rank == 2,
        "MakeTensorLike<LayoutTag, Element>(..., likeTensor, layoutBase) expects rank-1 or rank-2 likeTensor.");
    static_assert(std::is_same_v<typename BuiltinTensor::PrimType, ElementDst>,
                  "BuiltinTensor element type must match specified ElementDst type");

    auto layoutFixedStride = MakeLayout(layoutBase.shape(), layoutBase.stride(), likeTensor.originShape());
    using Coord0 = detail::MakeZeroTuple<decltype(layoutFixedStride)::rank>;
    return Tensor<BuiltinTensor, decltype(layoutFixedStride), Coord0, PositionType::value>(builtinTensor,
                                                                                           layoutFixedStride);
}

} // namespace tla

#endif // MATMUL_EMU_TLA_LAYOUT_HPP
