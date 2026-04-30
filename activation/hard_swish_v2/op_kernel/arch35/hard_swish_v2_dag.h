/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef HARD_SWISH_V2_DAG_H
#define HARD_SWISH_V2_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/placeholder.h"
#include "atvoss/util/vec.h"

namespace HardSwishV2Op {
using namespace Ops::Base;

template <typename U, typename T = float>
struct GraphHardSwishV2 {
    using ConstThree = MAKE_CONST(T, static_cast<T>(3.0f));
    using ConstSix = MAKE_CONST(T, static_cast<T>(6.0f));
    using ConstZero = MAKE_CONST(T, static_cast<T>(0.0f));
    using ConstNegThree = MAKE_CONST(T, static_cast<T>(-3.0f));
    using ConstOneSix = MAKE_CONST(T, static_cast<T>(1.0f / 6.0f));

    using OpCopyIn0 = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCastIn0 = Bind<Vec::Cast<T, U, 0>, OpCopyIn0>;
    using OpAdd3 = Bind<Vec::Adds<T>, OpCastIn0, ConstThree>;
    using OpMin6 = Bind<Vec::Mins<T>, OpAdd3, ConstSix>;
    using OpClamp = Bind<Vec::Maxs<T>, OpMin6, ConstZero>;
    using OpClampInput = Bind<Vec::Maxs<T>, OpCastIn0, ConstNegThree>;
    using OpMul = Bind<Vec::Mul<T>, OpClampInput, OpClamp>;
    using OpScale = Bind<Vec::Muls<T>, OpMul, ConstOneSix>;
    using OpCastOut = Bind<Vec::Cast<U, T, 1>, OpScale>;
    using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpCastOut>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

template <>
struct GraphHardSwishV2<half, half> {
#ifdef __CCE_AICORE__
    using ConstThree = MAKE_CONST(half, static_cast<half>(3.0f));
    using ConstSix = MAKE_CONST(half, static_cast<half>(6.0f));
    using ConstZero = MAKE_CONST(half, static_cast<half>(0.0f));
    using ConstNegThree = MAKE_CONST(half, static_cast<half>(-3.0f));
    using ConstOneSix = MAKE_CONST(half, static_cast<half>(1.0f / 6.0f));
#else
    using ConstThree = MAKE_CONST(half, half{0x4200});
    using ConstSix = MAKE_CONST(half, half{0x4600});
    using ConstZero = MAKE_CONST(half, half{0x0000});
    using ConstNegThree = MAKE_CONST(half, half{0xC200});
    using ConstOneSix = MAKE_CONST(half, half{0x3155});
#endif // HARD_SWISH_V2_DAG_H

    using OpCopyIn0 = Bind<Vec::CopyIn<half>, Placeholder::In0<half>>;
    using OpAdd3 = Bind<Vec::Adds<half>, OpCopyIn0, ConstThree>;
    using OpMin6 = Bind<Vec::Mins<half>, OpAdd3, ConstSix>;
    using OpClamp = Bind<Vec::Maxs<half>, OpMin6, ConstZero>;
    using OpClampInput = Bind<Vec::Maxs<half>, OpCopyIn0, ConstNegThree>;
    using OpMul = Bind<Vec::Mul<half>, OpClampInput, OpClamp>;
    using OpScale = Bind<Vec::Muls<half>, OpMul, ConstOneSix>;
    using OpCopyOut = Bind<Vec::CopyOut<half>, Placeholder::Out0<half>, OpScale>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

template <>
struct GraphHardSwishV2<float, float> {
    using ConstThree = MAKE_CONST(float, 3.0f);
    using ConstSix = MAKE_CONST(float, 6.0f);
    using ConstZero = MAKE_CONST(float, 0.0f);
    using ConstNegThree = MAKE_CONST(float, -3.0f);
    using ConstOneSix = MAKE_CONST(float, 1.0f / 6.0f);

    using OpCopyIn0 = Bind<Vec::CopyIn<float>, Placeholder::In0<float>>;
    using OpAdd3 = Bind<Vec::Adds<float>, OpCopyIn0, ConstThree>;
    using OpMin6 = Bind<Vec::Mins<float>, OpAdd3, ConstSix>;
    using OpClamp = Bind<Vec::Maxs<float>, OpMin6, ConstZero>;
    using OpClampInput = Bind<Vec::Maxs<float>, OpCopyIn0, ConstNegThree>;
    using OpMul = Bind<Vec::Mul<float>, OpClampInput, OpClamp>;
    using OpScale = Bind<Vec::Muls<float>, OpMul, ConstOneSix>;
    using OpCopyOut = Bind<Vec::CopyOut<float>, Placeholder::Out0<float>, OpScale>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
} // namespace HardSwishV2Op

#endif // HARD_SWISH_DAG_H
