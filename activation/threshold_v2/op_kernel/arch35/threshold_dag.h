/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file threshold_dag.h
 * \brief
 */

#ifndef CANN_CUSTOM_OPS_THRESHOLD_DAG_H
#define CANN_CUSTOM_OPS_THRESHOLD_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace ThresholdOp {
using namespace Ops::Base;

constexpr int CAST_NONE = 0;
constexpr int CAST_RINT = 1;
constexpr int CMPMODE_NE = 5;
constexpr int CMPMODE_GT = 1;
constexpr int CMPMODE_EQ = 2;
constexpr int VSEL_TENSOR_TENSOR_MODE = 2;

template <typename U, typename T>
struct ToFloatScalar : public Vec::ElemwiseUnaryOP<U, T> {
    __aicore__ inline ToFloatScalar(U& dst, T& scalar, int count)
    {
#ifdef __CCE_AICORE__
        dst = ToFloat(scalar);
#endif
    }
};

template <typename T>
struct IsInf : public Vec::ElemwiseUnaryOP<uint8_t, T> {
    __aicore__ inline IsInf(LocalTensor<uint8_t>& dst, LocalTensor<T>& src, uint32_t count)
    {
#ifdef __CCE_AICORE__
        AscendC::CompareScalar(dst, src, INFINITY, static_cast<AscendC::CMPMODE>(CMPMODE_EQ), count);
#endif
    }
};

// 无符号类型：不需要 Abs，直接检测 +inf
template <typename T>
struct ThresholdDagUnsigned {
    using OpCopyInX = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using ThresholdScalarHolder = Placeholder::In1<T, Placeholder::ScalarAttr<1>>;
    using ValueScalarHolder = Placeholder::In2<T, Placeholder::ScalarAttr<1>>;

    using OpIsInf = Bind<IsInf<T>, OpCopyInX>;

    using OpCompareNaN = Bind<Vec::Compare<uint8_t, T, CMPMODE_NE>, OpCopyInX, OpCopyInX>;
    using OpCompare = Bind<Vec::Compare<uint8_t, T, CMPMODE_GT>, OpCopyInX, ThresholdScalarHolder>;
    using OpMaskOr = Bind<Vec::Or<uint8_t>, OpCompareNaN, OpCompare>;
    using OpMaskOrWithInf = Bind<Vec::Or<uint8_t>, OpMaskOr, OpIsInf>;
    using OpSelectResult = Bind<Vec::Select<uint8_t, T, VSEL_TENSOR_TENSOR_MODE>, OpMaskOrWithInf, OpCopyInX, ValueScalarHolder>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpSelectResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

template <typename T>
struct ThresholdDagUnsignedNoValue {
    using OpCopyInX = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using ThresholdScalarHolder = Placeholder::In1<T, Placeholder::ScalarAttr<1>>;

    using OpIsInf = Bind<IsInf<T>, OpCopyInX>;

    using OpCompareNaN = Bind<Vec::Compare<uint8_t, T, CMPMODE_NE>, OpCopyInX, OpCopyInX>;
    using OpCompare = Bind<Vec::Compare<uint8_t, T, CMPMODE_GT>, OpCopyInX, ThresholdScalarHolder>;
    using OpMaskOr = Bind<Vec::Or<uint8_t>, OpCompareNaN, OpCompare>;
    using OpMaskOrWithInf = Bind<Vec::Or<uint8_t>, OpMaskOr, OpIsInf>;
    using ConstValueZero = MAKE_CONST(T, 0);
    using OpSelectResult = Bind<Vec::Select<uint8_t, T, VSEL_TENSOR_TENSOR_MODE>, OpMaskOrWithInf, OpCopyInX, ConstValueZero>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpSelectResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// 有符号类型：需要 Abs 把 -inf 变成 +inf
template <typename T>
struct ThresholdDagSigned {
    using OpCopyInX = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using ThresholdScalarHolder = Placeholder::In1<T, Placeholder::ScalarAttr<1>>;
    using ValueScalarHolder = Placeholder::In2<T, Placeholder::ScalarAttr<1>>;

    using OpAbsX = Bind<Vec::Abs<T>, OpCopyInX>;
    using OpIsInf = Bind<IsInf<T>, OpAbsX>;

    using OpCompareNaN = Bind<Vec::Compare<uint8_t, T, CMPMODE_NE>, OpCopyInX, OpCopyInX>;
    using OpCompare = Bind<Vec::Compare<uint8_t, T, CMPMODE_GT>, OpCopyInX, ThresholdScalarHolder>;
    using OpMaskOr = Bind<Vec::Or<uint8_t>, OpCompareNaN, OpCompare>;
    using OpMaskOrWithInf = Bind<Vec::Or<uint8_t>, OpMaskOr, OpIsInf>;
    using OpSelectResult = Bind<Vec::Select<uint8_t, T, VSEL_TENSOR_TENSOR_MODE>, OpMaskOrWithInf, OpCopyInX, ValueScalarHolder>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpSelectResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

template <typename T>
struct ThresholdDagSignedNoValue {
    using OpCopyInX = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using ThresholdScalarHolder = Placeholder::In1<T, Placeholder::ScalarAttr<1>>;

    using OpAbsX = Bind<Vec::Abs<T>, OpCopyInX>;
    using OpIsInf = Bind<IsInf<T>, OpAbsX>;

    using OpCompareNaN = Bind<Vec::Compare<uint8_t, T, CMPMODE_NE>, OpCopyInX, OpCopyInX>;
    using OpCompare = Bind<Vec::Compare<uint8_t, T, CMPMODE_GT>, OpCopyInX, ThresholdScalarHolder>;
    using OpMaskOr = Bind<Vec::Or<uint8_t>, OpCompareNaN, OpCompare>;
    using OpMaskOrWithInf = Bind<Vec::Or<uint8_t>, OpMaskOr, OpIsInf>;
    using ConstValueZero = MAKE_CONST(T, 0);
    using OpSelectResult = Bind<Vec::Select<uint8_t, T, VSEL_TENSOR_TENSOR_MODE>, OpMaskOrWithInf, OpCopyInX, ConstValueZero>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpSelectResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

template <typename T, typename U>
struct ThresholdCastDag {
    using OpCopyInX = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using ThresholdScalarHolder = Placeholder::In1<T, Placeholder::ScalarAttr<1>>;
    using ValueScalarHolder = Placeholder::In2<T, Placeholder::ScalarAttr<1>>;

    using OpCopyInXCast = Bind<Vec::Cast<U, T, CAST_NONE>, OpCopyInX>;
    using ThresholdScalarHolderCast = Bind<ToFloatScalar<U, T>, ThresholdScalarHolder>;
    using ValueScalarHolderCast = Bind<ToFloatScalar<U, T>, ValueScalarHolder>;

    using OpAbsXCast = Bind<Vec::Abs<U>, OpCopyInXCast>;
    using OpIsInf = Bind<IsInf<U>, OpAbsXCast>;

    using OpCompareNaN = Bind<Vec::Compare<uint8_t, U, CMPMODE_NE>, OpCopyInXCast, OpCopyInXCast>;
    using OpCompare = Bind<Vec::Compare<uint8_t, U, CMPMODE_GT>, OpCopyInXCast, ThresholdScalarHolderCast>;
    using OpMaskOr = Bind<Vec::Or<uint8_t>, OpCompareNaN, OpCompare>;
    using OpMaskOrWithInf = Bind<Vec::Or<uint8_t>, OpMaskOr, OpIsInf>;
    using OpSelect = Bind<Vec::Select<uint8_t, U, VSEL_TENSOR_TENSOR_MODE>, OpMaskOrWithInf, OpCopyInXCast, ValueScalarHolderCast>;
    using OpSelectResult = Bind<Vec::Cast<T, U, CAST_RINT>, OpSelect>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpSelectResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

template <typename T, typename U>
struct ThresholdCastDagNoValue {
    using OpCopyInX = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using ThresholdScalarHolder = Placeholder::In1<T, Placeholder::ScalarAttr<1>>;

    using OpCopyInXCast = Bind<Vec::Cast<U, T, CAST_NONE>, OpCopyInX>;
    using ThresholdScalarHolderCast = Bind<ToFloatScalar<U, T>, ThresholdScalarHolder>;

    using OpAbsXCast = Bind<Vec::Abs<U>, OpCopyInXCast>;
    using OpIsInf = Bind<IsInf<U>, OpAbsXCast>;

    using OpCompareNaN = Bind<Vec::Compare<uint8_t, U, CMPMODE_NE>, OpCopyInXCast, OpCopyInXCast>;
    using OpCompare = Bind<Vec::Compare<uint8_t, U, CMPMODE_GT>, OpCopyInXCast, ThresholdScalarHolderCast>;
    using OpMaskOr = Bind<Vec::Or<uint8_t>, OpCompareNaN, OpCompare>;
    using OpMaskOrWithInf = Bind<Vec::Or<uint8_t>, OpMaskOr, OpIsInf>;
    using ConstValueZero = MAKE_CONST(U, 0);
    using OpSelect = Bind<Vec::Select<uint8_t, U, VSEL_TENSOR_TENSOR_MODE>, OpMaskOrWithInf, OpCopyInXCast, ConstValueZero>;
    using OpSelectResult = Bind<Vec::Cast<T, U, CAST_RINT>, OpSelect>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpSelectResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
}

#endif // CANN_CUSTOM_OPS_THRESHOLD_DAG_H