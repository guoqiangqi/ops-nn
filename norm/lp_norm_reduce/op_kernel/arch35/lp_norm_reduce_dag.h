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
 * \file lp_norm_reduce_dag.h
 * \brief lp_norm_reduce compute graph
 *
 * LpNormReduce 只做 Lp 范数的归约段, 不做最后的 1/p 次开方, 也不使用 epsilon。
 * 语义基线: canndev ops/built-in/tbe/impl/dynamic/lp_norm_reduce.py。
 */

#ifndef LP_NORM_REDUCE_DAG_H
#define LP_NORM_REDUCE_DAG_H

#include "atvoss/util/elems.h"
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"
#include "atvoss/reduce/reduce_operator.h"
#ifdef __CCE_AICORE__
#include "simt_api/asc_simt.h"
#endif

using namespace Ops::Base;

namespace LpNormReduce {
using namespace AscendC;

// TemplateNum: 进 TilingKey 的分支维度, 与 host 侧 lp_norm_reduce_tiling.cpp 一一对应
constexpr uint32_t TEMPLATE_P0 = 0;      // p == 0                      -> sum(x != 0)
constexpr uint32_t TEMPLATE_P1 = 1;      // p == 1                      -> sum(|x|)
constexpr uint32_t TEMPLATE_P2 = 2;      // p == 2                      -> sum(x * x)
constexpr uint32_t TEMPLATE_P3 = 3;      // p == 3                      -> sum(|x|^3)
constexpr uint32_t TEMPLATE_P_NINF = 4;  // p == INT32_MIN(-inf 哨兵)   -> min(|x|)
constexpr uint32_t TEMPLATE_P_INF = 5;   // p == INT32_MAX(+inf 哨兵)   -> max(|x|)
constexpr uint32_t TEMPLATE_P_OTHER = 6; // p >= 4                      -> sum(|x|^p)
constexpr uint32_t TEMPLATE_NUM_MAX = 6;

constexpr int CAST_MODE_NONE = 0;
constexpr int CAST_MODE_RINT = 1;
constexpr int COMPARE_MODE_EQ = 2;
constexpr int SEL_MODE_TENSOR_SCALAR = 1;

// Placeholder::Var 索引：仅 TEMPLATE_P_OTHER 使用，承载完整 int64 p。
constexpr int VAR_INDEX_P = 0;
constexpr uint32_t INTEGER_POWER_THREAD_NUM = 1024;

#ifdef __CCE_AICORE__
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(INTEGER_POWER_THREAD_NUM) inline void IntegerPowerSimtCompute(const __ubuf__ T* src,
                                                                                                  __ubuf__ T* dst,
                                                                                                  int64_t p,
                                                                                                  uint32_t count)
{
    for (uint32_t index = threadIdx.x; index < count; index += blockDim.x) {
        uint64_t exponent = static_cast<uint64_t>(p);
        T base = src[index];
        T result = static_cast<T>(1.0f);
        const T zero = static_cast<T>(0.0f);
        const T one = static_cast<T>(1.0f);
        const T positiveInfinity = static_cast<T>(ASCRT_INF_F);
        if (base == zero || base == one || base == positiveInfinity) {
            dst[index] = base;
            continue;
        }
        while (exponent != 0UL) {
            if ((exponent & 1UL) != 0UL) {
                result *= base;
                // abs(x) is non-negative. Once the result reaches zero or
                // positive infinity, the remaining positive powers cannot
                // change it.
                if (result == zero || result == positiveInfinity) {
                    break;
                }
            }
            exponent >>= 1U;
            if (exponent != 0UL) {
                base *= base;
                if (base == zero || base == positiveInfinity) {
                    result = base;
                    break;
                }
            }
        }
        dst[index] = result;
    }
}
#endif

template <typename T>
struct IntegerPower : public Vec::ElemwiseBinaryOP<T, T, int64_t> {
    __aicore__ inline IntegerPower(LocalTensor<T>& dst, const LocalTensor<T>& src, int64_t p, uint32_t count)
    {
#ifdef __CCE_AICORE__
        const __ubuf__ T* srcAddr = reinterpret_cast<const __ubuf__ T*>(src.GetPhyAddr());
        __ubuf__ T* dstAddr = reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr());
        asc_vf_call<IntegerPowerSimtCompute<T>>(dim3(INTEGER_POWER_THREAD_NUM), srcAddr, dstAddr, p, count);
#endif
    }
};

// p == 0: sum(x != 0), 非零元素个数。NaN != 0 成立, 计入个数; ±0.0 不计入
template <typename T, typename PromoteT, typename OutT>
struct LpNormReduceP0Dag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using ConstZero = MAKE_CONST(PromoteT, 0);
    using ConstOne = MAKE_CONST(PromoteT, 1);
    using OpMask = Bind<Vec::Compare<uint8_t, PromoteT, COMPARE_MODE_EQ>, Cast0, ConstZero>;
    using DupZero = Bind<Vec::Duplicate<PromoteT>, ConstZero>;
    // mask 为真(x == 0)取 0, 否则取 1
    using OpSel = Bind<Vec::Select<uint8_t, PromoteT, SEL_MODE_TENSOR_SCALAR>, OpMask, DupZero, ConstOne>;
    using ReduceOp0 = Bind<Vec::ReduceSumOp<PromoteT>, OpSel>;

    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;
    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// p == 1: sum(|x|)
template <typename T, typename PromoteT, typename OutT>
struct LpNormReduceP1Dag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Abs0 = Bind<Vec::Abs<PromoteT>, Cast0>;
    using ReduceOp0 = Bind<Vec::ReduceSumOp<PromoteT>, Abs0>;

    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;
    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// p == 2: sum(x * x)。|x|^2 恒等于 x^2, 因此省掉 Abs
template <typename T, typename PromoteT, typename OutT>
struct LpNormReduceP2Dag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Mul0 = Bind<Vec::Mul<PromoteT>, Cast0, Cast0>;
    using ReduceOp0 = Bind<Vec::ReduceSumOp<PromoteT>, Mul0>;

    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;
    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// p == 3: sum(|x|^3), 两次 Mul 精确连乘, 与 Ascend 910B 内置实现的逐次 vmul 口径一致
template <typename T, typename PromoteT, typename OutT>
struct LpNormReduceP3Dag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Abs0 = Bind<Vec::Abs<PromoteT>, Cast0>;
    using Mul0 = Bind<Vec::Mul<PromoteT>, Abs0, Abs0>;
    using Mul1 = Bind<Vec::Mul<PromoteT>, Mul0, Abs0>;
    using ReduceOp0 = Bind<Vec::ReduceSumOp<PromoteT>, Mul1>;

    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;
    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// p == INT32_MAX(+inf 哨兵): max(|x|)
template <typename T, typename PromoteT, typename OutT>
struct LpNormReducePInfDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Abs0 = Bind<Vec::Abs<PromoteT>, Cast0>;
    using ReduceOp0 = Bind<Vec::ReduceMaxOp<PromoteT>, Abs0>;

    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;
    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// p == INT32_MIN(-inf 哨兵): min(|x|)
template <typename T, typename PromoteT, typename OutT>
struct LpNormReducePNInfDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Abs0 = Bind<Vec::Abs<PromoteT>, Cast0>;
    using ReduceOp0 = Bind<Vec::ReduceMinOp<PromoteT>, Abs0>;

    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;
    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// p >= 4: sum(|x|^p)，p 以 int64 下发并由 SIMT 二进制快速幂执行。
template <typename T, typename PromoteT, typename OutT>
struct LpNormReducePOtherDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Abs0 = Bind<Vec::Abs<PromoteT>, Cast0>;
    using Pow0 = Bind<IntegerPower<PromoteT>, Abs0, Placeholder::Var<int64_t, VAR_INDEX_P>>;
    using ReduceOp0 = Bind<Vec::ReduceSumOp<PromoteT>, Pow0>;

    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;
    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace LpNormReduce

#endif // LP_NORM_REDUCE_DAG_H
