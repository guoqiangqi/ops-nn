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
 * \file tiling_key.h
 * \brief
 */

#pragma once

#include <cstdint>

namespace Ops {
namespace NN {
namespace Optiling {
constexpr uint64_t RecursiveSum() { return 0; }

template <typename T, typename... Args>
constexpr uint64_t RecursiveSum(T templateId, Args... templateIds)
{
    const int carryCoefficient = 10; //进位系数
    return static_cast<uint64_t>(templateId) + carryCoefficient * RecursiveSum(templateIds...);
}

// TilingKey 的生成规则：
// FlashAttentionScore/FlashAttentionScoreGrad 十进制位组装tiling key，包含以下关键参数，从低位到高位依次是：Ub0, Ub1,
// Block, DataType, Format, Sparse, 特化模板 Ub0、Ub1:
//     Ub0/Ub1表示UB核内切分的轴，各占一个十进制位；无切分时传入调用方枚举定义的无切分值。
//     Block表示UB用来分核的轴，占一个十进制位。
//     DataType表示输入输出数据类型的枚举值，占一个十进制位。
//     Format表示输入格式枚举值，占一个十进制位。
//     Sparse表示稀疏模式枚举值，占一个十进制位。
//     其余特化场景，定义自己的位域和值。
// usage: get tilingKey from inputed types
//     uint64_t tilingKey = GET_TILINGKEY(ub0, ub1, block, dataType, format, sparse);

constexpr uint64_t TILINGKEYOFFSET = uint64_t(10000000000000000000UL); // 10^19
template <typename... Args>
constexpr uint64_t GET_TILINGKEY(Args... templateIds)
{
    return TILINGKEYOFFSET + RecursiveSum(templateIds...);
}

// usage: get tilingKey from inputed types
//     uint64_t tilingKey = TILINGKEY(S2, S1, N2, FLOAT32, BSND, ALL)

#define TILINGKEY(ub2, ub1, block, dtype, layout, sparse)                                               \
    (GET_TILINGKEY(AxisEnum::ub2, AxisEnum::ub1, AxisEnum::block, DtypeEnum::dtype, LayoutEnum::layout, \
                   SparseEnum::sparse))

} // namespace Optiling
} // namespace NN
} // namespace Ops
