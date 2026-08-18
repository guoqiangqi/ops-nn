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
 * \file foreach_maximum_list_regbase.h
 * \brief RegBase kernel for ForeachMaximumList on Ascend950.
 */

#ifndef FOREACH_MAXIMUM_LIST_REGBASE_H
#define FOREACH_MAXIMUM_LIST_REGBASE_H

#include "../../foreach_utils/arch35/flat/foreach_regbase_binary.h"

namespace ForeachMaximumList {
using namespace AscendC;

template <typename T, typename Tiling>
class ForeachMaximumListRegbase : public ForeachRegbaseBinary<T, Tiling, ForeachMaximumListRegbase<T, Tiling>> {
public:
    using Self = ForeachMaximumListRegbase<T, Tiling>;
    using Base = ForeachRegbaseBinary<T, Tiling, Self>;
    using Base::Process;

    __aicore__ inline ForeachMaximumListRegbase() : Base(*this) {}

    __aicore__ inline void Compute(LocalTensor<T> lhs, LocalTensor<T> rhs, LocalTensor<T> output, int64_t dataCount)
    {
        Max(output, lhs, rhs, dataCount);
    }
};
} // namespace ForeachMaximumList

#endif // FOREACH_MAXIMUM_LIST_REGBASE_H
