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
 * \file foreach_sub_list_regbase.h
 * \brief RegBase kernel for ForeachSubList on Ascend950.
 */

#ifndef FOREACH_SUB_LIST_REGBASE_H
#define FOREACH_SUB_LIST_REGBASE_H

#include "../../foreach_utils/arch35/flat/foreach_binary_alpha_cast_inplace.h"

namespace ForeachSubList {
using namespace AscendC;

template <typename T, typename ScalarT, typename Tiling>
class ForeachSubListRegbase
    : public ForeachBinaryAlphaCastInplaceRegbase<T, ScalarT, Tiling, ForeachSubListRegbase<T, ScalarT, Tiling>> {
public:
    using Self = ForeachSubListRegbase<T, ScalarT, Tiling>;
    using Base = ForeachBinaryAlphaCastInplaceRegbase<T, ScalarT, Tiling, Self>;
    using Base::Process;

    static constexpr bool USE_FP16_AXPY = false;

    template <typename U>
    __aicore__ inline void ApplyBinaryOp(LocalTensor<U> dst, LocalTensor<U> lhs, LocalTensor<U> rhs, int64_t dataCount)
    {
        Sub(dst, lhs, rhs, dataCount);
    }
};
} // namespace ForeachSubList

#endif // FOREACH_SUB_LIST_REGBASE_H
