/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __MLP_MATMUL_SPLITK_TILING_H__
#define __MLP_MATMUL_SPLITK_TILING_H__

#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"

namespace optiling {

#define OP_TILING_CHECK(cond, log_func, expr) \
    do {                                      \
        if (cond) {                           \
            log_func;                         \
            expr;                             \
        }                                     \
    } while (0)

template <typename T>
inline T MathCeil(T num1, T num2)
{
    if (num2 == 0) {
        return num1;
    }
    return (num1 + num2 - 1) / num2;
}

template <typename T>
inline T AlignUp(T num1, T num2)
{
    return MathCeil(num1, num2) * num2;
}

ge::graphStatus MatmulSplitkTilingFunc(gert::TilingContext* context);

BEGIN_TILING_DATA_DEF(MlpMatmulSplitkTilingData)
TILING_DATA_FIELD_DEF(uint32_t, blockM);
TILING_DATA_FIELD_DEF(uint32_t, blockN);
TILING_DATA_FIELD_DEF(uint32_t, blockK);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MlpMatmulSplitk, MlpMatmulSplitkTilingData)

} // namespace optiling

#endif
