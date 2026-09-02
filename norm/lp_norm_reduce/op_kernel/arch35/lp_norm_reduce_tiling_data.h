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
 * \file lp_norm_reduce_tiling_data.h
 * \brief
 */
#ifndef OPS_LP_NORM_REDUCE_TILING_DATA_H_
#define OPS_LP_NORM_REDUCE_TILING_DATA_H_

#include "atvoss/reduce/reduce_tiling_data.h"

namespace optiling {
struct LpNormReduceTilingData {
    Ops::Base::ReduceOpTilingData reduceTiling;
    // 仅 TEMPLATE_P_OTHER(p >= 4) 使用；必须保持 GE Int 的完整 64 位值。
    int64_t p = 0;
};
} // namespace optiling

#endif // OPS_LP_NORM_REDUCE_TILING_DATA_H_
