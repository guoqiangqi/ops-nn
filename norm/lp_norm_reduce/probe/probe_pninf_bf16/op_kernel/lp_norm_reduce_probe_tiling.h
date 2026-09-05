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
 * \file lp_norm_reduce_probe_tiling.h
 * \brief lp_norm_reduce probe tiling struct（P_NINF × bfloat16 穿刺）
 *
 * 照 DESIGN.md §3.3：tiling data = { ReduceOpTilingData reduceTiling; float p; }
 * （相对 lp_norm_v2 删去 recp 与 epsilon 字段——不开根、不夹 epsilon，Design Contract 约束）。
 * host 与 kernel 共用同一结构定义，保证 GM 布局一致。
 * 复用自 probe_p2_fp32_fullaxis（dtype 无关，原样沿用）。
 */

#ifndef LP_NORM_REDUCE_PROBE_TILING_H
#define LP_NORM_REDUCE_PROBE_TILING_H

#include "atvoss/reduce/reduce_tiling_data.h"

namespace optiling {
struct LpNormReduceProbeTilingData {
    Ops::Base::ReduceOpTilingData reduceTiling; // atvoss reduce 框架统一归约 tiling
    float p = 0.0f;                             // Power 指数（仅 P_OTHER 消费；P_NINF 不消费）
};
} // namespace optiling

#endif // LP_NORM_REDUCE_PROBE_TILING_H
