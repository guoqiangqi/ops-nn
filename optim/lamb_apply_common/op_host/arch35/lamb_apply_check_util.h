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
 * \file lamb_apply_check_util.h
 * \brief lamb_apply_optimizer_assign / lamb_apply_weight_assign 复用的输入校验(dtype 一致性、ref 输出形状)。
 */
#ifndef OPS_OPTIM_LAMB_APPLY_COMMON_CHECK_UTIL_H
#define OPS_OPTIM_LAMB_APPLY_COMMON_CHECK_UTIL_H

#include <cstddef>
#include <string>
#include <vector>
#include "exe_graph/runtime/tiling_context.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "infershape_broadcast_util.h"
#include "log/log.h"

namespace optiling {

// 所有输入(1..inputNum-1)、输出(0..outputNum-1)的 dtype 必须与 input0 一致。
ge::graphStatus CheckLambApplyDtypeConsistency(gert::TilingContext* context, int32_t inputNum,
                                               const char* const inputNames[], int32_t outputNum,
                                               const char* const outputNames[]);

ge::graphStatus CheckLambApplyBroadcastIntoRef(gert::TilingContext* context, int32_t inputNum, int32_t refIdx,
                                               const char* refName);

} // namespace optiling

#endif // OPS_OPTIM_LAMB_APPLY_COMMON_CHECK_UTIL_H
