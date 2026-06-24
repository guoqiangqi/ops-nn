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
 * \file reduce_log_sum_tiling_key.h
 * \brief ReduceLogSum tiling key 模板参数声明
 *
 * 3 个独立 tilingkey：
 *   - REDUCE_LOG_SUM_NORMAL_TAILR: normal 模板, isTailR=1 (AR/ARAR/...)
 *   - REDUCE_LOG_SUM_NORMAL_TAILA: normal 模板, isTailR=0 (ARA/ARARA/...)
 *   - REDUCE_LOG_SUM_EMPTY_TAILA:  empty 模板, isTailR=0 (placeholder)
 *
 * dtype 走 DTYPE_X 编译期实例化，不进 tilingkey。
 * 最终 binary 实例数: 3 (dtype) × 3 (tilingkey) = 9 份。
 */

#ifndef REDUCE_LOG_SUM_TILING_KEY_H
#define REDUCE_LOG_SUM_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// ─── Normal template, isTailR=1 (even axisNum: AR/ARAR/ARARAR/ARARARAR) ───
ASCENDC_TPL_ARGS_DECL(ReduceLogSumNormalTailR, ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1));
ASCENDC_TPL_SEL(ReduceLogSumNormalTailR, ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isTailR, 1)));

// ─── Normal template, isTailR=0 (odd axisNum: ARA/ARARA/ARARARA/ARARARARA) ───
ASCENDC_TPL_ARGS_DECL(ReduceLogSumNormalTailA, ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1));
ASCENDC_TPL_SEL(ReduceLogSumNormalTailA, ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isTailR, 0)));

// ─── Empty tensor template, isTailR=0 (placeholder, kernel reads usedCoreNum) ───
ASCENDC_TPL_ARGS_DECL(ReduceLogSumEmptyTailA, ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1));
ASCENDC_TPL_SEL(ReduceLogSumEmptyTailA, ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isTailR, 0)));

#endif // REDUCE_LOG_SUM_TILING_KEY_H
