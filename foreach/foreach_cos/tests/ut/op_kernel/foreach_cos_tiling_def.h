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
 * \file foreach_cos_tiling_def.h
 * \brief tiling def helper for CPU UT
 *        Reuses foreach_abs_tiling_def.h for AscendC kernel path,
 *        includes op_kernel/arch35/... for SIMT kernel path.
 */

#ifndef FOREACH_COS_TILING_DEF_H
#define FOREACH_COS_TILING_DEF_H

#include <cstdint>
#include <cstring>
#define __CCE_UT_TEST__

/* AscendC kernel support: ForeachCommonTilingData + GET_TILING_DATA */
#include "../../../../foreach_abs/tests/ut/op_kernel/foreach_abs_tiling_def.h"

/* SIMT kernel support: ForeachCosTilingData from op_kernel header */
#include "../../../op_kernel/arch35/foreach_cos_tiling_data.h"

/* ========== Macros for SIMT kernel ========== */
inline void IForeachCosTilingDataCopy(uint8_t* tiling, void* dst, size_t sz) { memcpy(dst, tiling, sz); }

#define GET_TILING_DATA_WITH_STRUCT(S, t, p)                   \
    S t;                                                       \
    IForeachCosTilingDataCopy(p, &t, sizeof(S))

#endif // FOREACH_COS_TILING_DEF_H
