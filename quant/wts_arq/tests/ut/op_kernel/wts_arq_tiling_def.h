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
 * \file wts_arq_tiling_def.h
 * \brief Tiling-def escape hatch for the kernel-UT (tikicpulib) compile of wts_arq.cpp.
 *
 * The kernel UT framework compiles the copied op_kernel/wts_arq.cpp with
 * `-include wts_arq_tiling_def.h` (cmake/ut.cmake: a per-op tiling_def.h
 * replaces the auto-generated tiling head, which requires a
 * REGISTER_TILING_DEFAULT marker this ASCENDC_TPL entry does not use).
 * The test instantiates WtsArqKernel<T, RANK> directly, so these macros only
 * need to make the entry TU parse: the template entry is never instantiated.
 */
#ifndef WTS_ARQ_TILING_DEF_H_
#define WTS_ARQ_TILING_DEF_H_

#include <cstdint>
#include <cstring>

template <typename T>
inline void WtsArqUtInitTilingData(uint8_t* tiling, T* constData)
{
    memcpy(constData, tiling, sizeof(T));
}

#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    WtsArqUtInitTilingData(tiling_arg, &tiling_data)
#endif

#ifndef REGISTER_NONE_TILING
#define REGISTER_NONE_TILING
#endif

#endif // WTS_ARQ_TILING_DEF_H_
