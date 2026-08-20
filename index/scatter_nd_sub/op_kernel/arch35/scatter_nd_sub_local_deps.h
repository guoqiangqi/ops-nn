/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_ND_SUB_LOCAL_DEPS_H_
#define SCATTER_ND_SUB_LOCAL_DEPS_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_atomic_functions.h"

namespace Ops::Base {
template <typename T>
inline T CeilDiv(T a, T b) { return (a + b - 1) / b; }

template <typename T>
inline T CeilAlign(T a, T b) { return CeilDiv(a, b) * b; }

template <typename T>
inline T FloorAlign(T a, T b) { return (a / b) * b; }

template <typename T>
inline T FloorDiv(T a, T b) { return a / b; }
}

#endif
