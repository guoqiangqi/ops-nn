/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#if defined(FUSED_BATCH_MAT_MUL_KERNEL)
#define FMM_DECLARE_TEMPLATES(...) ASCENDC_TPL_ARGS_DECL(FusedBatchMatMul, __VA_ARGS__)
#define FMM_SELECT_BMM
#else
#define FMM_DECLARE_TEMPLATES(...) ASCENDC_TPL_ARGS_DECL(FusedMatMul, __VA_ARGS__)
#define FMM_SELECT_MM
#if !defined(__NPU_ARCH__)
// The shared host key encoder validates the selections for both operators.
#define FMM_SELECT_BMM
#endif
#endif
