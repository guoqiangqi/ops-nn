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
 * \file batch_mat_mul_v4.cpp
 * \brief Reuse BatchMatMulV3 arch35 kernel; rename entry to batch_mat_mul_v4.
 * Include path targets staged ascendc layout: tbe/ascendc/<op>/arch35/...
 */
#define batch_mat_mul_v3 batch_mat_mul_v4
#include "../../batch_mat_mul_v3/arch35/batch_mat_mul_v3.cpp"
