/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify
 * it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adam_apply_one_with_decay_entry.h
 * \brief AdamApplyOneWithDecay kernel entry declaration
 *
 * Usage:
 * - For UT: include this file to get function declaration, link with kernel object
 * - For package: include this file to get function declaration
 */

#ifndef ADAM_APPLY_ONE_WITH_DECAY_ENTRY_H
#define ADAM_APPLY_ONE_WITH_DECAY_ENTRY_H

#include "adam_apply_one_with_decay_tiling_data.h"

// Function declaration only
extern "C" __global__ __aicore__ void adam_apply_one_with_decay(GM_ADDR input0, GM_ADDR input1, GM_ADDR input2, GM_ADDR input3,
    GM_ADDR input4, GM_ADDR mul0_x, GM_ADDR mul1_x, GM_ADDR mul2_x,
    GM_ADDR mul3_x, GM_ADDR mul4_x, GM_ADDR add2_y,
    GM_ADDR output0, GM_ADDR output1, GM_ADDR output2,
    GM_ADDR workspace, GM_ADDR tiling);

#endif // ADAM_APPLY_ONE_WITH_DECAY_ENTRY_H
