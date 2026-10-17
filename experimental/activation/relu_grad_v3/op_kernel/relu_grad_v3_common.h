/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RELU_GRAD_V3_COMMON_H
#define RELU_GRAD_V3_COMMON_H

namespace NsReluGradV3 {

// Single source of the queue buffer count shared by the normal and broadcast
// kernels. Both the TQue depth template argument and the InitBuffer allocation
// count must reference this constant so they can never diverge.
constexpr int32_t RELU_GRAD_V3_BUFFER_NUM = 2;

} // namespace NsReluGradV3

#endif // RELU_GRAD_V3_COMMON_H
