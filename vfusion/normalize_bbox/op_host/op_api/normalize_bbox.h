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
 * \file normalize_bbox.h
 * \brief ACLNN L0 API declaration for NormalizeBBox.
 *
 * L0 responsibility: output tensor allocation (y shape/dtype == boxes) + AiCore kernel launch.
 * L2 (aclnn_normalize_bbox.*) handles param check / Contiguous / ViewCopy.
 */

#ifndef OP_API_INC_LEVEL0_NORMALIZE_BBOX_H_
#define OP_API_INC_LEVEL0_NORMALIZE_BBOX_H_

#include "opdev/op_executor.h"

namespace l0op {
// boxes: (batch,num,4) or (batch,4,num); shapeHw: (batch,3) int32; reversedBox: layout switch.
// Returns y with shape/dtype identical to boxes (InferShape rule y = boxes).
const aclTensor* NormalizeBBox(const aclTensor* boxes, const aclTensor* shapeHw, bool reversedBox,
                               aclOpExecutor* executor);
} // namespace l0op

#endif // OP_API_INC_LEVEL0_NORMALIZE_BBOX_H_
