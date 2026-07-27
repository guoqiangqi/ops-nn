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
 * \file aclnn_normalize_bbox.h
 * \brief ACLNN L2 API (two-phase) for NormalizeBBox.
 *
 * y = boxes / [h, w, h, w] per batch (h = shapeHw[b,0], w = shapeHw[b,1], int32->float).
 * reversedBox switches boxes layout: false=(batch,num,4), true=(batch,4,num).
 */

#ifndef ACLNN_NORMALIZE_BBOX_H_
#define ACLNN_NORMALIZE_BBOX_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnNormalizeBBox first-phase interface: param check + workspace sizing + executor build.
 * @param [in] boxes: absolute box coords. dtype FLOAT/FLOAT16/BFLOAT16, format ND, rank 2-8.
 *             dim0=batch, coord=4 anchored at last dim (normal) / dim1 (reversed),
 *             middle dims flatten into num (frames per batch).
 * @param [in] shapeHw: per-batch image size, int32, format ND, rank 2, dim1 == 3 ([0]=h,[1]=w used).
 *             batch (dim0) must match boxes dim0.
 * @param [in] reversedBox: boxes layout switch (default false).
 * @param [in] y: normalized output. dtype/shape identical to boxes.
 * @param [out] workspaceSize: device workspace size to allocate.
 * @param [out] executor: op executor holding the compute flow.
 * @return aclnnStatus.
 */
ACLNN_API aclnnStatus aclnnNormalizeBBoxGetWorkspaceSize(const aclTensor* boxes, const aclTensor* shapeHw,
                                                         bool reversedBox, aclTensor* y, uint64_t* workspaceSize,
                                                         aclOpExecutor** executor);

/**
 * @brief aclnnNormalizeBBox second-phase interface: execute the computation.
 * @param [in] workspace: device workspace address.
 * @param [in] workspaceSize: device workspace size from the first phase.
 * @param [in] executor: op executor.
 * @param [in] stream: ACL stream.
 * @return aclnnStatus.
 */
ACLNN_API aclnnStatus aclnnNormalizeBBox(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_NORMALIZE_BBOX_H_
