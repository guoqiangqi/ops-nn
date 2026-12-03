/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_GEMM_SYMM_H
#define OP_API_INC_GEMM_SYMM_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Unified symmetric-matrix multiply interface with two modes selected by
 * symmType:
 *
 * - symmType = "full" (default): output-symmetric mode
 *   Y = alpha * (A @ B) + beta * C. The caller guarantees that A @ B is
 *   symmetric; a is (..., m, k), b is (..., k, m), c is optional (..., m, m),
 *   y is (..., m, m). The full symmetric matrix is written to y; c is not
 *   overwritten. k == 0 skips the matmul and computes Y = beta * C.
 *
 * - symmType = "inplace": input-symmetric mode (cublas symm side="left")
 *   C_out = alpha * (A_sym @ B) + beta * C. a is the symmetric (..., m, m)
 *   matrix; only the fillMode triangle ("up"/"low", incl. the diagonal) is
 *   read and the mirrored triangle may hold arbitrary data. b and c/y are
 *   (..., m, n). Pass the same tensor for c and y to update C in place.
 *   side currently supports "left" only ("right" returns a param error).
 *
 * c may be null when beta is 0. In output-symmetric mode cubeMathType 4 keeps
 * the fp32 product through Fixpipe; other values cast it to fp16 or bf16 in
 * Fixpipe. cubeMathType is ignored in input-symmetric mode.
 */
ACLNN_API aclnnStatus aclnnGemmSymmGetWorkspaceSize(const aclTensor* a, const aclTensor* b, const aclTensor* c,
                                                    aclTensor* y, const aclScalar* alphaOptional,
                                                    const aclScalar* betaOptional, bool transposeA, bool transposeB,
                                                    const char* symmType, const char* fillMode, const char* side,
                                                    int8_t cubeMathType, uint64_t* workspaceSize,
                                                    aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnGemmSymm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
