/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef OP_API_ACLNN_MUON_BMM_SCALE_ADD_H_
#define OP_API_ACLNN_MUON_BMM_SCALE_ADD_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnMuonBmmScaleAddGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2,
                                                           const aclTensor* bias, float alpha, const aclScalar* beta,
                                                           aclTensor* y, uint64_t* workspaceSize,
                                                           aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnMuonBmmScaleAdd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_ACLNN_MUON_BMM_SCALE_ADD_H_
