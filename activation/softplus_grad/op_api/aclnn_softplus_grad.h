/*
 * SoftplusGrad ACLNN API
 * Formula: backprops = gradients * sigmoid(features)
 */

#ifndef ACLNN_SOFTPLUS_GRAD_H_
#define ACLNN_SOFTPLUS_GRAD_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* funtion: aclnnSoftplusGradGetWorkspaceSize
 * parameters :
 * gradients : required
 * features : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnSoftplusGradGetWorkspaceSize(
    const aclTensor *gradients,
    const aclTensor *features,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* funtion: aclnnSoftplusGrad
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnSoftplusGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif