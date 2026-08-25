
/*
 * calution: this file was generated automaticlly donot change it.
*/

#ifndef ACLNN_APPLY_CAME_PART3_H_
#define ACLNN_APPLY_CAME_PART3_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* funtion: aclnnApplyCamePart3GetWorkspaceSize
 * parameters :
 * u : required
 * mIn : required
 * eps : required
 * beta1 : required
 * clipThreshold : required
 * sumSquareU : required
 * globalShapeOptional : optional
 * useFirstMoment : optional
 * mOutOut : required
 * sumUROut : required
 * sumUCOut : required
 * sumURcOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnApplyCamePart3GetWorkspaceSize(
    const aclTensor *u,
    const aclTensor *mIn,
    const aclTensor *eps,
    const aclTensor *beta1,
    const aclTensor *clipThreshold,
    const aclTensor *sumSquareU,
    const aclTensor *globalShapeOptional,
    bool useFirstMoment,
    const aclTensor *mOutOut,
    const aclTensor *sumUROut,
    const aclTensor *sumUCOut,
    const aclTensor *sumURcOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* funtion: aclnnApplyCamePart3
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnApplyCamePart3(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
