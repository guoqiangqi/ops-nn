#ifndef ACLNN_QUANT_MAX_H_
#define ACLNN_QUANT_MAX_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnQuantMaxGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *scale,
    int64_t dstType,
    char *roundMode,
    const aclTensor *y,
    const aclTensor *amax,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnQuantMax(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_QUANT_MAX_H_
