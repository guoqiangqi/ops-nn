#ifndef ACLNN_DEQUANTIZE_H_
#define ACLNN_DEQUANTIZE_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnDequantizeGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *minRange,
    const aclTensor *maxRange,
    const char *mode,
    aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnDequantize(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
