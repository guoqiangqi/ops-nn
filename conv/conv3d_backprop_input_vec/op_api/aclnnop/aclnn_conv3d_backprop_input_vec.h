#ifndef ACLNN_CONV3D_BACKPROP_INPUT_VEC_H_
#define ACLNN_CONV3D_BACKPROP_INPUT_VEC_H_

#include "acl/acl.h"
#include "aclnnop/aclnn_conv3d_backprop_input_vec.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnConv3dBackpropInputVecGetWorkspaceSize(
    const aclTensor *inputSize,
    const aclTensor *filter,
    const aclTensor *outBackprop,
    const aclIntArray *strides,
    const aclIntArray *pads,
    const aclIntArray *dilations,
    int64_t groups,
    const char *dataFormat,
    aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnConv3dBackpropInputVec(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ACLNN_CONV3D_BACKPROP_INPUT_VEC_H_
