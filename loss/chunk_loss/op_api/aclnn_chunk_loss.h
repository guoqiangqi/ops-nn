#ifndef OP_API_INC_CHUNK_LOSS_H_
#define OP_API_INC_CHUNK_LOSS_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnChunkLossGetWorkspaceSize(const aclTensor* hidden, const aclTensor* weight,
    const aclTensor* labels, double alpha, int64_t ignoreIndex, aclTensor* loss, aclTensor* maxOut, aclTensor* sumOut,
    aclTensor* dH, uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnChunkLoss(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
