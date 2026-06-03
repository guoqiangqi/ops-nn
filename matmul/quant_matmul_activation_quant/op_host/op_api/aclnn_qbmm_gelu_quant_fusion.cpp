/**
 * ACLNN接口：qbmm_gelu_quant_fusion
 */

#include "aclnn_qbmm_gelu_quant_fusion.h"
#include "qbmm_gelu_quant_fusion_tiling.h"

namespace QbmmGeluQuantFusion {

aclnnStatus aclnnQbmmGeluQuantFusionGetWorkspaceSize(
    aclTensor* x1,
    aclTensor* x2,
    aclTensor* x1_scale,
    aclTensor* x2_scale,
    int64_t blockSize,
    aclTensor* y,
    aclTensor* y_scale,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    ACLNN_OP_ASSERT(x1 != nullptr, "x1 cannot be null");
    ACLNN_OP_ASSERT(x2 != nullptr, "x2 cannot be null");
    ACLNN_OP_ASSERT(x1_scale != nullptr, "x1_scale cannot be null");
    ACLNN_OP_ASSERT(x2_scale != nullptr, "x2_scale cannot be null");
    ACLNN_OP_ASSERT(y != nullptr, "y cannot be null");
    ACLNN_OP_ASSERT(y_scale != nullptr, "y_scale cannot be null");
    
    auto x1Shape = x1->viewShape;
    auto x2Shape = x2->viewShape;
    ACLNN_OP_ASSERT(x1Shape.dimNum == 2, "x1 must be 2D tensor");
    ACLNN_OP_ASSERT(x2Shape.dimNum == 2, "x2 must be 2D tensor");
    ACLNN_OP_ASSERT(x1Shape.dims[1] == x2Shape.dims[0], "K dimension must match");
    
    const int64_t M = x1Shape.dims[0];
    const int64_t K = x1Shape.dims[1];
    const int64_t N = x2Shape.dims[1];
    
    QbmmGeluQuantFusionTiling tiling;
    tiling.CalcTiling(M, N, K, blockSize);
    
    *workspaceSize = tiling.GetWorkspaceSize();
    
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnQbmmGeluQuantFusion(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    QbmmGeluQuantFusionKernel<<<executor->blockDim, nullptr, stream>>>(
        executor->x1, executor->x2, executor->x1_scale, executor->x2_scale,
        executor->y, executor->y_scale, workspace, executor->tilingData);
    
    return ACLNN_SUCCESS;
}

}