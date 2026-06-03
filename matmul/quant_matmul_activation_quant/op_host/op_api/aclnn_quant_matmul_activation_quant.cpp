/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * ACLNN接口实现：quant_matmul_activation_quant
 */

#include "aclnn_quant_matmul_activation_quant.h"
#include "quant_matmul_activation_quant_tiling.h"

namespace QuantMatmulActivationQuant {

aclnnStatus QuantMatmulActivationQuantGetWorkspaceSize(
    const aclTensor *x1,
    const aclTensor *x2,
    const aclTensor *x1Scale,
    const aclTensor *x2Scale,
    const aclTensor *bias,
    bool             transposeX1,
    bool             transposeX2,
    char            *activationType,
    int64_t          axis,
    char            *roundModeOptional,
    int64_t          scaleAlg,
    double           dstTypeMax,
    const aclTensor *yOut,
    const aclTensor *yScaleOut,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor)
{
    ACLNN_OP_ASSERT(x1 != nullptr, "x1 cannot be null");
    ACLNN_OP_ASSERT(x2 != nullptr, "x2 cannot be null");
    ACLNN_OP_ASSERT(yOut != nullptr, "yOut cannot be null");
    ACLNN_OP_ASSERT(yScaleOut != nullptr, "yScaleOut cannot be null");
    
    auto x1Shape = x1->viewShape;
    auto x2Shape = x2->viewShape;
    ACLNN_OP_ASSERT(x1Shape.dimNum >= 2, "x1 must be at least 2D tensor");
    ACLNN_OP_ASSERT(x2Shape.dimNum >= 2, "x2 must be at least 2D tensor");
    
    const int64_t M = transposeX1 ? x1Shape.dims[x1Shape.dimNum - 1] : x1Shape.dims[x1Shape.dimNum - 2];
    const int64_t K1 = transposeX1 ? x1Shape.dims[x1Shape.dimNum - 2] : x1Shape.dims[x1Shape.dimNum - 1];
    const int64_t K2 = transposeX2 ? x2Shape.dims[x2Shape.dimNum - 1] : x2Shape.dims[x2Shape.dimNum - 2];
    const int64_t N = transposeX2 ? x2Shape.dims[x2Shape.dimNum - 2] : x2Shape.dims[x2Shape.dimNum - 1];
    
    ACLNN_OP_ASSERT(K1 == K2, "K dimension must match between x1 and x2");
    
    ACLNN_OP_ASSERT(scaleAlg >= 0 && scaleAlg <= 2, 
                     "scaleAlg must be 0(OCP), 1(cuBLAS), or 2(custom FP4)");
    
    ACLNN_OP_ASSERT(dstTypeMax >= 6.0 && dstTypeMax <= 12.0,
                     "dstTypeMax must be in range [6.0, 12.0]");
    
    ACLNN_OP_ASSERT(strcmp(activationType, "gelu_tanh") == 0 || 
                     strcmp(activationType, "gelu_erf") == 0,
                     "activationType must be 'gelu_tanh' or 'gelu_erf'");
    
    QuantMatmulActivationQuantTiling tiling;
    tiling.CalcTiling(M, N, K1, axis, scaleAlg, transposeX1, transposeX2);
    
    *workspaceSize = tiling.GetWorkspaceSize();
    
    return ACLNN_SUCCESS;
}

aclnnStatus QuantMatmulActivationQuant(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
{
    QuantMatmulActivationQuantKernel<<<executor->blockDim, nullptr, stream>>>(
        executor->x1, executor->x2, executor->x1_scale, executor->x2_scale,
        executor->bias, executor->y, executor->y_scale, workspace, 
        executor->transposeX1, executor->transposeX2, executor->activationType,
        executor->axis, executor->scaleAlg, executor->dstTypeMax);
    
    return ACLNN_SUCCESS;
}

}