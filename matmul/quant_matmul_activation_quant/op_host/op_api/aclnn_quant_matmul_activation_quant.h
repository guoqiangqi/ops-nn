/**
 * ACLNN接口头文件：quant_matmul_activation_quant
 */

#pragma once

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"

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
    aclOpExecutor   **executor);

aclnnStatus QuantMatmulActivationQuant(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);

}