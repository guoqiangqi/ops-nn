#include "aclnn_mhc_sinkhorn.h"
#include "mhc_sinkhorn.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnMhcSinkhornGetWorkspaceSize(
    const aclTensor* x, int64_t outFlag, float eps, int64_t numIters, aclTensor* output, aclTensor* normOut,
    aclTensor* sumOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMhcSinkhorn, DFX_IN(x, outFlag, eps, numIters), DFX_OUT(output, normOut, sumOut));
}

aclnnMhcSinkhorn(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMhcSinkhorn);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif