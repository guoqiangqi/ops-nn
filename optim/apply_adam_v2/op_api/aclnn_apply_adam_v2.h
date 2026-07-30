/**
 * @file aclnn_apply_adam_v2.h
 * @brief ACLNN L2 API declaration for ApplyAdamV2
 *
 * Two-stage ACLNN interface:
 * - aclnnApplyAdamV2GetWorkspaceSize: compute workspace size, create executor
 * - aclnnApplyAdamV2: execute computation
 */
#ifndef ACLNN_APPLY_ADAM_V2_H_
#define ACLNN_APPLY_ADAM_V2_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute workspace size for ApplyAdamV2
 * @param var [in] model weights tensor
 * @param m [in] first moment tensor
 * @param v [in] second moment tensor
 * @param lr [in] learning rate scalar tensor
 * @param beta1 [in] beta1 decay rate scalar tensor
 * @param beta2 [in] beta2 decay rate scalar tensor
 * @param epsilon [in] numerical stability constant scalar tensor
 * @param grad [in] gradient tensor
 * @param maxGradNorm [in] gradient clipping threshold (optional, can be nullptr)
 * @param globalGradNorm [in] global gradient norm scalar tensor
 * @param weightDecay [in] weight decay coefficient scalar tensor
 * @param stepSize [in] step size scaling factor (optional, can be nullptr)
 * @param adamMode [in] computation mode: "adam" or "mbart_adam"
 * @param varOut [out] updated weights (supports inplace)
 * @param mOut [out] updated first moment (supports inplace)
 * @param vOut [out] updated second moment (supports inplace)
 * @param workspaceSize [out] required workspace size
 * @param executor [out] executor handle
 * @return aclnnStatus status code
 */
ACLNN_API aclnnStatus aclnnApplyAdamV2GetWorkspaceSize(
    const aclTensor *var,
    const aclTensor *m,
    const aclTensor *v,
    const aclTensor *lr,
    const aclTensor *beta1,
    const aclTensor *beta2,
    const aclTensor *epsilon,
    const aclTensor *grad,
    const aclTensor *maxGradNorm,
    const aclTensor *globalGradNorm,
    const aclTensor *weightDecay,
    const aclTensor *stepSize,
    const char *adamMode,
    aclTensor *varOut,
    aclTensor *mOut,
    aclTensor *vOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief Execute ApplyAdamV2 computation
 * @param workspace [in] workspace memory address
 * @param workspaceSize [in] workspace size
 * @param executor [in] executor handle
 * @param stream [in] ACL stream
 * @return aclnnStatus status code
 */
ACLNN_API aclnnStatus aclnnApplyAdamV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_APPLY_ADAM_V2_H_
