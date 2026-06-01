/*
 * aclnn_gemma_rms_norm_cust.h
 *
 * Phase 6 — aclnn L2 接口（两段式）
 *
 *   - aclnnGemmaRmsNormCustGetWorkspaceSize: 计算 workspace 大小并准备 executor
 *   - aclnnGemmaRmsNormCust:                 执行 kernel
 *
 * 与 docs/aclnnGemmaRmsNormCust.md §3 函数原型一致。
 */
#ifndef OP_API_INC_LEVEL2_ACLNN_GEMMA_RMS_NORM_CUST_H_
#define OP_API_INC_LEVEL2_ACLNN_GEMMA_RMS_NORM_CUST_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnGemmaRmsNormCust 第一段接口：计算 workspace 大小。
 *
 * y_i = x_i * (1 + gamma_i) / sqrt(mean(x^2) + epsilon)
 *
 * @param [in]  x        : npu device 侧 aclTensor，dtype FP32/FP16/BF16，format ND
 * @param [in]  gamma    : npu device 侧 aclTensor，dtype 同 x，shape = x.shape[n:]
 * @param [in]  epsilon  : double，归一化数值稳定项
 * @param [out] yOut     : npu device 侧 aclTensor，dtype 同 x，shape 同 x
 * @param [out] rstdOut  : npu device 侧 aclTensor，dtype FP32，shape = x.shape[:n]
 * @param [out] workspaceSize : 返回 workspace 字节数
 * @param [out] executor : 返回 op 执行器
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnGemmaRmsNormCustGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* gamma,
    double           epsilon,
    aclTensor*       yOut,
    aclTensor*       rstdOut,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor);

/**
 * @brief aclnnGemmaRmsNormCust 第二段接口：执行计算。
 */
ACLNN_API aclnnStatus aclnnGemmaRmsNormCust(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_LEVEL2_ACLNN_GEMMA_RMS_NORM_CUST_H_
