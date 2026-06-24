/* gemma_rms_norm_v2 — ACLNN L2 API 接口声明（两段式）。
 *
 *   y_i  = (1/Rms(x)) · x_i · (1 + gamma_i),  Rms(x) = sqrt(mean_norm(x²) + epsilon),  rstd = 1/Rms(x)
 *
 * 两段式：
 *   - aclnnGemmaRmsNormV2GetWorkspaceSize: 计算 workspace，创建执行器
 *   - aclnnGemmaRmsNormV2:                 执行计算
 *
 * 输入 x/gamma（fp16/bf16/fp32 同源）；输出 y（同 x dtype，保形）/ rstd（恒 fp32，消减）；attr epsilon。
 */
#ifndef ACLNN_GEMMA_RMS_NORM_CUST_H_
#define ACLNN_GEMMA_RMS_NORM_CUST_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ⚠ epsilon 形参类型 = double（与 aclnn 框架对 Float attr 自动生成的 L2 ABI 一致；
 *    op_api/include 生成头同为 double。外部调用方在 xmm0 按 64-bit double 传参，
 *    L2 内部 static_cast<float> 下传 L0/kernel。此前误用 float 致 ABI 失真→epsilon 垃圾→零行 NaN，已修。） */
ACLNN_API aclnnStatus aclnnGemmaRmsNormV2GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* gamma,
    double epsilon,
    const aclTensor* y,
    const aclTensor* rstd,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnGemmaRmsNormV2(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_GEMMA_RMS_NORM_CUST_H_
