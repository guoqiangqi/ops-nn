/* gemma_rms_norm_v2 — ACLNN L0 API 接口声明（底层实现：形状推导 + Kernel 调度）。 */
#ifndef OP_API_INC_LEVEL0_GEMMA_RMS_NORM_CUST_H_
#define OP_API_INC_LEVEL0_GEMMA_RMS_NORM_CUST_H_

#include <array>
#include "opdev/op_executor.h"

namespace l0op {

// L0 入口：返回 {y, rstd} 两个输出 tensor（rstd 恒 fp32）。
std::array<const aclTensor*, 2> GemmaRmsNormV2(
    const aclTensor* x, const aclTensor* gamma, float epsilon, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_GEMMA_RMS_NORM_CUST_H_
