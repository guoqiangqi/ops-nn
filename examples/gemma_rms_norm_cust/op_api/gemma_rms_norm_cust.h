/*
 * gemma_rms_norm_cust.h
 *
 * Phase 6 — L0 API 内部接口
 */
#ifndef OP_API_INC_LEVEL0_GEMMA_RMS_NORM_CUST_H_
#define OP_API_INC_LEVEL0_GEMMA_RMS_NORM_CUST_H_

#include "opdev/op_executor.h"

namespace l0op {

std::tuple<const aclTensor*, const aclTensor*> GemmaRmsNormCust(
    const aclTensor* x,
    const aclTensor* gamma,
    float            epsilon,
    aclOpExecutor*   executor);

}  // namespace l0op

#endif  // OP_API_INC_LEVEL0_GEMMA_RMS_NORM_CUST_H_
