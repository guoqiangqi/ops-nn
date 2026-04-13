#ifndef OP_API_INC_LEVEL0_QUANT_MAX_H_
#define OP_API_INC_LEVEL0_QUANT_MAX_H_

#include "opdev/op_executor.h"

namespace l0op {

const aclTensor* QuantMax(const aclTensor* x, const aclTensor* scale,
                           int64_t dstType, const char* roundMode,
                           const aclTensor* y, const aclTensor* amax,
                           aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_QUANT_MAX_H_
