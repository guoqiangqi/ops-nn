#ifndef OP_API_INC_LEVEL0_DEQUANTIZE_H_
#define OP_API_INC_LEVEL0_DEQUANTIZE_H_

#include "opdev/op_executor.h"

namespace l0op {

const aclTensor* Dequantize(const aclTensor* x, const aclTensor* minRange,
                             const aclTensor* maxRange, const char* mode,
                             aclOpExecutor* executor);

} // namespace l0op

#endif
