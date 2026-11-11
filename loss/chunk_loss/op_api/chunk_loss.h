#ifndef OP_API_INC_LEVEL0_CHUNK_LOSS_H_
#define OP_API_INC_LEVEL0_CHUNK_LOSS_H_

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor* ChunkLoss(const aclTensor* hidden, const aclTensor* weight, const aclTensor* labels, float alpha,
    int64_t ignoreIndex, aclTensor* loss, aclTensor* maxOut, aclTensor* sumOut, aclTensor* dH, aclOpExecutor* executor);
}

#endif
