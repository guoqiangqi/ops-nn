#include "chunk_loss.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

namespace l0op {
OP_TYPE_REGISTER(ChunkLoss);

const aclTensor* ChunkLoss(const aclTensor* hidden, const aclTensor* weight, const aclTensor* labels, float alpha,
    int64_t ignoreIndex, aclTensor* loss, aclTensor* maxOut, aclTensor* sumOut, aclTensor* dH, aclOpExecutor* executor)
{
    L0_DFX(ChunkLoss, hidden, weight, labels, alpha, ignoreIndex, loss, maxOut, sumOut, dH);
    ADD_TO_LAUNCHER_LIST_AICORE(ChunkLoss, OP_INPUT(hidden, weight, labels), OP_OUTPUT(loss, maxOut, sumOut, dH),
        OP_ATTR(alpha, ignoreIndex));
    return loss;
}
} // namespace l0op
