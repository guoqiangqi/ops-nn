#include "quant_max.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(QuantMax);

static const aclTensor* QuantMaxAiCore(const aclTensor* x, const aclTensor* scale,
                                        int64_t dstType, const char* roundMode,
                                        const aclTensor* y, const aclTensor* amax,
                                        aclOpExecutor* executor)
{
    InitL0Context("QuantMaxAiCore", executor);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(QuantMax,
        OP_INPUT(x, scale), OP_OUTPUT(y, amax),
        OP_ATTR(dstType, roundMode));
    OP_CHECK(ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "QuantMaxAiCore failed."),
        return nullptr);
    return y;
}

const aclTensor* QuantMax(const aclTensor* x, const aclTensor* scale,
                           int64_t dstType, const char* roundMode,
                           const aclTensor* y, const aclTensor* amax,
                           aclOpExecutor* executor)
{
    return QuantMaxAiCore(x, scale, dstType, roundMode, y, amax, executor);
}

} // namespace l0op
