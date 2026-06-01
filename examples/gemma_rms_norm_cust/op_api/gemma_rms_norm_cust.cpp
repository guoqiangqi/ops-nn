/*
 * gemma_rms_norm_cust.cpp
 *
 * Phase 6 — L0 API 内部实现：注册 op 类型并发起 AiCore launch。
 */
#include "gemma_rms_norm_cust.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(GemmaRmsNormCust);

static std::tuple<const aclTensor*, const aclTensor*> GemmaRmsNormCustAiCore(
    const aclTensor* x,
    const aclTensor* gamma,
    float            epsilon,
    aclTensor*       y,
    aclTensor*       rstd,
    aclOpExecutor*   executor) {
    L0_DFX(GemmaRmsNormCustAiCore, x, gamma, epsilon, y, rstd);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        GemmaRmsNormCust,
        OP_INPUT(x, gamma),
        OP_OUTPUT(y, rstd),
        OP_ATTR(epsilon));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR,
                "GemmaRmsNormCustAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return std::tuple<const aclTensor*, const aclTensor*>(nullptr, nullptr));

    return std::tuple<const aclTensor*, const aclTensor*>(y, rstd);
}

std::tuple<const aclTensor*, const aclTensor*> GemmaRmsNormCust(
    const aclTensor* x,
    const aclTensor* gamma,
    float            epsilon,
    aclOpExecutor*   executor) {
    // y.shape == x.shape，y.dtype == x.dtype
    auto y = executor->AllocTensor(x->GetViewShape(), x->GetDataType());
    if (y == nullptr) {
        return std::tuple<const aclTensor*, const aclTensor*>(nullptr, nullptr);
    }

    // rstd.shape = x.shape[:n], rstd.dtype = FP32
    const op::Shape& xShape     = x->GetViewShape();
    const op::Shape& gammaShape = gamma->GetViewShape();
    const size_t xRank          = xShape.GetDimNum();
    const size_t gammaRank      = gammaShape.GetDimNum();
    if (gammaRank > xRank) {
        return std::tuple<const aclTensor*, const aclTensor*>(nullptr, nullptr);
    }
    op::Shape rstdShape;
    for (size_t i = 0; i < xRank - gammaRank; ++i) {
        rstdShape.AppendDim(xShape.GetDim(i));
    }
    auto rstd = executor->AllocTensor(rstdShape, op::DataType::DT_FLOAT);
    if (rstd == nullptr) {
        return std::tuple<const aclTensor*, const aclTensor*>(nullptr, nullptr);
    }

    return GemmaRmsNormCustAiCore(x, gamma, epsilon, y, rstd, executor);
}

}  // namespace l0op
