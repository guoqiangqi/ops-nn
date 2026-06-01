/*
 * aclnn_gemma_rms_norm_cust.cpp
 *
 * Phase 6 — aclnn L2 接口实现（两段式）
 */
#include "aclnn_gemma_rms_norm_cust.h"
#include "gemma_rms_norm_cust.h"

#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/cast.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

static constexpr size_t MAX_DIM_LEN = 8;

static const std::initializer_list<DataType> kXDtypeSupport = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
};

static inline bool CheckNotNull(
    const aclTensor* x, const aclTensor* gamma,
    const aclTensor* yOut, const aclTensor* rstdOut) {
    OP_CHECK_NULL(x,       return false);
    OP_CHECK_NULL(gamma,   return false);
    OP_CHECK_NULL(yOut,    return false);
    OP_CHECK_NULL(rstdOut, return false);
    return true;
}

static inline bool CheckDtype(
    const aclTensor* x, const aclTensor* gamma,
    const aclTensor* yOut, const aclTensor* rstdOut) {
    OP_CHECK_DTYPE_NOT_SUPPORT(x,     kXDtypeSupport, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, kXDtypeSupport, return false);
    OP_CHECK_DTYPE_NOT_MATCH(x,     gamma->GetDataType(),  return false);
    OP_CHECK_DTYPE_NOT_MATCH(yOut,  x->GetDataType(),      return false);
    if (rstdOut->GetDataType() != DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rstd dtype must be FP32");
        return false;
    }
    return true;
}

static inline bool CheckShape(
    const aclTensor* x, const aclTensor* gamma,
    const aclTensor* yOut, const aclTensor* rstdOut) {
    OP_CHECK_MAX_DIM(x,     MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(gamma, MAX_DIM_LEN, return false);

    const auto& xShape     = x->GetViewShape();
    const auto& gammaShape = gamma->GetViewShape();
    const size_t xRank     = xShape.GetDimNum();
    const size_t gammaRank = gammaShape.GetDimNum();
    if (gammaRank > xRank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "gamma.rank(%zu) > x.rank(%zu)", gammaRank, xRank);
        return false;
    }
    const size_t n = xRank - gammaRank;
    for (size_t i = 0; i < gammaRank; ++i) {
        if (xShape.GetDim(n + i) != gammaShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "gamma.shape[%zu]=%ld != x.shape[%zu]=%ld",
                    i, gammaShape.GetDim(i), n + i, xShape.GetDim(n + i));
            return false;
        }
    }
    OP_CHECK_SHAPE_NOT_EQUAL(yOut, x, return false);
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* x, const aclTensor* gamma,
    const aclTensor* yOut, const aclTensor* rstdOut) {
    CHECK_RET(CheckNotNull(x, gamma, yOut, rstdOut), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtype(x, gamma, yOut, rstdOut),   ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, gamma, yOut, rstdOut),   ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGemmaRmsNormCustGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* gamma,
    double           epsilon,
    aclTensor*       yOut,
    aclTensor*       rstdOut,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor) {
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnGemmaRmsNormCust,
                   DFX_IN(x, gamma, epsilon),
                   DFX_OUT(yOut, rstdOut));

    auto ret = CheckParams(x, gamma, yOut, rstdOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 空 tensor 处理：返回 0 workspace，输出保持原状
    if (x->IsEmpty() || gamma->IsEmpty() || yOut->IsEmpty() || rstdOut->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 非连续 → contiguous
    auto xContig = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gammaContig = l0op::Contiguous(gamma, uniqueExecutor.get());
    CHECK_RET(gammaContig != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 调用 L0 kernel
    auto result = l0op::GemmaRmsNormCust(
        xContig, gammaContig, static_cast<float>(epsilon), uniqueExecutor.get());
    const aclTensor* yResult    = std::get<0>(result);
    const aclTensor* rstdResult = std::get<1>(result);
    CHECK_RET(yResult != nullptr && rstdResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将 y / rstd 计算结果写回到出参（连续/非连续兼容）
    auto yViewCopy    = l0op::ViewCopy(yResult,    yOut,    uniqueExecutor.get());
    CHECK_RET(yViewCopy    != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto rstdViewCopy = l0op::ViewCopy(rstdResult, rstdOut, uniqueExecutor.get());
    CHECK_RET(rstdViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGemmaRmsNormCust(
    void*          workspace,
    uint64_t       workspaceSize,
    aclOpExecutor* executor,
    aclrtStream    stream) {
    L2_DFX_PHASE_2(aclnnGemmaRmsNormCust);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
