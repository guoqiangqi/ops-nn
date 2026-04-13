#include "aclnn_quant_max.h"
#include "quant_max.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

#define ACLNN_MAX_SHAPE_RANK 8

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
};

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* scale,
                                int64_t dstType, const aclTensor* y, const aclTensor* amax)
{
    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(scale, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(y, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(amax, return ACLNN_ERR_PARAM_NULLPTR);

    if (!CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Unsupported x dtype: %d", static_cast<int>(x->GetDataType()));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (scale->GetDataType() != DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scale must be FLOAT");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (dstType < 0 || dstType > 2) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dstType must be 0/1/2, got %ld", dstType);
        return ACLNN_ERR_PARAM_INVALID;
    }
    OP_CHECK_MAX_DIM(x, ACLNN_MAX_SHAPE_RANK, return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnQuantMaxGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* scale,
    int64_t dstType,
    char* roundMode,
    const aclTensor* y,
    const aclTensor* amax,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnQuantMax, DFX_IN(x, scale), DFX_OUT(y, amax));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, scale, dstType, y, amax);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto scaleContiguous = l0op::Contiguous(scale, uniqueExecutor.get());
    CHECK_RET(scaleContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const char* rm = roundMode ? roundMode : "";
    const aclTensor* opResult = l0op::QuantMax(xContiguous, scaleContiguous,
                                               dstType, rm, y, amax,
                                               uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnQuantMax(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnQuantMax);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
