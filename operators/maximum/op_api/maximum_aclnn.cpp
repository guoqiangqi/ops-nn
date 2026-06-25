#include "maximum_aclnn.h"
#include "maximum.h"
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
static const std::initializer_list<op::DataType> DTYPE_SUPPORT = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16,
    DataType::DT_INT8, DataType::DT_INT32, DataType::DT_INT64};
static bool IsDtypeSupported(DataType dtype) { return CheckType(dtype, DTYPE_SUPPORT); }
static aclnnStatus CheckParams(const aclTensor* x1, const aclTensor* x2, aclTensor* out) {
    OP_CHECK_NULL(x1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x2, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_DTYPE_NOT_MATCH(x2, x1->GetDataType(), return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(out, x1->GetDataType(), return ACLNN_ERR_PARAM_INVALID);
    if (!IsDtypeSupported(x1->GetDataType())) { OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dtype not supported: %d", (int)x1->GetDataType()); return ACLNN_ERR_PARAM_INVALID; }
    OP_CHECK_MAX_DIM(x1, ACLNN_MAX_SHAPE_RANK, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_MAX_DIM(x2, ACLNN_MAX_SHAPE_RANK, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_MAX_DIM(out, ACLNN_MAX_SHAPE_RANK, return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
extern "C" aclnnStatus aclnnMaximumGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2, aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor) {
    L2_DFX_PHASE_1(aclnnMaximum, DFX_IN(x1, x2), DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = CheckParams(x1, x2, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    if (x1->IsEmpty() || x2->IsEmpty()) { *workspaceSize = 0; uniqueExecutor.ReleaseTo(executor); return ACLNN_SUCCESS; }
    const aclTensor* opResult = l0op::Maximum(x1, x2, uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResult = l0op::ViewCopy(opResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
extern "C" aclnnStatus aclnnMaximum(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnMaximum);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
