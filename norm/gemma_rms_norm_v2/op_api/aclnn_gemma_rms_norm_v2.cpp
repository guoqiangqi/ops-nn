/* gemma_rms_norm_v2 — ACLNN L2 API 实现（两段式）。
 *
 * 标准流程（GetWorkspaceSize）：
 *   CREATE_EXECUTOR → CheckParams → 空 Tensor 短路 → Contiguous(x,gamma)
 *   → l0op::GemmaRmsNormV2 → ViewCopy(y,rstd) → GetWorkspaceSize。
 *
 * ⚠ 禁 inplace（X5/J1）：y/rstd 经 ViewCopy 写用户 out tensor，不复用 x/gamma 内存。
 */

#include "aclnn_gemma_rms_norm_v2.h"
#include "gemma_rms_norm_v2.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

#define ACLNN_MAX_SHAPE_RANK 8

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_FLOAT
};

static bool IsDtypeSupported(DataType dtype)
{
    return CheckType(dtype, AICORE_DTYPE_SUPPORT_LIST);
}

static bool CheckNotNull(const aclTensor* x, const aclTensor* gamma,
                         const aclTensor* y, const aclTensor* rstd)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(gamma, return false);
    OP_CHECK_NULL(y, return false);
    OP_CHECK_NULL(rstd, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* gamma,
                            const aclTensor* y, const aclTensor* rstd)
{
    // x/gamma/y 同源（同 dtype）；rstd 恒 fp32。
    OP_CHECK_DTYPE_NOT_MATCH(gamma, x->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(y, x->GetDataType(), return false);
    OP_CHECK(IsDtypeSupported(x->GetDataType()),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Dtype not supported: dtype=%d. Supported: FP16, BF16, FLOAT.",
                     static_cast<int>(x->GetDataType())),
             return false);
    OP_CHECK(rstd->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "rstd dtype must be FP32, got %d.", static_cast<int>(rstd->GetDataType())),
             return false);
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* gamma,
                       const aclTensor* y, const aclTensor* rstd)
{
    OP_CHECK_MAX_DIM(x, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(gamma, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(y, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(rstd, ACLNN_MAX_SHAPE_RANK, return false);
    // gamma 维数严格小于 x 维数（ASSUMPTION-1：m ≥ 1，norm 维不覆盖全 rank）。
    OP_CHECK(gamma->GetViewShape().GetDimNum() < x->GetViewShape().GetDimNum(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "gamma rank(%zu) must be < x rank(%zu) (m>=1).",
                     gamma->GetViewShape().GetDimNum(), x->GetViewShape().GetDimNum()),
             return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* gamma,
                               const aclTensor* y, const aclTensor* rstd)
{
    CHECK_COND(CheckNotNull(x, gamma, y, rstd), ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
    CHECK_COND(CheckDtypeValid(x, gamma, y, rstd), ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed");
    CHECK_COND(CheckShape(x, gamma, y, rstd), ACLNN_ERR_PARAM_INVALID, "CheckShape failed");
    return ACLNN_SUCCESS;
}

// ⚠ epsilon ABI 修复（Bug B 真根因）：aclnn 框架对 Float attr 生成的 L2 签名形参为 **double**
//   （op_api/include 下自动生成头 `double epsilon`，外部调用方按此 ABI 在 xmm0 传 64-bit double）。
//   手写 L2 此前用 float 形参 → 调用方传 double、被调读 float → 读到错误半字（0xa0000000 垃圾）→
//   epsilon 失真 → 零行 v=0+garbage<0 → Sqrt(负)=NaN → rstd=NaN（违反 Case E）。
//   修法：L2 形参改 double（对齐生成头 ABI），内部 static_cast<float> 下传 L0/kernel（计算仍 fp32）。
extern "C" aclnnStatus aclnnGemmaRmsNormV2GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* gamma,
    double epsilon,
    const aclTensor* y,
    const aclTensor* rstd,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnGemmaRmsNormV2, DFX_IN(x, gamma), DFX_OUT(y, rstd));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, gamma, y, rstd);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空 Tensor 短路（y/rstd 空 shape 透传，kernel 不计算）。
    if (x->IsEmpty() || gamma->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gammaContiguous = l0op::Contiguous(gamma, uniqueExecutor.get());
    CHECK_RET(gammaContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // L0/kernel 计算仍以 fp32 承载 epsilon（mean+eps）；此处 double→float 收窄（与 OpDef Float attr 一致）。
    auto opOut = l0op::GemmaRmsNormV2(xContiguous, gammaContiguous,
                                        static_cast<float>(epsilon), uniqueExecutor.get());
    CHECK_RET(opOut[0] != nullptr && opOut[1] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // y / rstd 各自 ViewCopy 到用户 out tensor（支持任意 stride）。
    auto viewCopyY = l0op::ViewCopy(opOut[0], y, uniqueExecutor.get());
    CHECK_RET(viewCopyY != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyRstd = l0op::ViewCopy(opOut[1], rstd, uniqueExecutor.get());
    CHECK_RET(viewCopyRstd != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnGemmaRmsNormV2(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGemmaRmsNormV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
