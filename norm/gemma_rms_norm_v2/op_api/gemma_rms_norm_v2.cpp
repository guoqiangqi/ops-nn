/* gemma_rms_norm_v2 — ACLNN L0 API 实现（形状推导 + Kernel 调度）。
 *
 * 逐输出形态（与 op_host InferShape K1 HIGH 一致）：
 *   - y    : shape-preserving 保形，y.shape = x.shape，dtype = x dtype。
 *   - rstd : 消减型，rstd.shape = x_shape[:m]（m = x.dims() − gamma.dims()），dtype 恒 fp32。
 *
 * ⚠ 禁 inplace（X5/J1）：y/rstd 各自 AllocTensor 独立 GM，不复用 x/gamma 内存。
 */

#include "gemma_rms_norm_v2.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(GemmaRmsNormV2);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_FLOAT
};

static bool IsAiCoreSupport(const aclTensor* x, const aclTensor* gamma)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(npuArch == NpuArch::DAV_3510,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "GemmaRmsNormV2 only supported on ascend950/arch35: npuArch=%d.",
                     static_cast<int>(npuArch)),
             return false);
    OP_CHECK(CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST) &&
             CheckType(gamma->GetDataType(), AICORE_DTYPE_SUPPORT_LIST),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "GemmaRmsNormV2 dtype not supported: x=%d gamma=%d. Supported: FP16/BF16/FP32.",
                     static_cast<int>(x->GetDataType()), static_cast<int>(gamma->GetDataType())),
             return false);
    return true;
}

std::array<const aclTensor*, 2> GemmaRmsNormV2(
    const aclTensor* x, const aclTensor* gamma, float epsilon, aclOpExecutor* executor)
{
    std::array<const aclTensor*, 2> result = {nullptr, nullptr};

    // ── y：保形（y.shape = x.shape，dtype = x dtype）──
    const op::Shape& xShape = x->GetViewShape();
    auto y = executor->AllocTensor(xShape, x->GetDataType());
    OP_CHECK(y != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc y failed"), return result);

    // ── rstd：消减型（rstd.shape = x_shape[:m]，m = x.dims() − gamma.dims()），dtype 恒 fp32 ──
    const op::Shape& gammaShape = gamma->GetViewShape();
    size_t xDim = xShape.GetDimNum();
    size_t gammaDim = gammaShape.GetDimNum();
    size_t m = (gammaDim <= xDim) ? (xDim - gammaDim) : 0U;
    op::Shape rstdShape;
    for (size_t i = 0; i < m; ++i) {
        rstdShape.AppendDim(xShape.GetDim(i));   // 仅前缀维 [0,m)；norm 维消减
    }
    auto rstd = executor->AllocTensor(rstdShape, DataType::DT_FLOAT);   // rstd 恒 fp32
    OP_CHECK(rstd != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc rstd failed"), return result);

    OP_CHECK(IsAiCoreSupport(x, gamma),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "IsAiCoreSupport check failed."), return result);

    L0_DFX(GemmaRmsNormV2, x, gamma, y, rstd, epsilon);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(GemmaRmsNormV2,
        OP_INPUT(x, gamma), OP_OUTPUT(y, rstd), OP_ATTR(epsilon));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "GemmaRmsNormV2 launch failed."), return result);

    result[0] = y;
    result[1] = rstd;
    return result;
}

} // namespace l0op
