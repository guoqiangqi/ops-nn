#include "dequantize.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Dequantize);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_INT8, DataType::DT_UINT8, DataType::DT_INT32
};

static bool IsAiCoreSupport(const aclTensor* x)
{
    OP_CHECK(Ops::NN::AclnnUtil::IsRegbase(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Dequantize not supported on this platform."),
             return false);
    OP_CHECK(CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Dequantize not supported: dtype=%d.",
                     static_cast<int>(x->GetDataType())),
             return false);
    return true;
}

static const aclTensor* DequantizeAiCore(const aclTensor* x, const aclTensor* minRange,
                                          const aclTensor* maxRange, const aclTensor* y,
                                          const char* mode, aclOpExecutor* executor)
{
    L0_DFX(DequantizeAiCore, x, minRange, maxRange, y);

    OP_LOGI("DequantizeAiCore", "mode=%s", mode ? mode : "NULL");

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Dequantize,
        OP_INPUT(x, minRange, maxRange), OP_OUTPUT(y), OP_ATTR(mode));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "DequantizeAiCore failed."),
        return nullptr);
    return y;
}

const aclTensor* Dequantize(const aclTensor* x, const aclTensor* minRange,
                             const aclTensor* maxRange, const char* mode,
                             aclOpExecutor* executor)
{
    const aclTensor* y = executor->AllocTensor(x->GetViewShape(), DataType::DT_FLOAT);

    OP_CHECK(IsAiCoreSupport(x),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "IsAiCoreSupport check failed."),
             return nullptr);

    return DequantizeAiCore(x, minRange, maxRange, y, mode, executor);
}

} // namespace l0op
