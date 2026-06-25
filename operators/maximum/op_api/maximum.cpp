#include "maximum.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/contiguous.h"
using namespace op;
namespace l0op {
OP_TYPE_REGISTER(Maximum);
static const std::initializer_list<op::DataType> DTYPE_SUPPORT = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16,
    DataType::DT_INT8, DataType::DT_INT32, DataType::DT_INT64};
static bool IsAiCoreSupport(const aclTensor* x) { return CheckType(x->GetDataType(), DTYPE_SUPPORT); }
static bool BrcShape(const op::Shape& s1, const op::Shape& s2, op::Shape& out) {
    auto r1 = s1.GetDimNum(), r2 = s2.GetDimNum();
    auto or_ = (r1 > r2) ? r1 : r2;
    out.SetDimNum(or_);
    for (size_t i = 0; i < or_; i++) {
        auto d1 = (i + r1 >= or_) ? s1.GetDim(r1 - or_ + i) : 1;
        auto d2 = (i + r2 >= or_) ? s2.GetDim(r2 - or_ + i) : 1;
        if (d1 != d2 && d1 != 1 && d2 != 1) return false;
        out.SetDim(i, (d1 > d2) ? d1 : d2);
    }
    return true;
}
static const aclTensor* MaximumAiCore(const aclTensor* x1, const aclTensor* x2, const aclTensor* out, aclOpExecutor* executor) {
    L0_DFX(MaximumAiCore, x1, x2, out);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Maximum, OP_INPUT(x1, x2), OP_OUTPUT(out));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaximumAiCore failed."), return nullptr);
    return out;
}
const aclTensor* Maximum(const aclTensor* x1, const aclTensor* x2, aclOpExecutor* executor) {
    Shape outShape;
    if (!BrcShape(x1->GetViewShape(), x2->GetViewShape(), outShape)) { OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Broadcast failed."); return nullptr; }
    if (!IsAiCoreSupport(x1)) { OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dtype not supported"); return nullptr; }
    auto x1c = l0op::Contiguous(x1, executor); if (!x1c) return nullptr;
    auto x2c = l0op::Contiguous(x2, executor); if (!x2c) return nullptr;
    auto out = executor->AllocTensor(outShape, x1->GetDataType());
    return MaximumAiCore(x1c, x2c, out, executor);
}
}
