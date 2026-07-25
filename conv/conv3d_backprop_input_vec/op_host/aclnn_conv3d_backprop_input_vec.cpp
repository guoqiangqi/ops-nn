#include "aclnnop/aclnn_conv3d_backprop_input_vec.h"
#include "acl/acl.h"
#include "acl/acl_op_compiler.h"
#include <cstring>
#include <vector>

namespace {

constexpr int64_t kDims5 = 5;
constexpr int64_t kStridesSize = 5;
constexpr int64_t kPadsSize = 6;

static aclnnStatus CheckCommonParam(
    const aclTensor *inputSize,
    const aclTensor *filter,
    const aclTensor *outBackprop,
    const aclIntArray *strides,
    const aclIntArray *pads,
    aclTensor *y)
{
    if (inputSize == nullptr || filter == nullptr ||
        outBackprop == nullptr || y == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (strides == nullptr || aclGetIntArraySize(strides) != kStridesSize) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (pads == nullptr || aclGetIntArraySize(pads) != kPadsSize) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

}  // namespace

extern "C" aclnnStatus aclnnConv3dBackpropInputVecGetWorkspaceSize(
    const aclTensor *inputSize,
    const aclTensor *filter,
    const aclTensor *outBackprop,
    const aclIntArray *strides,
    const aclIntArray *pads,
    const aclIntArray *dilations,
    int64_t groups,
    const char *dataFormat,
    aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    auto ret = CheckCommonParam(inputSize, filter, outBackprop, strides, pads, y);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    // 获取输入 shape 信息用于计算 workspace 大小
    auto filterDims = aclGetTensorDimCount(filter);
    auto outBackpropDims = aclGetTensorDimCount(outBackprop);
    if (filterDims != kDims5 || outBackpropDims != kDims5) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 通过 aclopCreateHandle 创建算子执行器
    ret = aclopCreateHandle("Conv3dBackpropInputVec",
        inputSize, filter, outBackprop,
        strides, pads, dilations, &groups, dataFormat,
        y,
        1,  // 1 个 workspace
        workspaceSize, executor);

    return ret;
}

extern "C" aclnnStatus aclnnConv3dBackpropInputVec(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
{
    if (executor == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    return aclopExecute(workspace, workspaceSize, executor, stream);
}
