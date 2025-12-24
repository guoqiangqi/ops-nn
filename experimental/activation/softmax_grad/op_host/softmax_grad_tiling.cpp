/*
 * SoftmaxGrad tiling for CANN 8.3 Runtime API (StorageShape / RuntimeAttrs / TilingContext).
 * 只依赖当前版本存在的接口：
 *   - gert::StorageShape::GetOriginShape()
 *   - gert::Shape::GetDimNum() / GetDim()
 *   - gert::RuntimeAttrs::GetAttrNum() / GetListInt(index)->GetSize() / GetData()
 *   - gert::TilingContext::GetInputShape() / GetAttrs() / GetBlockDim() / SetBlockDim()
 *     / GetTilingData<T>()
 */

#include <algorithm>
#include <cstdint>
#include <vector>

#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/softmax_grad_tiling_data.h"
#include "../op_kernel/softmax_grad_tiling_key.h"

namespace optiling {

namespace {

// 读取 axes 属性（采用 RuntimeAttrs 新接口：GetListInt(size_t)）
ge::graphStatus GetAxesAttr(gert::TilingContext *context,
                            const gert::Shape &shape,
                            std::vector<int64_t> &axes)
{
    axes.clear();

    const auto *attrs = context->GetAttrs();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    if (rank <= 0) {
        OP_LOGE(context, "GetAxesAttr: invalid rank %ld.", rank);
        return ge::GRAPH_FAILED;
    }

    // 没有属性：默认最后一维
    if (attrs == nullptr || attrs->GetAttrNum() == 0) {
        axes.push_back(rank - 1);
        return ge::GRAPH_SUCCESS;
    }

    // 假定 attr index 0 为 axes/axis
    const size_t axesIndex = 0;
    if (axesIndex >= attrs->GetAttrNum()) {
        axes.push_back(rank - 1);
        return ge::GRAPH_SUCCESS;
    }

    const auto *axesVec = attrs->GetListInt(axesIndex);
    if (axesVec == nullptr || axesVec->GetSize() == 0) {
        axes.push_back(rank - 1);
        return ge::GRAPH_SUCCESS;
    }

    const int64_t *data = axesVec->GetData();
    const size_t   size = axesVec->GetSize();
    axes.assign(data, data + size);

    // 归一化负轴 / 校验范围
    for (auto &a : axes) {
        if (a < 0) {
            a += rank;
        }
        if (a < 0 || a >= rank) {
            OP_LOGE(context,
                    "GetAxesAttr: axis(%ld) out of range [0, %ld).",
                    a, rank);
            return ge::GRAPH_FAILED;
        }
    }

    // 排序去重，方便后面做 N / D 计算
    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());

    return ge::GRAPH_SUCCESS;
}

// 根据 shape + axes 计算：
//   batchSize = 非 softmax 轴上维度乘积
//   lastDimSize = softmax 轴上维度乘积
ge::graphStatus ComputeNAndDFromShapeAndAxes(gert::TilingContext *context,
                                             const gert::Shape &shape,
                                             const std::vector<int64_t> &axes,
                                             int64_t &batchSize,
                                             int64_t &lastDimSize)
{
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    if (rank <= 0) {
        OP_LOGE(context,
                "ComputeNAndDFromShapeAndAxes: invalid rank %ld.",
                rank);
        return ge::GRAPH_FAILED;
    }

    std::vector<bool> isAxis(static_cast<size_t>(rank), false);
    for (auto a : axes) {
        if (a < 0 || a >= rank) {
            OP_LOGE(context,
                    "ComputeNAndDFromShapeAndAxes: axis(%ld) out of range [0, %ld).",
                    a, rank);
            return ge::GRAPH_FAILED;
        }
        isAxis[static_cast<size_t>(a)] = true;
    }

    batchSize   = 1;
    lastDimSize = 1;

    for (int64_t i = 0; i < rank; ++i) {
        const auto dim = shape.GetDim(static_cast<size_t>(i));
        // 这里 dim <= 0 的情况按 1 处理，避免动态负值把 tiling 撞坏
        const int64_t d = (dim > 0) ? dim : 1;
        if (isAxis[static_cast<size_t>(i)]) {
            lastDimSize *= d;
        } else {
            batchSize *= d;
        }
    }

    return ge::GRAPH_SUCCESS;
}

// 获取 softmax_grad 的逻辑 N / D
ge::graphStatus GetShapeInfo(gert::TilingContext *context,
                             int64_t &batchSize,
                             int64_t &lastDimSize)
{
    const auto *gradStorageShape = context->GetInputShape(0);
    if (gradStorageShape == nullptr) {
        OP_LOGE(context,
                "GetShapeInfo: grad input StorageShape is nullptr.");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &originShape = gradStorageShape->GetOriginShape();
    const int64_t rank = static_cast<int64_t>(originShape.GetDimNum());
    if (rank <= 0) {
        OP_LOGE(context,
                "GetShapeInfo: invalid rank %ld.", rank);
        return ge::GRAPH_FAILED;
    }

    std::vector<int64_t> axes;
    auto ret = GetAxesAttr(context, originShape, axes);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = ComputeNAndDFromShapeAndAxes(context, originShape, axes,
                                       batchSize, lastDimSize);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context,
                "GetShapeInfo: ComputeNAndDFromShapeAndAxes failed.");
        return ret;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(
        1); // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}


}  // namespace

// 真实的 tiling 入口：只设置 SoftmaxGradTilingData 四个字段
ge::graphStatus SoftmaxGradTilingFunc(gert::TilingContext *context)
{
    int64_t batchSize   = 0;
    int64_t lastDimSize = 0;
    auto ret = GetShapeInfo(context, batchSize, lastDimSize);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context,
                "SoftmaxGradTilingFunc: GetShapeInfo failed.");
        return ret;
    }

    // 当前 blockDim（可能是默认值 1）
    uint32_t blockDim = context->GetBlockDim();
    if (blockDim == 0U) {
        blockDim = 1U;
    }

    int64_t needCoreNum = std::min<int64_t>(batchSize,
                                            static_cast<int64_t>(blockDim));
    if (needCoreNum <= 0) {
        needCoreNum = 1;
    }

    // 简单策略：每个 core 处理一个样本的一整条 softmax 轴
    int64_t tileSize = lastDimSize;
    if (tileSize <= 0) {
        tileSize = 1;
    }

    auto *tilingData = context->GetTilingData<SoftmaxGradTilingData>();
    if (tilingData == nullptr) {
        OP_LOGE(context,
                "SoftmaxGradTilingFunc: GetTilingData<SoftmaxGradTilingData>() "
                "returned nullptr.");
        return ge::GRAPH_FAILED;
    }

    tilingData->batchSize   = batchSize;
    tilingData->lastDimSize = lastDimSize;
    tilingData->needCoreNum = needCoreNum;
    tilingData->tileSize    = tileSize;

    // 计算workspace大小
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 把实际使用的 core 数回写给调度器
    context->SetBlockDim(static_cast<uint32_t>(needCoreNum));

    return ge::GRAPH_SUCCESS;
}

// 注册 tiling（不再注册 TilingParse，避免旧接口里的一堆不兼容）
IMPL_OP_OPTILING(SoftmaxGrad)
    .Tiling(SoftmaxGradTilingFunc);

}  // namespace optiling
