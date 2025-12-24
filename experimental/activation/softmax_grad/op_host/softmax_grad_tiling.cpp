/*
 * SoftmaxGrad tiling for CANN 8.3 Runtime API (StorageShape / RuntimeAttrs / TilingContext).
 * 参考 select_v2：
 *   - 增加 #include "tiling/platform/platform_ascendc.h"
 *   - 使用 PlatformAscendC 获取 sys workspace
 *   - 设置 context->SetTilingKey(...)，保证模板 tiling 选对 schMode
 */

#include <algorithm>
#include <cstdint>
#include <vector>

#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"   // <- 关键：解决 platform_ascendc 未声明
#include "util/math_util.h"                     // select_v2 里也有（通常会带出 dtype 定义）

#include "../op_kernel/softmax_grad_tiling_data.h"
#include "../op_kernel/softmax_grad_tiling_key.h"

namespace optiling {
namespace {

constexpr int64_t kMaxTile = 1024; // 与 kernel 侧 PP_ELEMENT_NUM 对齐

// 读取 axes 属性（RuntimeAttrs 新接口：GetListInt(size_t)）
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

    // 假定 attr index 0 为 axes/axis（与你原实现一致）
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
            OP_LOGE(context, "GetAxesAttr: axis(%ld) out of range [0, %ld).", a, rank);
            return ge::GRAPH_FAILED;
        }
    }

    // 排序去重
    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
    return ge::GRAPH_SUCCESS;
}

// 根据 shape + axes 计算 batchSize(N) / lastDimSize(D)
ge::graphStatus ComputeNAndDFromShapeAndAxes(gert::TilingContext *context,
                                             const gert::Shape &shape,
                                             const std::vector<int64_t> &axes,
                                             int64_t &batchSize,
                                             int64_t &lastDimSize)
{
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    if (rank <= 0) {
        OP_LOGE(context, "ComputeNAndDFromShapeAndAxes: invalid rank %ld.", rank);
        return ge::GRAPH_FAILED;
    }

    std::vector<bool> isAxis(static_cast<size_t>(rank), false);
    for (auto a : axes) {
        if (a < 0 || a >= rank) {
            OP_LOGE(context, "ComputeNAndDFromShapeAndAxes: axis(%ld) out of range [0, %ld).", a, rank);
            return ge::GRAPH_FAILED;
        }
        isAxis[static_cast<size_t>(a)] = true;
    }

    batchSize   = 1;
    lastDimSize = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const auto dim = shape.GetDim(static_cast<size_t>(i));
        const int64_t d = (dim > 0) ? dim : 1; // 动态负值保护
        if (isAxis[static_cast<size_t>(i)]) {
            lastDimSize *= d;
        } else {
            batchSize *= d;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetShapeInfo(gert::TilingContext *context,
                             int64_t &batchSize,
                             int64_t &lastDimSize)
{
    const auto *gradStorageShape = context->GetInputShape(0);
    if (gradStorageShape == nullptr) {
        OP_LOGE(context, "GetShapeInfo: grad input StorageShape is nullptr.");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &originShape = gradStorageShape->GetOriginShape();
    const int64_t rank = static_cast<int64_t>(originShape.GetDimNum());
    if (rank <= 0) {
        OP_LOGE(context, "GetShapeInfo: invalid rank %ld.", rank);
        return ge::GRAPH_FAILED;
    }

    std::vector<int64_t> axes;
    auto ret = GetAxesAttr(context, originShape, axes);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = ComputeNAndDFromShapeAndAxes(context, originShape, axes, batchSize, lastDimSize);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "GetShapeInfo: ComputeNAndDFromShapeAndAxes failed.");
        return ret;
    }
    return ge::GRAPH_SUCCESS;
}

// 参考 select_v2：workspace = usrSize + sysWorkspaceSize
static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context, size_t usrSize)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    size_t* ws = context->GetWorkspaceSizes(1); // 只允许 1 块
    ws[0] = usrSize + static_cast<size_t>(sysWorkspaceSize);
    return ge::GRAPH_SUCCESS;
}

// dtype -> tilingKey（保证模板 tiling 选对 schMode）
static ge::graphStatus SetTilingKeyByDtype(gert::TilingContext* context, uint32_t &tilingKeyOut)
{
    auto *in0 = context->GetInputDesc(0);
    auto *in1 = context->GetInputDesc(1);
    auto *out0 = context->GetOutputDesc(0);
    OP_CHECK_IF(in0 == nullptr || in1 == nullptr || out0 == nullptr,
                OP_LOGE(context, "GetInputDesc/GetOutputDesc nullptr."),
                return ge::GRAPH_FAILED);

    auto dt0 = in0->GetDataType();
    auto dt1 = in1->GetDataType();
    auto dto = out0->GetDataType();

    // 输入 dtype 必须一致，输出也要一致（case_003 会走到这里失败，符合预期）
    OP_CHECK_IF(dt0 != dt1 || dt0 != dto,
                OP_LOGE(context, "dtype mismatch: in0=%d in1=%d out0=%d.", (int)dt0, (int)dt1, (int)dto),
                return ge::GRAPH_FAILED);

    // 这里的枚举值按 CANN 常规：DT_FLOAT16 / DT_FLOAT / DT_BF16
    // 若你环境枚举名不同，请按 select_v2 的写法对齐
    if (dt0 == ge::DT_FLOAT16) {
        tilingKeyOut = 0; // FP16
    } else if (dt0 == ge::DT_FLOAT) {
        tilingKeyOut = 1; // FP32
    } else if (dt0 == ge::DT_BF16) {
        tilingKeyOut = 2; // BF16
    } else {
        OP_LOGE(context, "unsupported dtype=%d.", (int)dt0);
        return ge::GRAPH_FAILED;
    }

    context->SetTilingKey(tilingKeyOut);
    return ge::GRAPH_SUCCESS;
}

} // namespace

ge::graphStatus SoftmaxGradTilingFunc(gert::TilingContext *context)
{
    int64_t batchSize   = 0;
    int64_t lastDimSize = 0;
    auto ret = GetShapeInfo(context, batchSize, lastDimSize);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SoftmaxGradTilingFunc: GetShapeInfo failed.");
        return ret;
    }

    // 关键：设置 tilingKey（否则模板 tiling 很容易默认 key=0）
    uint32_t tilingKey = 0;
    ret = SetTilingKeyByDtype(context, tilingKey);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // core 数：参考 select_v2，用 PlatformAscendC 获取
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNum();
    if (coreNum == 0U) {
        coreNum = 1U;
    }

    int64_t needCoreNum = std::min<int64_t>(batchSize, static_cast<int64_t>(coreNum));
    if (needCoreNum <= 0) {
        needCoreNum = 1;
    }

    // tile：限制到 1024，kernel 侧也会二次 clamp
    int64_t tileSize = lastDimSize;
    if (tileSize <= 0) tileSize = 1;
    if (tileSize > kMaxTile) tileSize = kMaxTile;

    auto *tilingData = context->GetTilingData<SoftmaxGradTilingData>();
    if (tilingData == nullptr) {
        OP_LOGE(context, "GetTilingData<SoftmaxGradTilingData>() returned nullptr.");
        return ge::GRAPH_FAILED;
    }

    // workspace：先按 0（你怀疑 workspace 未设置，这里已经按 select_v2 方式把 sys workspace 合进去）
    size_t usrSize = 0;
    OP_CHECK_IF(SetWorkspaceSize(context, usrSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    tilingData->batchSize   = batchSize;
    tilingData->lastDimSize = lastDimSize;
    tilingData->needCoreNum = static_cast<uint32_t>(needCoreNum);
    tilingData->tileSize    = tileSize;

    context->SetBlockDim(static_cast<uint32_t>(needCoreNum));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftmaxGrad).Tiling(SoftmaxGradTilingFunc);

} // namespace optiling
