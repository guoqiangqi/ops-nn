/**
 * SoftmaxGrad tiling implementation (host side), aligned with add_example_tiling.cpp style,
 * and extended to support axes + multi-format like TBE softmax_grad.
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/softmax_grad_tiling_data.h"
#include "../op_kernel/softmax_grad_tiling_key.h"

#include <algorithm>
#include <numeric>
#include <vector>

namespace optiling {

using namespace Ops::NN::OpTiling;

const uint32_t SOFTMAX_BLOCK_DIM = 8;
const uint32_t WS_SYS_SIZE = 0U;  // 当前 kernel 未使用 workspace

struct SoftmaxGradCompileInfo {
};

// ===== 1. 获取平台信息: ubSize, coreNum =====
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context,
                                       uint64_t& ubSize,
                                       int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ===== 2. 从 TilingContext 中取 axes 属性（ListInt，可选，默认 [-1]） =====
static ge::graphStatus GetAxesAttr(gert::TilingContext* context,
                                   std::vector<int64_t>& axes)
{
    axes.clear();

    // 这里假设有 GetAttrs() / GetListInt("axes") 这套接口，
    // 具体名字按你实际的 GERT 版本替换即可。
    auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        axes.push_back(-1);
        return ge::GRAPH_SUCCESS;
    }

    if (!attrs->HasAttr("axes")) {
        axes.push_back(-1);
        return ge::GRAPH_SUCCESS;
    }

    attrs->GetListInt("axes", axes);
    if (axes.empty()) {
        axes.push_back(-1);
    }

    return ge::GRAPH_SUCCESS;
}

// ===== 3. 基于 originShape 规范化 axes（处理负轴 + 排序 + 去重） =====
static ge::graphStatus NormalizeAxes(const gert::StorageShape& originShape,
                                     std::vector<int64_t>& axes)
{
    int64_t rank = originShape.GetDimNum();
    OP_CHECK_IF(rank <= 0, OP_LOGE(nullptr, "NormalizeAxes: invalid rank %ld", rank),
                return ge::GRAPH_FAILED);

    for (auto& a : axes) {
        if (a < 0) {
            a += rank;
        }
        if (a < 0 || a >= rank) {
            OP_LOGE(nullptr, "NormalizeAxes: axis %ld out of range [0,%ld)", a, rank);
            return ge::GRAPH_FAILED;
        }
    }

    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
    if (axes.empty()) {
        OP_LOGE(nullptr, "NormalizeAxes: axes empty after normalize");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

// ===== 4. 针对 NC1HWC0/NDC1HWC0/FRACTAL_NZ 做 axis 映射 =====
//
// 参考 TBE softmax_grad.update_5hd_axis / util_frac_z.to_frac_z_axis。:contentReference[oaicite:6]{index=6}
static ge::graphStatus MapAxesByFormat(const gert::StorageShape& storageShape,
                                       const gert::StorageShape& originShape,
                                       ge::Format format,
                                       const std::string& oriFormatStr,
                                       std::vector<int64_t>& axes)
{
    (void)storageShape; // 当前实现暂未用到 storageShape 的维度大小

    if (format == ge::FORMAT_NC1HWC0 || format == ge::FORMAT_NDC1HWC0) {
        // 对应 softmax_grad.update_5hd_axis：
        //   axis_str = ori_format[axis]
        //   offset_6hd = 1 if NDC1HWC0 else 0
        //   dict_format_axis = {
        //     "N": [0],
        //     "C": [1+offset, 4+offset],
        //     "H": [2+offset],
        //     "W": [3+offset],
        //     "D": [1],
        //   }
        // 注意：TBE 那边对于 list_axis 只取第 0 个来做映射，这里保持一致。
        if (axes.empty()) {
            return ge::GRAPH_FAILED;
        }

        int64_t axisNd = axes[0];  // 原始 ND 语义的轴
        if (axisNd < 0 || axisNd >= static_cast<int64_t>(oriFormatStr.size())) {
            OP_LOGE(nullptr, "MapAxesByFormat: axisNd %ld out of oriFormat range", axisNd);
            return ge::GRAPH_FAILED;
        }

        char axisChar = static_cast<char>(::toupper(oriFormatStr[axisNd]));
        int64_t offset6hd = (format == ge::FORMAT_NDC1HWC0) ? 1 : 0;

        std::vector<int64_t> mapped;
        switch (axisChar) {
        case 'N':
            mapped = {0};
            break;
        case 'C':
            mapped = {1 + offset6hd, 4 + offset6hd};
            break;
        case 'H':
            mapped = {2 + offset6hd};
            break;
        case 'W':
            mapped = {3 + offset6hd};
            break;
        case 'D':
            mapped = {1};  // NDC1HWC0 中 D 在第二维
            break;
        default:
            OP_LOGE(nullptr, "MapAxesByFormat: unsupported axis char %c in oriFormat %s",
                    axisChar, oriFormatStr.c_str());
            return ge::GRAPH_FAILED;
        }

        axes = mapped;
        return ge::GRAPH_SUCCESS;
    }

    if (format == ge::FORMAT_FRACTAL_NZ) {
        // 简化版 FRACTAL_NZ 映射：
        // - 常见场景是原始 [N, C] 或 [N, C, ...]，在 C 维上做 softmax（axes 包含最后一个 ND 维）；
        // - FRACTAL_NZ 储存为 [N1, C1, N0, C0]，对 C 做 softmax 等价于在 C1/C0 对应的两个维上归约。
        // 这里给一个简单策略：如果原始 axis 是最后一维，直接映射为存储 shape 的最后一维。
        int64_t rankOrig = originShape.GetDimNum();
        if (!axes.empty() && axes.back() == rankOrig - 1) {
            // 直接把归约轴映射到存储 shape 的最后一维（通常为 C0）
            int64_t rankStorage = storageShape.GetDimNum();
            axes.clear();
            axes.push_back(rankStorage - 1);
            return ge::GRAPH_SUCCESS;
        }

        // 其他更复杂的 FRACTAL_NZ 情况，可以在这里按 util_frac_z.to_frac_z_axis 的逻辑继续扩展。
        // 为了避免 silent wrong behavior，先返回失败，让上层选择退回 TBE 实现。
        OP_LOGE(nullptr, "MapAxesByFormat: FRACTAL_NZ non-last-axis not fully supported yet");
        return ge::GRAPH_FAILED;
    }

    // ND / 其他格式：不需要额外映射
    return ge::GRAPH_SUCCESS;
}

// ===== 5. 计算 broadcast 后的 shape_max =====
//
// 等价于 Python softmax_grad 里调用 shape_util.broadcast_shapes。:contentReference[oaicite:7]{index=7}
static ge::graphStatus GetBroadcastShape(const gert::StorageShape& s0,
                                         const gert::StorageShape& s1,
                                         std::vector<int64_t>& outShape)
{
    int64_t rank0 = s0.GetDimNum();
    int64_t rank1 = s1.GetDimNum();
    int64_t rank  = std::max(rank0, rank1);
    outShape.assign(rank, 1);

    for (int64_t i = 0; i < rank; ++i) {
        int64_t d0 = (rank0 - 1 - i >= 0) ? s0.GetDimSize(rank0 - 1 - i) : 1;
        int64_t d1 = (rank1 - 1 - i >= 0) ? s1.GetDimSize(rank1 - 1 - i) : 1;

        if (d0 != d1 && d0 != 1 && d1 != 1) {
            OP_LOGE(nullptr, "GetBroadcastShape: cannot broadcast dim %ld (d0=%ld, d1=%ld)",
                    i, d0, d1);
            return ge::GRAPH_FAILED;
        }
        outShape[rank - 1 - i] = std::max(d0, d1);
    }

    return ge::GRAPH_SUCCESS;
}

// ===== 6. 从 shape_max + axes 得到 [batchSize, lastDimSize] =====
//
// 要求：axes 已经映射到 “存储维” 下的合法非负索引，并按升序排好。
static ge::graphStatus ComputeNAndDFromShapeAndAxes(const std::vector<int64_t>& shapeMax,
                                                    const std::vector<int64_t>& axes,
                                                    int64_t& batchSize,
                                                    int64_t& lastDimSize)
{
    if (shapeMax.empty() || axes.empty()) {
        OP_LOGE(nullptr, "ComputeNAndDFromShapeAndAxes: empty shape or axes");
        return ge::GRAPH_FAILED;
    }

    int64_t rank = static_cast<int64_t>(shapeMax.size());
    for (auto a : axes) {
        if (a < 0 || a >= rank) {
            OP_LOGE(nullptr, "ComputeNAndDFromShapeAndAxes: axis %ld out of range [0,%ld)", a, rank);
            return ge::GRAPH_FAILED;
        }
    }

    // 要求 axes 在存储维上是连续的一段：axes = [k, k+1, ..., k+m-1]
    int64_t axisStart = axes.front();
    for (size_t i = 0; i < axes.size(); ++i) {
        if (axes[i] != axisStart + static_cast<int64_t>(i)) {
            OP_LOGE(nullptr, "ComputeNAndDFromShapeAndAxes: axes not contiguous in storage dims");
            return ge::GRAPH_FAILED;
        }
    }

    batchSize   = 1;
    lastDimSize = 1;
    for (int64_t i = 0; i < rank; ++i) {
        int64_t dim = shapeMax[i];
        if (dim <= 0) {
            OP_LOGE(nullptr, "ComputeNAndDFromShapeAndAxes: invalid dim %ld at %ld", dim, i);
            return ge::GRAPH_FAILED;
        }
        bool isAxis = (i >= axisStart && i < axisStart + static_cast<int64_t>(axes.size()));
        if (isAxis) {
            lastDimSize *= dim;   // 归约子空间大小
        } else {
            batchSize   *= dim;   // 其他所有维度乘积
        }
    }

    return ge::GRAPH_SUCCESS;
}

// ===== 7. 综合以上信息，获取 [batchSize, lastDimSize] + dtype =====
static ge::graphStatus GetShapeInfo(gert::TilingContext* context,
                                    int64_t& batchSize,
                                    int64_t& lastDimSize,
                                    ge::DataType& dataType)
{
    auto softmaxShape = context->GetInputShape(0);      // softmax
    auto gradShape    = context->GetInputShape(1);      // grad_softmax
    OP_CHECK_NULL_WITH_CONTEXT(context, softmaxShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);

    // dtype 以 grad_softmax 为准
    dataType = gradShape->GetDataType();

    // 1. axes 属性
    std::vector<int64_t> axes;
    OP_CHECK_IF(GetAxesAttr(context, axes) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeInfo: GetAxesAttr failed"),
                return ge::GRAPH_FAILED);

    // 2. 原始形状 / format 信息
    auto storageSoftmax = EnsureNotScalar(softmaxShape->GetStorageShape());
    auto storageGrad    = EnsureNotScalar(gradShape->GetStorageShape());
    auto originSoftmax  = softmaxShape->GetOriginShape();
    ge::Format format   = softmaxShape->GetFormat();

    // 这里假设 GetOriginFormat() 返回字符串，如 "NCHW"/"NDHWC"
    std::string oriFormatStr = softmaxShape->GetOriginFormat();

    // 3. 先在 originShape（ND 语义）上规范化 axes（负轴 -> 正轴，排序+去重）
    OP_CHECK_IF(NormalizeAxes(originSoftmax, axes) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeInfo: NormalizeAxes failed"),
                return ge::GRAPH_FAILED);

    // 4. 按 format 映射到存储维度（NC1HWC0/NDC1HWC0/FRACTAL_NZ）
    OP_CHECK_IF(MapAxesByFormat(storageSoftmax, originSoftmax, format, oriFormatStr, axes) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeInfo: MapAxesByFormat failed"),
                return ge::GRAPH_FAILED);

    // 5. 计算广播后的 shape_max
    std::vector<int64_t> shapeMax;
    OP_CHECK_IF(GetBroadcastShape(storageSoftmax, storageGrad, shapeMax) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeInfo: GetBroadcastShape failed"),
                return ge::GRAPH_FAILED);

    // 6. 从 shape_max + axes 得到 [batchSize, lastDimSize]
    OP_CHECK_IF(ComputeNAndDFromShapeAndAxes(shapeMax, axes, batchSize, lastDimSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeInfo: ComputeNAndDFromShapeAndAxes failed"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ===== 8. Workspace 需求: 当前 kernel 不使用 workspace, 设置为 0 =====
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    workspaceSizes[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// ===== 9. tiling 主入口 =====
static ge::graphStatus SoftmaxGradTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    int64_t batchSize   = 0;
    int64_t lastDimSize = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    OP_CHECK_IF(GetShapeInfo(context, batchSize, lastDimSize, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    auto* tiling = context->GetTilingData<SoftmaxGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(SoftmaxGradTilingData), 0,
                         sizeof(SoftmaxGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    tiling->batchSize   = batchSize;
    tiling->lastDimSize = lastDimSize;
    tiling->needCoreNum = static_cast<uint32_t>(coreNum);

    // 简单估算 tileSize：按 lastDimSize 与 PP_ELEMENT_NUM 取最小
    const int32_t PP_ELEMENT_NUM = 1024;
    int64_t tileSize = lastDimSize;
    if (tileSize <= 0 || tileSize > PP_ELEMENT_NUM) {
        tileSize = PP_ELEMENT_NUM;
    }
    tiling->tileSize = static_cast<uint32_t>(tileSize);

    // blockDim：使用所有 AICORE
    context->SetBlockDim(static_cast<uint32_t>(coreNum));

    // 设置 tilingKey: 根据 dtype 区分不同 schMode 分支
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_FP16);
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_FP32);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_BF16);
    } else {
        OP_LOGE(context, "SoftmaxGradTilingFunc: unsupported dtype");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

// ===== 10. TilingParse（保持空实现即可） =====
static ge::graphStatus TilingParseForSoftmaxGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// ===== 11. 注册到 tiling 框架 =====
IMPL_OP_OPTILING(SoftmaxGrad)
    .Tiling(SoftmaxGradTilingFunc)
    .TilingParse<SoftmaxGradCompileInfo>(TilingParseForSoftmaxGrad);

} // namespace optiling
