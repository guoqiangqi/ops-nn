#include "logsoftmax_grad_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>
#include "tiling/tiling_api.h"
#include "graph/tensor.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.


namespace optiling {

namespace {
constexpr uint64_t TILING_KEY_FP16   = 1;
constexpr uint64_t TILING_KEY_FP32   = 2;
constexpr uint64_t TILING_KEY_BF16   = 3;
constexpr int64_t  ATTR_DIM_INDEX    = 0;   // 本算子唯一 attr：dim（由 L0 以 OP_ATTR 传入）
constexpr uint32_t UB_SAFE_TILE_CAP  = 8192; // host 粗略上限，kernel 内再精确收紧
constexpr uint32_t UB_SAFE_TILE_CAP_INNER_GT1 = 4096;

inline int64_t SafeMul(int64_t a, int64_t b) {
    if (a == 0 || b == 0) return 0;
    return a * b;
}
inline int64_t PosDim(int64_t d, int64_t rank) {
    return (d < 0) ? (d + rank) : d;
}
} // namespace

class LogSoftmaxGradTiling {
public:
    explicit LogSoftmaxGradTiling(gert::TilingContext* ctx) : ctx_(ctx) {}
    ge::graphStatus Run();

private:
    ge::graphStatus PrepareBasic();
    ge::graphStatus FillTilingAndSave();

private:
    gert::TilingContext* ctx_{nullptr};

    // 输入 0：y（前向 logsoftmax 的输出 y）
    ge::DataType dataType_ = ge::DT_UNDEFINED;

    // 形状
    gert::Shape originShape_;
    int64_t rank_{0};
    int64_t axis_{-1};
    int64_t outer_{1};
    int64_t axisSize_{1};
    int64_t inner_{1};
    int64_t totalElems_{0};
    int64_t totalSlices_{0};

    // 资源
    uint32_t needCoreNum_{1};
    uint32_t tileSize_{UB_SAFE_TILE_CAP};

    LogSoftmaxGradTilingData tilingData_;
};

ge::graphStatus LogSoftmaxGradTiling::PrepareBasic() {
    // 校验输入 0
    auto inDesc0 = ctx_->GetInputDesc(0);
    if (inDesc0 == nullptr) return ge::GRAPH_FAILED;

    dataType_ = inDesc0->GetDataType();
    uint64_t tilingKey = 0;
    if (dataType_ == ge::DT_FLOAT16) {
        tilingKey = TILING_KEY_FP16;
    } else if (dataType_ == ge::DT_FLOAT) {
        tilingKey = TILING_KEY_FP32;
    } else if (dataType_ == ge::DT_BF16) {
        tilingKey = TILING_KEY_BF16;
    } else {
        // 不支持的类型
        return ge::GRAPH_FAILED;
    }
    ctx_->SetTilingKey(tilingKey);

    // 读取 dim 属性（索引 0）
    auto attrs = ctx_->GetAttrs();
    if (attrs == nullptr) return ge::GRAPH_FAILED;
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(ATTR_DIM_INDEX);
    if (dimPtr == nullptr) return ge::GRAPH_FAILED;

    // 读取原始 shape
    auto srcShape = ctx_->GetInputShape(0);
    if (srcShape == nullptr) return ge::GRAPH_FAILED;
    originShape_ = srcShape->GetOriginShape();
    rank_ = static_cast<int64_t>(originShape_.GetDimNum());
    if (rank_ <= 0) return ge::GRAPH_FAILED;

    // 归一化 axis
    axis_ = PosDim(*dimPtr, rank_);
    if (axis_ < 0 || axis_ >= rank_) return ge::GRAPH_FAILED;

    // 计算 outer/axis/inner
    outer_ = 1;
    for (int64_t i = 0; i < axis_; ++i) {
        outer_ = SafeMul(outer_, originShape_.GetDim(i));
    }
    axisSize_ = originShape_.GetDim(axis_);
    inner_ = 1;
    for (int64_t i = axis_ + 1; i < rank_; ++i) {
        inner_ = SafeMul(inner_, originShape_.GetDim(i));
    }

    totalElems_   = SafeMul(SafeMul(outer_, axisSize_), inner_);
    totalSlices_  = SafeMul(outer_, inner_);
    if (axisSize_ <= 0 || totalSlices_ < 0 || totalElems_ < 0) {
        return ge::GRAPH_FAILED;
    }

    // 估计并行度
    auto platformInfo = platform_ascendc::PlatformAscendC(ctx_->GetPlatformInfo());
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    if (coreNum == 0) coreNum = 1;
    needCoreNum_ = static_cast<uint32_t>(std::min<int64_t>(coreNum, std::max<int64_t>(1, totalSlices_)));
    if (needCoreNum_ == 0) needCoreNum_ = 1;

    // 估计 tile 大小（host 粗略给；kernel 内再按 UB 精细收紧）
    tileSize_ = UB_SAFE_TILE_CAP;
    if (axisSize_ < static_cast<int64_t>(tileSize_)) {
        tileSize_ = static_cast<uint32_t>(axisSize_);
    }
    if (inner_ > 1 && tileSize_ > UB_SAFE_TILE_CAP_INNER_GT1) {
        tileSize_ = UB_SAFE_TILE_CAP_INNER_GT1;
    }

    // 当前算子 host 侧无需 workspace
    size_t* ws = ctx_->GetWorkspaceSizes(1);
    ws[0] = 0;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSoftmaxGradTiling::FillTilingAndSave() {
    tilingData_.set_outerSize(outer_);
    tilingData_.set_axisSize(axisSize_);
    tilingData_.set_innerSize(inner_);
    tilingData_.set_totalElems(totalElems_);
    tilingData_.set_needCoreNum(needCoreNum_);
    tilingData_.set_tileSize(tileSize_);

    tilingData_.SaveToBuffer(ctx_->GetRawTilingData()->GetData(),
                             ctx_->GetRawTilingData()->GetCapacity());
    ctx_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    // blockDim = needCoreNum
    ctx_->SetBlockDim(needCoreNum_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSoftmaxGradTiling::Run() {
    auto ret = PrepareBasic();
    if (ret != ge::GRAPH_SUCCESS) return ret;
    return FillTilingAndSave();
}

// --- 框架入口 & 注册（与仓库其它算子保持一致） ---

static ge::graphStatus TilingPrepare4LogSoftmaxGrad([[maybe_unused]] gert::TilingParseContext* /*context*/) {
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4LogSoftmaxGrad(gert::TilingContext* context) {
    LogSoftmaxGradTiling obj(context);
    return obj.Run();
}

IMPL_OP_OPTILING(LogSoftmaxGrad)
    .Tiling(Tiling4LogSoftmaxGrad)
    .TilingParse<LogSoftmaxGradCompileInfo>(TilingPrepare4LogSoftmaxGrad);

} // namespace optiling