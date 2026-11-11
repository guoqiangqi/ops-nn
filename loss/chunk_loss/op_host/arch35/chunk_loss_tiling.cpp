#include "chunk_loss_tiling.h"

#include <cmath>
#include <limits>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr uint32_t kTileM = 128;
constexpr uint32_t kTileN = 256;
constexpr uint32_t kTileH = 256;
constexpr uint32_t kStages = 2;
constexpr uint32_t kTempBanks = 2;
constexpr uint32_t kPartialStride = 8;

uint64_t UserWorkspace(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes)
{
    uint32_t hTiles = (h + kTileH - 1u) / kTileH;
    uint64_t logit = static_cast<uint64_t>(aicNum) * kStages * kTileM * kTileN;
    uint64_t dhAcc = static_cast<uint64_t>(aicNum) * kTileM * h;
    uint64_t temp = static_cast<uint64_t>(aicNum) * kTempBanks * hTiles * kTileM * kTileH;
    uint64_t partial = static_cast<uint64_t>(aicNum) * kStages * kPartialStride;
    uint64_t zFull = static_cast<uint64_t>(aicNum) * kTileM * v * elementBytes;
    uint64_t dZ = static_cast<uint64_t>(aicNum) * kStages * kTileM * kTileN * elementBytes;
    return (((logit + dhAcc + temp + partial) * sizeof(float) + zFull + dZ) + 511u) & ~static_cast<uint64_t>(511);
}
} // namespace

static ge::graphStatus TilingChunkLoss(gert::TilingContext* context)
{
    auto hidden = context->GetInputShape(0);
    auto weight = context->GetInputShape(1);
    auto hiddenDesc = context->GetInputDesc(0);
    auto weightDesc = context->GetInputDesc(1);
    auto labelDesc = context->GetInputDesc(2);
    auto lossDesc = context->GetOutputDesc(0);
    auto maxDesc = context->GetOutputDesc(1);
    auto sumDesc = context->GetOutputDesc(2);
    auto dhDesc = context->GetOutputDesc(3);
    if (hidden == nullptr || weight == nullptr || hiddenDesc == nullptr || weightDesc == nullptr ||
        labelDesc == nullptr || lossDesc == nullptr || maxDesc == nullptr || sumDesc == nullptr || dhDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto hDtype = hiddenDesc->GetDataType();
    auto wDtype = weightDesc->GetDataType();
    if ((hDtype != ge::DT_FLOAT16 && hDtype != ge::DT_BF16) || hDtype != wDtype) {
        OP_LOGE(context->GetNodeName(), "hidden and weight must both be float16 or bfloat16");
        return ge::GRAPH_FAILED;
    }
    if (labelDesc->GetDataType() != ge::DT_INT64 || lossDesc->GetDataType() != ge::DT_FLOAT ||
        maxDesc->GetDataType() != ge::DT_FLOAT || sumDesc->GetDataType() != ge::DT_FLOAT ||
        dhDesc->GetDataType() != hDtype) {
        OP_LOGE(context->GetNodeName(), "dtype mismatch on labels/loss/max/sum/dH");
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const float* alpha = attrs->GetAttrPointer<float>(0);
    const int64_t* ignore = attrs->GetAttrPointer<int64_t>(1);
    if (alpha == nullptr || ignore == nullptr || !std::isfinite(*alpha) || *alpha <= 0.0f) {
        OP_LOGE(context->GetNodeName(), "alpha must be finite and > 0");
        return ge::GRAPH_FAILED;
    }

    uint32_t m = static_cast<uint32_t>(hidden->GetOriginShape().GetDim(0));
    uint32_t h = static_cast<uint32_t>(hidden->GetOriginShape().GetDim(1));
    uint32_t v = static_cast<uint32_t>(weight->GetOriginShape().GetDim(0));
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (aic == 0) {
        aic = 1;
    }
    uint32_t mTiles = (m + kTileM - 1) / kTileM;
    if (aic > mTiles) {
        aic = mTiles;
    }

    ChunkLossTilingData data;
    data.set_m(m);
    data.set_h(h);
    data.set_v(v);
    data.set_aicNum(aic);
    data.set_alpha(*alpha);
    data.set_ignoreIndex(*ignore);
    data.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(data.GetDataSize());
    context->SetBlockDim(aic);
    context->SetTilingKey(hDtype == ge::DT_BF16 ? 1 : 0);

    auto compile = reinterpret_cast<const ChunkLossCompileInfo*>(context->GetCompileInfo());
    int64_t sys = compile == nullptr ? 16 * 1024 * 1024 : compile->sysWorkspaceSize;
    uint32_t elemBytes = hDtype == ge::DT_BF16 ? 2u : 2u;
    size_t* workspace = context->GetWorkspaceSizes(1);
    workspace[0] = static_cast<size_t>(sys) + static_cast<size_t>(UserWorkspace(aic, h, v, elemBytes));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseChunkLoss(gert::TilingParseContext* context)
{
    auto compile = context->GetCompiledInfo<ChunkLossCompileInfo>();
    if (compile == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    compile->aicNum = static_cast<uint32_t>(platform.GetCoreNumAic());
    compile->sysWorkspaceSize = static_cast<int64_t>(platform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkLoss).Tiling(TilingChunkLoss).TilingParse<ChunkLossCompileInfo>(TilingParseChunkLoss);
} // namespace optiling
