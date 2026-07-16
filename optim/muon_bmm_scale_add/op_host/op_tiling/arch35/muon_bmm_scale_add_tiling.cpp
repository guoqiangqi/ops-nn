/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * ASW tiling for MuonBmmScaleAdd.  The task order mirrors the
 * BatchMatMulV3-style M-window first, N-direction snake traversal.
 */
#include "muon_bmm_scale_add_tiling.h"
#include "../../../op_kernel/arch35/muon_bmm_scale_add_tiling_key.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "ascendc/host_api/tiling/template_argument.h"
#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace muon_bmm_scale_add {

namespace {

constexpr uint32_t CUBE_M_ALIGN = 16;
constexpr uint32_t CUBE_N_ALIGN = 16;
constexpr uint32_t CUBE_K_ALIGN = 32;
constexpr uint32_t FIXPIPE_M_ALIGN = 16;
constexpr uint32_t FIXPIPE_N_ALIGN = 16;
constexpr uint32_t EPILOGUE_MODE_NO_BETA = 0;
constexpr uint32_t EPILOGUE_MODE_HAS_BETA = 1;

bool IsBf16(const gert::TilingContext* context, size_t index)
{
    const auto* desc = context->GetInputDesc(index);
    return desc != nullptr && desc->GetDataType() == ge::DT_BF16 && desc->GetStorageFormat() == ge::FORMAT_ND;
}

bool IsOutputBf16Nd(const gert::TilingContext* context)
{
    const auto* desc = context->GetOutputDesc(Y_INDEX);
    return desc != nullptr && desc->GetDataType() == ge::DT_BF16 && desc->GetStorageFormat() == ge::FORMAT_ND;
}

uint32_t ChooseMTile(uint64_t m, uint64_t targetBlockNum)
{
    const uint64_t minTile = m <= 1 ? 1 : MIN_M_TILE;
    const uint64_t maxTile = std::min<uint64_t>(M_TILE_MAX, m);
    uint32_t bestTile = static_cast<uint32_t>(maxTile);
    uint64_t bestExtra = std::numeric_limits<uint64_t>::max();
    uint64_t bestTailGap = std::numeric_limits<uint64_t>::max();

    for (uint64_t candidate = minTile; candidate <= maxTile; ++candidate) {
        if (candidate > 1 && (candidate % M_TILE_ALIGN) != 0) {
            continue;
        }
        const uint64_t blockNum = CeilDiv(m, candidate);
        if (blockNum < targetBlockNum) {
            continue;
        }
        const uint64_t tail = m - (blockNum - 1) * candidate;
        const uint64_t extra = blockNum - targetBlockNum;
        const uint64_t tailGap = candidate - tail;
        if (extra < bestExtra || (extra == bestExtra && tailGap < bestTailGap) ||
            (extra == bestExtra && tailGap == bestTailGap && candidate > bestTile)) {
            bestTile = static_cast<uint32_t>(candidate);
            bestExtra = extra;
            bestTailGap = tailGap;
        }
    }
    return bestTile == 0 ? 1 : bestTile;
}

bool IsOverCapacity(const MuonBmmScaleAddCompileInfo& info, uint32_t mTile)
{
    const uint64_t l1Need = static_cast<uint64_t>(mTile) * K_L1_TILE * sizeof(uint16_t) +
                            static_cast<uint64_t>(K_L1_TILE) * N_TILE * sizeof(uint16_t);
    const uint64_t l0aNeed = static_cast<uint64_t>(L0A_BUF_NUM) * mTile * K_L0_TILE * sizeof(uint16_t);
    const uint64_t l0bNeed = static_cast<uint64_t>(L0B_BUF_NUM) * K_L0_TILE * N_TILE * sizeof(uint16_t);
    const uint64_t l0cNeed = static_cast<uint64_t>(mTile) * N_TILE * sizeof(float);
    return (info.l1Size != 0 && l1Need > info.l1Size) || (info.l0ASize != 0 && l0aNeed > info.l0ASize) ||
           (info.l0BSize != 0 && l0bNeed > info.l0BSize) || (info.l0CSize != 0 && l0cNeed > info.l0CSize);
}

} // namespace

bool CheckedAdd(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (lhs > std::numeric_limits<uint64_t>::max() - rhs) {
        return false;
    }
    result = lhs + rhs;
    return true;
}

bool CheckedMul(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0 ? 0 : value / divisor + (value % divisor != 0 ? 1 : 0);
}

uint32_t GetAswWindowLen(uint32_t coreNum)
{
    if (coreNum <= 1) {
        return 1;
    }
    const uint32_t root = static_cast<uint32_t>(std::sqrt(static_cast<double>(coreNum)));
    for (uint32_t factor = root; factor > 0; --factor) {
        if (coreNum % factor == 0) {
            return factor;
        }
    }
    return 1;
}

bool DecodeAsw(uint64_t innerIndex, uint32_t mBlockNum, uint32_t nBlockNum, uint32_t aswWindowLen,
               MuonBmmScaleAddAswCoord& coord)
{
    if (mBlockNum == 0 || nBlockNum == 0 || aswWindowLen == 0) {
        return false;
    }
    const uint64_t mainWindow = std::min<uint64_t>(aswWindowLen, mBlockNum);
    const uint64_t mainRow = mBlockNum / mainWindow - 1;
    const uint64_t tailWindow = mBlockNum - mainRow * mainWindow;
    const uint64_t mainTaskCount = mainRow * nBlockNum * mainWindow;
    uint64_t rowIdx = 0;
    if (innerIndex < mainTaskCount) {
        rowIdx = innerIndex / (nBlockNum * mainWindow);
        coord.mIndex = rowIdx * mainWindow + (innerIndex % mainWindow);
        coord.nIndex = (innerIndex / mainWindow) % nBlockNum;
    } else {
        const uint64_t tailIndex = innerIndex - mainTaskCount;
        rowIdx = mainRow;
        if (tailWindow == 0) {
            return false;
        }
        coord.mIndex = mainRow * mainWindow + (tailIndex % tailWindow);
        coord.nIndex = (tailIndex / tailWindow) % nBlockNum;
    }
    if ((rowIdx & 1U) != 0U) {
        coord.nIndex = static_cast<uint64_t>(nBlockNum - 1) - coord.nIndex;
    }
    return coord.mIndex < mBlockNum && coord.nIndex < nBlockNum;
}

ge::graphStatus MuonBmmScaleAddTiling::CheckContext()
{
    if (context_ == nullptr || context_->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* compileInfo = context_->GetCompileInfo<MuonBmmScaleAddCompileInfo>();
    if (compileInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    compileInfo_ = *compileInfo;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::ReadTensorInfo()
{
    const auto* x1Shape = context_->GetInputShape(X1_INDEX);
    const auto* x2Shape = context_->GetInputShape(X2_INDEX);
    const auto* biasShape = context_->GetInputShape(BIAS_INDEX);
    const auto* yShape = context_->GetOutputShape(Y_INDEX);
    if (x1Shape == nullptr || x2Shape == nullptr || biasShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto x1 = x1Shape->GetStorageShape();
    const auto x2 = x2Shape->GetStorageShape();
    const auto bias = biasShape->GetStorageShape();
    const auto y = yShape->GetStorageShape();
    if (x1.GetDimNum() != EXPECTED_RANK || x2.GetDimNum() != EXPECTED_RANK || bias.GetDimNum() != EXPECTED_RANK ||
        y.GetDimNum() != EXPECTED_RANK) {
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = x1.GetDim(BATCH_DIM);
    const int64_t m = x1.GetDim(M_DIM);
    const int64_t k = x1.GetDim(X1_K_DIM);
    const int64_t n = x2.GetDim(N_DIM);
    if (batch <= 0 || m <= 0 || n <= 0 || k <= 0 || x2.GetDim(BATCH_DIM) != x1.GetDim(BATCH_DIM) ||
        x2.GetDim(X2_K_DIM) != x1.GetDim(X1_K_DIM) || bias.GetDim(BATCH_DIM) != x1.GetDim(BATCH_DIM) ||
        bias.GetDim(M_DIM) != x1.GetDim(M_DIM) || bias.GetDim(N_DIM) != x2.GetDim(N_DIM) ||
        y.GetDim(BATCH_DIM) != bias.GetDim(BATCH_DIM) || y.GetDim(M_DIM) != bias.GetDim(M_DIM) ||
        y.GetDim(N_DIM) != bias.GetDim(N_DIM)) {
        return ge::GRAPH_FAILED;
    }
    batch_ = static_cast<uint64_t>(batch);
    m_ = static_cast<uint64_t>(m);
    k_ = static_cast<uint64_t>(k);
    n_ = static_cast<uint64_t>(n);
    uint64_t product = 0;
    uint64_t shapeBytes = 0;
    if (!CheckedMul(batch_, m_, product) || !CheckedMul(product, k_, shapeBytes) ||
        !CheckedMul(shapeBytes, sizeof(uint16_t), shapeBytes) || !CheckedMul(batch_, k_, product) ||
        !CheckedMul(product, n_, shapeBytes) || !CheckedMul(shapeBytes, sizeof(uint16_t), shapeBytes) ||
        !CheckedMul(batch_, m_, product) || !CheckedMul(product, n_, shapeBytes) ||
        !CheckedMul(shapeBytes, sizeof(uint16_t), shapeBytes)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::ReadAttrs()
{
    const auto* attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const float* alpha = attrs->GetAttrPointer<float>(ALPHA_ATTR_INDEX);
    const float* beta = attrs->GetAttrPointer<float>(BETA_ATTR_INDEX);
    const bool* hasBeta = attrs->GetAttrPointer<bool>(HAS_BETA_ATTR_INDEX);
    if (alpha == nullptr || beta == nullptr || hasBeta == nullptr) {
        return ge::GRAPH_FAILED;
    }
    alpha_ = *alpha;
    beta_ = *beta;
    hasBeta_ = *hasBeta;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::CheckTensorInfo()
{
    if (!IsBf16(context_, X1_INDEX) || !IsBf16(context_, X2_INDEX) || !IsBf16(context_, BIAS_INDEX) ||
        !IsOutputBf16Nd(context_)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::CheckPlatform()
{
    if (compileInfo_.npuArch != NpuArch::DAV_3510 || compileInfo_.aicNum == 0 || compileInfo_.aivNum == 0 ||
        compileInfo_.aivNum != 2U * compileInfo_.aicNum) {
        return ge::GRAPH_FAILED;
    }
    if (compileInfo_.supportBf16Mmad == false || compileInfo_.supportL0cToAiv == false ||
        compileInfo_.supportMixAic1To2 == false || compileInfo_.aivLocalSize < AIV_REQUIRED ||
        compileInfo_.l1Size == 0 || compileInfo_.l0ASize == 0 || compileInfo_.l0BSize == 0 ||
        compileInfo_.l0CSize == 0) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::CalculateMBlock()
{
    const uint64_t nBlockNum = CeilDiv(n_, N_TILE);
    uint64_t outerParallel = 0;
    if (!CheckedMul(batch_, std::max<uint64_t>(nBlockNum, 1), outerParallel) || outerParallel == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t minMBlockNum = CeilDiv(m_, M_TILE_MAX);
    const uint64_t targetMBlockNum = std::max<uint64_t>(
        minMBlockNum, CeilDiv(static_cast<uint64_t>(std::max<uint32_t>(compileInfo_.aicNum, 1)), outerParallel));
    mTile_ = ChooseMTile(m_, targetMBlockNum);
    if (mTile_ == 0 || mTile_ > M_TILE_MAX || IsOverCapacity(compileInfo_, mTile_)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::CalculateTaskInfo()
{
    const uint64_t mBlockNum64 = CeilDiv(m_, mTile_);
    const uint64_t nBlockNum64 = CeilDiv(n_, N_TILE);
    uint64_t taskNum = 0;
    uint64_t blockProduct = 0;
    if (!CheckedMul(batch_, mBlockNum64, blockProduct) || !CheckedMul(blockProduct, nBlockNum64, taskNum) ||
        mBlockNum64 > std::numeric_limits<uint32_t>::max() || nBlockNum64 > std::numeric_limits<uint32_t>::max() ||
        taskNum == 0) {
        return ge::GRAPH_FAILED;
    }
    mBlockNum_ = static_cast<uint32_t>(mBlockNum64);
    nBlockNum_ = static_cast<uint32_t>(nBlockNum64);
    taskNum_ = taskNum;
    activeCoreNum_ = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::CalculateAsw()
{
    const uint32_t coreNum = std::max<uint32_t>(compileInfo_.aicNum, 1);
    const uint64_t total = taskNum_;
    activeCoreNum_ = static_cast<uint32_t>(std::min<uint64_t>(coreNum, total));
    const uint64_t rounds = CeilDiv(total, activeCoreNum_);
    if (rounds == 0 || rounds > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    roundNum_ = static_cast<uint32_t>(rounds);
    aswWindowLen_ = GetAswWindowLen(coreNum);
    return activeCoreNum_ == 0 || roundNum_ == 0 ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::CommitTiling()
{
    tilingData_.batch = batch_;
    tilingData_.m = m_;
    tilingData_.n = n_;
    tilingData_.k = k_;
    tilingData_.taskNum = taskNum_;
    tilingData_.coreNum = compileInfo_.aicNum;
    tilingData_.activeCoreNum = activeCoreNum_;
    tilingData_.roundNum = roundNum_;
    tilingData_.batchSplit = BATCH_SPLIT;
    tilingData_.mBlockNum = mBlockNum_;
    tilingData_.nBlockNum = nBlockNum_;
    tilingData_.mTile = mTile_;
    tilingData_.nTile = N_TILE;
    tilingData_.kL1Tile = K_L1_TILE;
    tilingData_.kL0Tile = K_L0_TILE;
    tilingData_.cubeMAlign = CUBE_M_ALIGN;
    tilingData_.cubeNAlign = CUBE_N_ALIGN;
    tilingData_.cubeKAlign = CUBE_K_ALIGN;
    tilingData_.fixpipeMAlign = FIXPIPE_M_ALIGN;
    tilingData_.fixpipeNAlign = FIXPIPE_N_ALIGN;
    tilingData_.l0ABufNum = L0A_BUF_NUM;
    tilingData_.l0BBufNum = L0B_BUF_NUM;
    tilingData_.epilogueBufNum = EPILOGUE_BUF_NUM;
    tilingData_.aswWindowLen = aswWindowLen_;
    tilingData_.scheduleReserved = 0;
    tilingData_.hasBeta = hasBeta_ ? 1U : 0U;
    tilingData_.epilogueMode = hasBeta_ ? EPILOGUE_MODE_HAS_BETA : EPILOGUE_MODE_NO_BETA;
    tilingData_.alpha = alpha_;
    tilingData_.beta = hasBeta_ ? beta_ : 1.0F;

    auto* raw = context_->GetRawTilingData();
    if (raw == nullptr || raw->GetCapacity() < sizeof(MuonBmmScaleAddTilingData)) {
        return ge::GRAPH_FAILED;
    }
    if (memcpy_s(raw->GetData(), raw->GetCapacity(), &tilingData_, sizeof(tilingData_)) != EOK) {
        return ge::GRAPH_FAILED;
    }
    raw->SetDataSize(sizeof(tilingData_));
    context_->SetBlockDim(activeCoreNum_);
    ASCENDC_TPL_SEL_PARAM(context_, hasBeta_ ? MUON_BMM_SCALE_ADD_HAS_BETA : MUON_BMM_SCALE_ADD_NO_BETA);
    auto* workspaces = context_->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = WORKSPACE_SIZE;
    OP_LOGI(context_->GetNodeName(),
            "MuonBmmScaleAdd tiling: B=%lu M=%lu N=%lu K=%lu core=%u active=%u task=%lu round=%u "
            "tile=(%u,%u,%u,%u) block=(%u,%u) window=%u hasBeta=%u",
            batch_, m_, n_, k_, tilingData_.coreNum, activeCoreNum_, taskNum_, roundNum_, mTile_, N_TILE, K_L1_TILE,
            K_L0_TILE, mBlockNum_, nBlockNum_, aswWindowLen_, tilingData_.hasBeta);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::DoTiling()
{
    if (CheckContext() != ge::GRAPH_SUCCESS || ReadTensorInfo() != ge::GRAPH_SUCCESS ||
        ReadAttrs() != ge::GRAPH_SUCCESS || CheckTensorInfo() != ge::GRAPH_SUCCESS ||
        CheckPlatform() != ge::GRAPH_SUCCESS || CalculateMBlock() != ge::GRAPH_SUCCESS ||
        CalculateTaskInfo() != ge::GRAPH_SUCCESS || CalculateAsw() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return CommitTiling();
}

ge::graphStatus TilingForMuonBmmScaleAdd(gert::TilingContext* context)
{
    MuonBmmScaleAddTiling tiling(context);
    return tiling.DoTiling();
}

ge::graphStatus TilingPrepareForMuonBmmScaleAdd(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* compileInfo = context->GetCompiledInfo<MuonBmmScaleAddCompileInfo>();
    if (compileInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->socVersion = platform.GetSocVersion();
    compileInfo->npuArch = platform.GetCurNpuArch();
    compileInfo->aicNum = platform.GetCoreNumAic();
    compileInfo->aivNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfo->l1Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfo->l0ASize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfo->l0BSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfo->l0CSize);
    compileInfo->aivLocalSize = AIV_LOCAL_SIZE;
    // The V1 kernel is compiled only for DAV_3510 BF16 MMAD/L0C-to-AIV.
    compileInfo->supportBf16Mmad = true;
    compileInfo->supportL0cToAiv = true;
    compileInfo->supportMixAic1To2 = true;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MuonBmmScaleAdd)
    .Tiling(TilingForMuonBmmScaleAdd)
    .TilingParse<MuonBmmScaleAddCompileInfo>(TilingPrepareForMuonBmmScaleAdd);

} // namespace muon_bmm_scale_add
} // namespace optiling
