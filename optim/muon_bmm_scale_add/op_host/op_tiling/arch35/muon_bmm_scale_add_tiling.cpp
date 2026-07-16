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
#include <string>

#include "ascendc/host_api/tiling/template_argument.h"
#include "error_util.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace muon_bmm_scale_add {

using Ops::Base::CeilDiv;

namespace {

constexpr uint32_t CUBE_M_ALIGN = 16;
constexpr uint32_t CUBE_N_ALIGN = 16;
constexpr uint32_t CUBE_K_ALIGN = 32;
constexpr uint32_t FIXPIPE_M_ALIGN = 16;
constexpr uint32_t FIXPIPE_N_ALIGN = 16;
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
    // Keep the tile contract even for a one-row matrix; mValid carries the tail.
    const uint64_t minTile = MIN_M_TILE;
    const uint64_t maxTile = std::max<uint64_t>(MIN_M_TILE, std::min<uint64_t>(M_TILE_MAX, m));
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

ge::graphStatus MuonBmmScaleAddTiling::GetPlatformInfo()
{
    const auto* compileInfo = context_->GetCompileInfo<MuonBmmScaleAddCompileInfo>();
    OP_TILING_CHECK(compileInfo == nullptr, OP_LOGE(context_->GetNodeName(), "Compile info is null."),
                    return ge::GRAPH_FAILED);
    compileInfo_ = *compileInfo;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::GetShapeAttrsInfo()
{
    OP_TILING_CHECK(context_->GetRawTilingData() == nullptr,
                    OP_LOGE(context_->GetNodeName(), "Raw tiling data is null."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ReadTensorInfo() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "Failed to read or validate tensor shapes."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ReadAttrs() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "Failed to read operator attributes."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckTensorInfo() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "Failed to validate tensor dtype or format."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::ReadTensorInfo()
{
    const auto* x1Shape = context_->GetInputShape(X1_INDEX);
    const auto* x2Shape = context_->GetInputShape(X2_INDEX);
    const auto* biasShape = context_->GetInputShape(BIAS_INDEX);
    const auto* yShape = context_->GetOutputShape(Y_INDEX);
    OP_TILING_CHECK(x1Shape == nullptr || x2Shape == nullptr || biasShape == nullptr || yShape == nullptr,
                    OP_LOGE(context_->GetNodeName(), "The shape of x1, x2, bias, or y is null."),
                    return ge::GRAPH_FAILED);
    const auto x1 = x1Shape->GetStorageShape();
    const auto x2 = x2Shape->GetStorageShape();
    const auto bias = biasShape->GetStorageShape();
    const auto y = yShape->GetStorageShape();
    OP_TILING_CHECK(
        x1.GetDimNum() != EXPECTED_RANK || x2.GetDimNum() != EXPECTED_RANK || bias.GetDimNum() != EXPECTED_RANK ||
            y.GetDimNum() != EXPECTED_RANK,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            context_->GetNodeName(), "x1, x2, bias, y",
            (std::to_string(x1.GetDimNum()) + "D, " + std::to_string(x2.GetDimNum()) + "D, " +
             std::to_string(bias.GetDimNum()) + "D, " + std::to_string(y.GetDimNum()) + "D")
                .c_str(),
            "The dimensions of x1, x2, bias and y must all be 3D"),
        return ge::GRAPH_FAILED);
    const int64_t batch = x1.GetDim(BATCH_DIM);
    const int64_t m = x1.GetDim(M_DIM);
    const int64_t k = x1.GetDim(X1_K_DIM);
    const int64_t n = x2.GetDim(N_DIM);
    OP_TILING_CHECK(
        batch <= 0 || m <= 0 || n <= 0 || k <= 0,
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "batch, m, n, k",
            (std::to_string(batch) + ", " + std::to_string(m) + ", " + std::to_string(n) + ", " + std::to_string(k))
                .c_str(),
            "The values of batch, m, n and k must be positive"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        static_cast<uint64_t>(n) > std::numeric_limits<uint32_t>::max() ||
            static_cast<uint64_t>(k) > std::numeric_limits<uint32_t>::max(),
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "n, k", (std::to_string(n) + ", " + std::to_string(k)).c_str(),
            "The N and K dimensions must not exceed UINT32_MAX because the kernel uses uint32_t for these values"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        x2.GetDim(BATCH_DIM) != batch,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "x1, x2",
            (Ops::Base::ToString(x1) + ", " + Ops::Base::ToString(x2)).c_str(),
            "The batch dimensions of x1 and x2 must be equal"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        x2.GetDim(X2_K_DIM) != k,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "x1, x2",
            (Ops::Base::ToString(x1) + ", " + Ops::Base::ToString(x2)).c_str(),
            "The K dimension of x1 must equal the K dimension of x2"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        bias.GetDim(BATCH_DIM) != batch || bias.GetDim(M_DIM) != m || bias.GetDim(N_DIM) != n,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "x1, x2, bias",
            (Ops::Base::ToString(x1) + ", " + Ops::Base::ToString(x2) + ", " + Ops::Base::ToString(bias)).c_str(),
            "The shape of bias must be [batch, m, n] and match x1/x2"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        y.GetDim(BATCH_DIM) != batch || y.GetDim(M_DIM) != m || y.GetDim(N_DIM) != n,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "x1, x2, bias, y",
            (Ops::Base::ToString(x1) + ", " + Ops::Base::ToString(x2) + ", " + Ops::Base::ToString(bias) + ", " +
             Ops::Base::ToString(y))
                .c_str(),
            "The shape of y must be [batch, m, n] and match bias"),
        return ge::GRAPH_FAILED);
    batch_ = static_cast<uint64_t>(batch);
    m_ = static_cast<uint64_t>(m);
    k_ = static_cast<uint64_t>(k);
    n_ = static_cast<uint64_t>(n);
    uint64_t product = 0;
    uint64_t shapeBytes = 0;
    // 校验 x1、x2、bias/y 的 BF16 字节数计算，防止 uint64_t 乘法溢出。
    OP_TILING_CHECK(
        !CheckedMul(batch_, m_, product) || !CheckedMul(product, k_, shapeBytes) ||
            !CheckedMul(shapeBytes, sizeof(uint16_t), shapeBytes) || !CheckedMul(batch_, k_, product) ||
            !CheckedMul(product, n_, shapeBytes) || !CheckedMul(shapeBytes, sizeof(uint16_t), shapeBytes) ||
            !CheckedMul(batch_, m_, product) || !CheckedMul(product, n_, shapeBytes) ||
            !CheckedMul(shapeBytes, sizeof(uint16_t), shapeBytes),
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "batch, m, n, k",
            (std::to_string(batch_) + ", " + std::to_string(m_) + ", " + std::to_string(n_) + ", " +
             std::to_string(k_))
                .c_str(),
            "The BF16 tensor byte-size calculation overflows uint64_t"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::ReadAttrs()
{
    const auto* attrs = context_->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE(context_->GetNodeName(), "Operator attributes are null."),
                    return ge::GRAPH_FAILED);
    const float* alpha = attrs->GetAttrPointer<float>(ALPHA_ATTR_INDEX);
    const float* beta = attrs->GetAttrPointer<float>(BETA_ATTR_INDEX);
    OP_TILING_CHECK(alpha == nullptr || beta == nullptr,
                    OP_LOGE(context_->GetNodeName(), "The alpha or beta attribute is null."),
                    return ge::GRAPH_FAILED);
    alpha_ = *alpha;
    beta_ = *beta;
    needBetaMul_ = beta_ != 1.0F;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::CheckTensorInfo()
{
    OP_TILING_CHECK(!IsBf16(context_, X1_INDEX) || !IsBf16(context_, X2_INDEX) || !IsBf16(context_, BIAS_INDEX) ||
                        !IsOutputBf16Nd(context_),
                    OP_LOGE(context_->GetNodeName(), "x1, x2, bias and y must all use BF16 dtype and ND format."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool MuonBmmScaleAddTiling::IsCapable()
{
    if (compileInfo_.npuArch != NpuArch::DAV_3510 || compileInfo_.aicNum == 0 || compileInfo_.aivNum == 0 ||
        compileInfo_.aivNum != 2U * compileInfo_.aicNum) {
        return false;
    }
    if (compileInfo_.supportBf16Mmad == false || compileInfo_.supportL0cToAiv == false ||
        compileInfo_.supportMixAic1To2 == false || compileInfo_.aivLocalSize < AIV_REQUIRED ||
        compileInfo_.l1Size == 0 || compileInfo_.l0ASize == 0 || compileInfo_.l0BSize == 0 ||
        compileInfo_.l0CSize == 0) {
        return false;
    }
    return true;
}

ge::graphStatus MuonBmmScaleAddTiling::CalculateMBlock()
{
    const uint64_t nBlockNum = CeilDiv(n_, static_cast<uint64_t>(N_TILE));
    uint64_t outerParallel = 0;
    OP_TILING_CHECK(!CheckedMul(batch_, std::max<uint64_t>(nBlockNum, 1), outerParallel) || outerParallel == 0,
                    OP_LOGE(context_->GetNodeName(),
                            "Failed to calculate outer parallelism: batch=%lu, nBlockNum=%lu.", batch_, nBlockNum),
                    return ge::GRAPH_FAILED);
    const uint64_t minMBlockNum = CeilDiv(m_, static_cast<uint64_t>(M_TILE_MAX));
    const uint64_t targetMBlockNum = std::max<uint64_t>(
        minMBlockNum, CeilDiv(static_cast<uint64_t>(std::max<uint32_t>(compileInfo_.aicNum, 1)), outerParallel));
    mTile_ = ChooseMTile(m_, targetMBlockNum);
    OP_TILING_CHECK(mTile_ == 0 || mTile_ > M_TILE_MAX || IsOverCapacity(compileInfo_, mTile_),
                    OP_LOGE(context_->GetNodeName(),
                            "Invalid mTile=%u or insufficient L1/L0 capacity for the selected tile.", mTile_),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::CalculateTaskInfo()
{
    const uint64_t mBlockNum64 = CeilDiv(m_, static_cast<uint64_t>(mTile_));
    const uint64_t nBlockNum64 = CeilDiv(n_, static_cast<uint64_t>(N_TILE));
    uint64_t taskNum = 0;
    uint64_t blockProduct = 0;
    OP_TILING_CHECK(
        !CheckedMul(batch_, mBlockNum64, blockProduct) || !CheckedMul(blockProduct, nBlockNum64, taskNum) ||
            mBlockNum64 > std::numeric_limits<uint32_t>::max() ||
            nBlockNum64 > std::numeric_limits<uint32_t>::max() || taskNum == 0,
        OP_LOGE(context_->GetNodeName(),
                "Invalid task layout or overflow: batch=%lu, mBlockNum=%lu, nBlockNum=%lu, taskNum=%lu.", batch_,
                mBlockNum64, nBlockNum64, taskNum),
        return ge::GRAPH_FAILED);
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
    const uint64_t rounds = CeilDiv(total, static_cast<uint64_t>(activeCoreNum_));
    OP_TILING_CHECK(rounds == 0 || rounds > std::numeric_limits<uint32_t>::max(),
                    OP_LOGE(context_->GetNodeName(),
                            "Invalid ASW round count: taskNum=%lu, activeCoreNum=%u, roundNum=%lu.", total,
                            activeCoreNum_, rounds),
                    return ge::GRAPH_FAILED);
    roundNum_ = static_cast<uint32_t>(rounds);
    aswWindowLen_ = GetAswWindowLen(coreNum);
    OP_TILING_CHECK(activeCoreNum_ == 0 || roundNum_ == 0,
                    OP_LOGE(context_->GetNodeName(), "Invalid ASW scheduling result: activeCoreNum=%u, roundNum=%u.",
                            activeCoreNum_, roundNum_),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::DoOpTiling()
{
    OP_TILING_CHECK(CalculateMBlock() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "Failed to calculate M tiling."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CalculateTaskInfo() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "Failed to calculate task layout."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CalculateAsw() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "Failed to calculate ASW scheduling."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t MuonBmmScaleAddTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(needBetaMul_ ? MUON_BMM_SCALE_ADD_HAS_BETA : MUON_BMM_SCALE_ADD_NO_BETA);
}

ge::graphStatus MuonBmmScaleAddTiling::GetWorkspaceSize()
{
    workspaceSize_ = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddTiling::PostTiling()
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
    tilingData_.alpha = alpha_;
    tilingData_.beta = beta_;

    auto* raw = context_->GetRawTilingData();
    OP_TILING_CHECK(raw == nullptr, OP_LOGE(context_->GetNodeName(), "Raw tiling data is null in PostTiling."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(raw->GetData() == nullptr, OP_LOGE(context_->GetNodeName(), "Raw tiling data buffer is null."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(raw->GetCapacity() < sizeof(MuonBmmScaleAddTilingData),
                    OP_LOGE(context_->GetNodeName(), "Tiling data capacity %zu is smaller than required size %zu.",
                            raw->GetCapacity(), sizeof(MuonBmmScaleAddTilingData)),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(memcpy_s(raw->GetData(), raw->GetCapacity(), &tilingData_, sizeof(tilingData_)) != EOK,
                    OP_LOGE(context_->GetNodeName(), "Failed to copy MuonBmmScaleAddTilingData to the raw buffer."),
                    return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(tilingData_));
    context_->SetBlockDim(activeCoreNum_);
    auto* workspaces = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspaces == nullptr, OP_LOGE(context_->GetNodeName(), "Workspace size buffer is null."),
                    return ge::GRAPH_FAILED);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

void MuonBmmScaleAddTiling::DumpTilingInfo()
{
    OP_LOGI(context_->GetNodeName(),
            "MuonBmmScaleAdd tiling: B=%lu M=%lu N=%lu K=%lu core=%u active=%u task=%lu round=%u "
            "tile=(%u,%u,%u,%u) block=(%u,%u) window=%u needBetaMul=%u tilingKey=%lu",
            batch_, m_, n_, k_, tilingData_.coreNum, activeCoreNum_, taskNum_, roundNum_, mTile_, N_TILE, K_L1_TILE,
            K_L0_TILE, mBlockNum_, nBlockNum_, aswWindowLen_, needBetaMul_ ? 1U : 0U, context_->GetTilingKey());
}

ge::graphStatus TilingForMuonBmmScaleAdd(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr, OP_LOGE("MuonBmmScaleAdd", "Tiling context is null."),
                    return ge::GRAPH_FAILED);
    MuonBmmScaleAddTiling tiling(context);
    return tiling.DoTiling();
}

ge::graphStatus TilingPrepareForMuonBmmScaleAdd(gert::TilingParseContext* context)
{
    OP_TILING_CHECK(context == nullptr, OP_LOGE("MuonBmmScaleAdd", "Tiling parse context is null."),
                    return ge::GRAPH_FAILED);
    auto* platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, OP_LOGE(context->GetNodeName(), "Platform info is null."),
                    return ge::GRAPH_FAILED);
    auto* compileInfo = context->GetCompiledInfo<MuonBmmScaleAddCompileInfo>();
    OP_TILING_CHECK(compileInfo == nullptr, OP_LOGE(context->GetNodeName(), "Compiled info is null."),
                    return ge::GRAPH_FAILED);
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
