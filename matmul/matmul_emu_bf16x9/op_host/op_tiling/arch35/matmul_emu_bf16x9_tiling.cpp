/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "matmul_emu_bf16x9_tiling.h"
#include "matmul_emu_bf16x9_tiling_key.h"
#include "error_util.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "op_common/op_host/util/op_const_def.h"

namespace {
static constexpr uint32_t INDEX_X = 0;
static constexpr uint32_t INDEX_W = 1;
static constexpr uint32_t INDEX_BIAS = 2;
static constexpr uint32_t INDEX_Y = 0;
static constexpr uint32_t INDEX_ATTR_TRANS_X = 0;
static constexpr uint32_t INDEX_ATTR_TRANS_W = 1;
static constexpr uint64_t NUM_TWO = 2UL;
static constexpr uint64_t ALIGN_EIGHT = 8UL; // 32B fp32 行对齐
static constexpr uint64_t BASIC_BLOCK_SIZE_16 = 16UL;
// 片上预算上限 (emu_wks_layout.h): baseM*baseN <= 16384 (L0C 4 桶 fp32),
// 片上预算 (emu_wks_layout.h): L0C 4 桶约束 baseM*baseN <= 16384 (128*128 顶格),
// L0A/L0B 只约束 KL0 拍, baseK 由 L1 双缓冲约束
static constexpr uint64_t BASE_M_CAP = 128UL;
static constexpr uint64_t BASE_N_CAP = 128UL;
static constexpr uint64_t KL0 = 64UL; // Blaze EMU_WKS_KL0: L0 拍宽
static constexpr uint64_t L1_SIZE_BYTES = 512UL * 1024UL;
// 相对填充容忍度: 超过则收缩 tile (实测 N=192@128 填充 33% 收缩到 96 提速 18%,
// M=8000@128 填充 0.8% 保持大 tile 避免 tile 数膨胀的指令开销)
static constexpr uint64_t PAD_TOL_NUM = 1UL;
static constexpr uint64_t PAD_TOL_DEN = 8UL;
static constexpr uint64_t KSPLIT_AUTO_MAX = 8UL; // auto kSplit 上限 (与参考一致)
static constexpr uint64_t WORKSPACE_ALIGN = 512UL;

// M/N 边选型: 16 倍数候选 <= min(cap, ceil16(v)); 优先最大 tile, 相对填充
// 超过容忍度才收缩; 全部超限时取最小填充 (并列取大)。
uint64_t PickTileEdge(uint64_t v, uint64_t cap)
{
    const uint64_t capAlign = std::min(ops::CeilAlign(v, BASIC_BLOCK_SIZE_16), cap);
    uint64_t best = 0;
    uint64_t bestPad = UINT64_MAX;
    for (uint64_t b = capAlign; b >= BASIC_BLOCK_SIZE_16; b -= BASIC_BLOCK_SIZE_16) {
        const uint64_t pad = ops::CeilDiv(v, b) * b - v;
        if (pad * PAD_TOL_DEN <= v * PAD_TOL_NUM) {
            return b; // 从大到小首个满足填充容忍度
        }
        if (pad < bestPad) {
            best = b;
            bestPad = pad;
        }
    }
    return best != 0 ? best : BASIC_BLOCK_SIZE_16;
}

// baseK 选型: 候选 = {16 倍数 <= KL0} U {KL0 倍数} (后者保证 L0 拍无尾拍, 实测
// baseK=160 的 64+64+32 拍型比 128 慢 4%); 受 L1 双缓冲预算 (6+6 段槽 bf16)
// 过滤; 优先整除 K 的最大候选, 否则最小填充 (并列取大)。
uint64_t PickBaseK(uint64_t k, uint64_t baseM, uint64_t baseN)
{
    const uint64_t l1CapElems = L1_SIZE_BYTES / (6UL * (baseM + baseN) * 2UL);
    const uint64_t kCeil = ops::CeilAlign(k, BASIC_BLOCK_SIZE_16);
    uint64_t best = 0;
    uint64_t bestPad = UINT64_MAX;
    for (uint64_t b = BASIC_BLOCK_SIZE_16; b <= l1CapElems; b += BASIC_BLOCK_SIZE_16) {
        const bool fullBeats = (b <= KL0) || (b % KL0 == 0UL);
        if (!fullBeats || b > kCeil) {
            continue;
        }
        const uint64_t pad = ops::CeilDiv(k, b) * b - k;
        if (pad == 0UL) {
            best = b; // 从小到大扫描, 整除候选取最大
            bestPad = 0UL;
            continue;
        }
        if (bestPad > 0UL && (pad < bestPad)) {
            best = b;
            bestPad = pad;
        }
    }
    return best != 0 ? best : BASIC_BLOCK_SIZE_16;
}
} // namespace

namespace optiling {
namespace matmul_emu_bf16x9 {

bool MatmulEmuBf16x9Tiling::IsCapable()
{
    // 3510: AIC:AIV = 1:2, 全部 AIC 参与 (SyncAll 全核屏障)
    if (aicNum_ == 0 || aivNum_ != aicNum_ * NUM_TWO) {
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                              "MatmulEmuBf16x9 is only supported for aicNum:aivNum=1:2, aicNum=%lu, aivNum=%lu",
                              aicNum_, aivNum_);
        return false;
    }
    return true;
}

ge::graphStatus MatmulEmuBf16x9Tiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "platformInfo is null"),
                    return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    OP_TILING_CHECK(
        npuArch != NpuArch::DAV_3510,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                              "MatmulEmuBf16x9 only supports Ascend950 and Ascend350, current npuArch is %u",
                              static_cast<uint32_t>(npuArch)),
        return ge::GRAPH_FAILED);
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    return ge::GRAPH_SUCCESS;
}

// ====== Extract phases ======

ge::graphStatus MatmulEmuBf16x9Tiling::ExtractAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "attrs is null"),
                    return ge::GRAPH_FAILED);

    const bool* transXPtr = attrs->GetAttrPointer<bool>(INDEX_ATTR_TRANS_X);
    transX_ = (transXPtr != nullptr) ? *transXPtr : false;
    const bool* transWPtr = attrs->GetAttrPointer<bool>(INDEX_ATTR_TRANS_W);
    transW_ = (transWPtr != nullptr) ? *transWPtr : false;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MatmulEmuBf16x9Tiling::ExtractShape()
{
    auto xShape = context_->GetInputShape(INDEX_X)->GetOriginShape();
    auto wShape = context_->GetInputShape(INDEX_W)->GetOriginShape();

    // x 存储 (k, m) 表示逻辑 A (m, k); w 存储 (n, k) 表示逻辑 B (k, n)
    m_ = transX_ ? static_cast<uint64_t>(xShape.GetDim(1)) : static_cast<uint64_t>(xShape.GetDim(0));
    k_ = transX_ ? static_cast<uint64_t>(xShape.GetDim(0)) : static_cast<uint64_t>(xShape.GetDim(1));
    n_ = transW_ ? static_cast<uint64_t>(wShape.GetDim(0)) : static_cast<uint64_t>(wShape.GetDim(1));

    hasBias_ = context_->GetOptionalInputDesc(INDEX_BIAS) != nullptr;
    return ge::GRAPH_SUCCESS;
}

// ====== Validate phases ======

ge::graphStatus MatmulEmuBf16x9Tiling::ValidateDtype() const
{
    ge::DataType dtypeX = context_->GetInputDesc(INDEX_X)->GetDataType();
    ge::DataType dtypeW = context_->GetInputDesc(INDEX_W)->GetDataType();
    ge::DataType dtypeY = context_->GetOutputDesc(INDEX_Y)->GetDataType();
    OP_TILING_CHECK(
        dtypeX != ge::DT_FLOAT || dtypeW != ge::DT_FLOAT || dtypeY != ge::DT_FLOAT,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                              "MatmulEmuBf16x9 only supports FP32 input and FP32 output, "
                              "got x=%d, w=%d, y=%d",
                              static_cast<int32_t>(dtypeX), static_cast<int32_t>(dtypeW), static_cast<int32_t>(dtypeY)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MatmulEmuBf16x9Tiling::ValidateFormat() const
{
    auto formatX = ge::GetPrimaryFormat(context_->GetInputDesc(INDEX_X)->GetStorageFormat());
    auto formatW = ge::GetPrimaryFormat(context_->GetInputDesc(INDEX_W)->GetStorageFormat());
    auto formatY = ge::GetPrimaryFormat(context_->GetOutputDesc(INDEX_Y)->GetStorageFormat());
    OP_TILING_CHECK(formatX != ge::FORMAT_ND || formatW != ge::FORMAT_ND || formatY != ge::FORMAT_ND,
                    CUBE_INNER_ERR_REPORT(
                        context_->GetNodeName(), "MatmulEmuBf16x9 only supports ND format, got x=%d, w=%d, y=%d",
                        static_cast<int32_t>(formatX), static_cast<int32_t>(formatW), static_cast<int32_t>(formatY)),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MatmulEmuBf16x9Tiling::ValidateShape() const
{
    auto xShape = context_->GetInputShape(INDEX_X)->GetOriginShape();
    auto wShape = context_->GetInputShape(INDEX_W)->GetOriginShape();
    // 仅支持2维
    OP_TILING_CHECK(xShape.GetDimNum() != NUM_TWO || wShape.GetDimNum() != NUM_TWO,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "all inputs must be 2D"), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(m_ == 0 || m_ > static_cast<uint64_t>(INT32_MAX) || n_ == 0 ||
                        n_ > static_cast<uint64_t>(INT32_MAX) || k_ == 0 || k_ > static_cast<uint64_t>(INT32_MAX),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "m, k, n of x, w must be within the range (0, INT32_MAX], "
                                          "got m=%lu, k=%lu, n=%lu",
                                          m_, k_, n_),
                    return ge::GRAPH_FAILED);

    // 32B DMA 行对齐约束 (fp32 行 8 倍数)
    OP_TILING_CHECK(m_ % ALIGN_EIGHT != 0 || n_ % ALIGN_EIGHT != 0 || k_ % ALIGN_EIGHT != 0,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "m, k, n must be multiples of 8 (32B row alignment), "
                                          "got m=%lu, k=%lu, n=%lu",
                                          m_, k_, n_),
                    return ge::GRAPH_FAILED);

    uint64_t wK = transW_ ? static_cast<uint64_t>(wShape.GetDim(1)) : static_cast<uint64_t>(wShape.GetDim(0));
    OP_TILING_CHECK(k_ != wK, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "x K(%lu) must match w K(%lu)", k_, wK),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ====== Input null-check ======

ge::graphStatus MatmulEmuBf16x9Tiling::ValidateInputsNotNull()
{
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(INDEX_X));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(INDEX_X));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(INDEX_W));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(INDEX_W));
    if (context_->GetOptionalInputDesc(INDEX_BIAS) != nullptr) {
        OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(INDEX_BIAS));
    }
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetOutputDesc(INDEX_Y));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetOutputShape(INDEX_Y));
    return ge::GRAPH_SUCCESS;
}

// ====== Tiling calculation phases ======

void MatmulEmuBf16x9Tiling::CalcBase()
{
    // tile 几何按整除关系自适应 (实测依据见 PickTileEdge/PickBaseK 注释):
    //   M/N: 大 tile 优先, 相对填充 > 1/8 才收缩
    //   K:   整除优先 + 无尾拍候选集, L1 双缓冲预算过滤
    baseM_ = PickTileEdge(m_, BASE_M_CAP);
    baseN_ = PickTileEdge(n_, BASE_N_CAP);
    baseK_ = PickBaseK(k_, baseM_, baseN_);
}

// Auto kSplit: if the output tile count can't fill all AIC cores, split K
// to create more gemm work units. Reference auto strategy + kernel clamp:
//   kSplit = clamp(aicNum / cTileCnt, 1, min(numKT / 2, 8))
// (measured: 1024x256x4096 with kSplit=2 from 16 to 32 units, -40% time;
//  256x256x256 with kSplit=4 from 4 to 32 units, -60% time)
void MatmulEmuBf16x9Tiling::CalcKSplit()
{
    const uint64_t numMT = ops::CeilDiv(m_, baseM_);
    const uint64_t numNT = ops::CeilDiv(n_, baseN_);
    const uint64_t numKT = ops::CeilDiv(k_, baseK_);
    const uint64_t cTileCnt = numMT * numNT;
    kSplit_ = 1UL;
    if (cTileCnt > 0UL && cTileCnt < aicNum_) {
        const uint64_t target = aicNum_ / cTileCnt;
        if (target > 1UL) {
            const uint64_t ksMax = std::min(numKT / 2UL, KSPLIT_AUTO_MAX);
            kSplit_ = std::min(target, ksMax);
        }
    }
    if (kSplit_ < 1UL) {
        kSplit_ = 1UL;
    }
}

// 工作区字节数 (镜像 EmuWksBytes: bf16 分量区 + fp32 4 桶累加区)
uint64_t MatmulEmuBf16x9Tiling::CalcWorkspaceBytes() const
{
    const uint64_t numMT = ops::CeilDiv(m_, baseM_);
    const uint64_t numKT = ops::CeilDiv(k_, baseK_);
    const uint64_t numNT = ops::CeilDiv(n_, baseN_);
    const uint64_t aTileCnt = numMT * numKT;
    const uint64_t bTileCnt = numKT * numNT;
    const uint64_t cTileCnt = numMT * numNT;
    const uint64_t teA = baseM_ * baseK_;
    const uint64_t teB = baseK_ * baseN_;
    const uint64_t teC = baseM_ * baseN_;
    const uint64_t kLen = ops::CeilDiv(numKT, kSplit_);
    const uint64_t gCnt = ops::CeilDiv(numKT, kLen);
    const uint64_t compBytes = (3UL * aTileCnt * teA + 3UL * bTileCnt * teB) * 2UL;
    const uint64_t accBytes = gCnt * cTileCnt * 4UL * teC * 4UL;
    return ops::CeilAlign(compBytes + accBytes, WORKSPACE_ALIGN);
}

void MatmulEmuBf16x9Tiling::SetTilingData()
{
    tilingData_.m = static_cast<uint32_t>(m_);
    tilingData_.n = static_cast<uint32_t>(n_);
    tilingData_.k = static_cast<uint32_t>(k_);
    tilingData_.baseM = static_cast<uint32_t>(baseM_);
    tilingData_.baseN = static_cast<uint32_t>(baseN_);
    tilingData_.baseK = static_cast<uint32_t>(baseK_);
    tilingData_.kSplit = static_cast<uint32_t>(kSplit_);
    tilingData_.singleKT = 0U;
    tilingData_.waves = 1U;
    tilingData_.numAic = static_cast<uint32_t>(aicNum_);
    tilingData_.aivLanes = static_cast<uint32_t>(aivNum_);
    tilingData_.transX = static_cast<uint8_t>(transX_);
    tilingData_.transW = static_cast<uint8_t>(transW_);
    tilingData_.hasBias = static_cast<uint8_t>(hasBias_);

    MatmulEmuBf16x9TilingKey tilingKeyObj;
    tilingKeyObj.SetTrans(transX_, transW_);
    tilingKey_ = tilingKeyObj.GetTilingKey();
}

// ====== GetShapeAttrsInfo: orchestrates extract + validate phases ======

ge::graphStatus MatmulEmuBf16x9Tiling::GetShapeAttrsInfo()
{
    if (ValidateInputsNotNull() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ExtractAttrs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ExtractShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateDtype() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateFormat() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ====== DoOpTiling: orchestrates all tiling calculation phases ======

ge::graphStatus MatmulEmuBf16x9Tiling::DoOpTiling()
{
    CalcBase();
    CalcKSplit();
    workspaceBytes_ = CalcWorkspaceBytes();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MatmulEmuBf16x9Tiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t MatmulEmuBf16x9Tiling::GetTilingKey() const { return tilingKey_; }

ge::graphStatus MatmulEmuBf16x9Tiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus MatmulEmuBf16x9Tiling::PostTiling()
{
    size_t sizeTilingData = sizeof(MatmulEmuBf16x9TilingData);
    OP_TILING_CHECK(sizeTilingData % sizeof(uint64_t) != 0,
                    OP_LOGE(context_->GetNodeName(), "tiling data size[%zu] is not aligned to 8", sizeTilingData),
                    return ge::GRAPH_FAILED);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    context_->GetRawTilingData()->SetDataSize(sizeTilingData);
    // MIX 1 AIC : 2 AIV, blockDim 为 AIC 数 (AIV lanes 由 tiling 下发)
    context_->SetBlockDim(tilingData_.numAic);

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspaces == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "workspaces is null"),
                    return ge::GRAPH_FAILED);
    workspaces[0] = workspaceBytes_;

    auto tilingPtr = static_cast<MatmulEmuBf16x9TilingData*>(context_->GetRawTilingData()->GetData());
    *tilingPtr = tilingData_;
    return ge::GRAPH_SUCCESS;
}

} // namespace matmul_emu_bf16x9
} // namespace optiling
