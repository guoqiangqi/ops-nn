/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp
 * \brief fused_linear_cross_entropy_loss_grad A5（arch35）host tiling 实现。
 *
 * 流程（DESIGN.md §3.4）：
 *   1. 输入读取（shape/dtype 全部取自输入 desc，不重新推导；V<128 / labelSmoothing≠0 /
 *      可选输入组合非法由共享 op_api 层拦截，本层不重复校验）；
 *   2. 模式判定：softmaxOptional 非空 → highPerf；为空 → memSave（迭代二交付，本迭代显式报错）；
 *   3. TilingKey：ASCENDC_TPL_SEL_PARAM 按 T_IDX→T_IN→MODE 声明顺序编码（KEY=mode×4+inDtype×2+idxDtype）；
 *   4. 平台参数运行期获取（PlatformAscendC：AIC/AIV 核数，禁硬编码）；
 *   5. GEMM tiling（MatmulApiTiling，逐 GEMM 独立 SetShape/GetTiling + 多核切分扩展：
 *      totalBlock < 核数时交替对半缩小 singleCoreM/N，16 对齐、不小于 base，随后以收缩后
 *      tile 尺寸重跑 SetShape/GetTiling 使 M/N/Ka/Kb 与单核 tile 一致——api-matmul 检查清单）；
 *   6. Vector/stripe tiling（自研：rb=16、cb 自适应 16 对齐）；
 *   7. 多核任务映射（连续分块，kernel 侧按计数推导）；
 *   8. workspace 动态计算（U 全量 + 省显存 logits 双缓冲（本迭代 0）+ 系统工作空间）。
 *
 * 迭代一交付范围（PLAN.md）：highPerf × fp16 × int64 单主线模板（KEY=0）；其他 dtype 组合与
 * memSave 模式显式报错返回，随迭代二/三扩展。
 */

#include "fused_linear_cross_entropy_loss_grad_tiling_arch35.h"
#include <map>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/matrix/matmul_tiling.h"

using namespace ge;

namespace {

constexpr size_t FLCEG_INPUT_GRAD_IDX = 0;     // grad
constexpr size_t FLCEG_INPUT_IDX = 1;          // input
constexpr size_t FLCEG_WEIGHT_IDX = 2;         // weight
constexpr size_t FLCEG_MASK_IDX = 3;           // target_mask
constexpr size_t FLCEG_TARGET_IDX = 4;        // masked_target
constexpr size_t FLCEG_LOGITS_MAX_IDX = 5;     // logits_max（optional）
constexpr size_t FLCEG_SUM_EXP_IDX = 6;        // sum_expLogits（optional）
constexpr size_t FLCEG_SOFTMAX_IDX = 7;        // softmax（optional，模式判定开关）

constexpr uint64_t SYS_WORKSPACE_BYTES = 16 * 1024 * 1024;  // MIX/KFC 系统工作空间（仓先例口径）
constexpr uint32_t ALIGN_16 = 16;
constexpr uint32_t ALIGN_32B = 32;
constexpr uint32_t VEC_BT_TILE = 16;      // rb：≤32（DAV_3510 2D strided blockCount 隐式上限钳制）
constexpr uint32_t VEC_V_TILE_DEFAULT = 256;  // cb：迭代一保守值（MIX split-core 下与 Matmul shareUbSize 同池）

// MIX split-core 下 AIV UB 与 AIC Matmul 共享同一物理 UB 池（248KB/核）：
// 迭代一保守预算 in 2×16×256×4B=32KB + out 16KB + aux ~3KB ≈ 51KB，余量待 P-1 实测后扩满（迭代三）
constexpr uint32_t VEC_V_TILE_MAX = 256;

const std::map<ge::DataType, matmul_tiling::DataType> FLCEG_DTYPE_MAP = {
    {ge::DT_FLOAT16, matmul_tiling::DataType::DT_FLOAT16},
    {ge::DT_BF16, matmul_tiling::DataType::DT_BF16},
    {ge::DT_FLOAT, matmul_tiling::DataType::DT_FLOAT},
};

inline uint32_t CeilDivU32(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

inline uint32_t AlignUpU32(uint32_t a, uint32_t align)
{
    return (a + align - 1) / align * align;
}

inline int64_t AlignUp64(int64_t a, int64_t align)
{
    return (a + align - 1) / align * align;
}

// 多核切分扩展（api-matmul「多核切分扩展」）：totalBlock < targetCores 时交替对半缩小 singleCoreM/N，
// 保持 16 对齐且不低于 base；随后以收缩后 tile 重跑 GetTiling（M/N/Ka/Kb 与单核 tile 一致）
inline void ShrinkSingleCoreTile(uint32_t m, uint32_t n, uint32_t targetCores,
    matmul_tiling::MatmulApiTiling &mmTiling, AscendC::tiling::TCubeTiling &cubeTiling, uint32_t &outMCnt,
    uint32_t &outNCnt)
{
    uint32_t baseM = static_cast<uint32_t>(cubeTiling.baseM);
    uint32_t baseN = static_cast<uint32_t>(cubeTiling.baseN);
    uint32_t floorM = baseM > ALIGN_16 ? baseM : ALIGN_16;
    uint32_t floorN = baseN > ALIGN_16 ? baseN : ALIGN_16;
    uint32_t shrinkM = true;  // 交替开关：M→N→M…
    while (true) {
        const uint32_t mCnt = CeilDivU32(m, static_cast<uint32_t>(cubeTiling.singleCoreM));
        const uint32_t nCnt = CeilDivU32(n, static_cast<uint32_t>(cubeTiling.singleCoreN));
        if (mCnt * nCnt >= targetCores) {
            break;
        }
        uint32_t candidate = 0;
        bool canShrink = false;
        if (shrinkM) {
            candidate = AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreM) / 2, ALIGN_16);
            canShrink = candidate >= floorM && candidate < static_cast<uint32_t>(cubeTiling.singleCoreM);
        } else {
            candidate = AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreN) / 2, ALIGN_16);
            canShrink = candidate >= floorN && candidate < static_cast<uint32_t>(cubeTiling.singleCoreN);
        }
        if (canShrink) {
            if (shrinkM) {
                cubeTiling.singleCoreM = static_cast<int32_t>(candidate);
            } else {
                cubeTiling.singleCoreN = static_cast<int32_t>(candidate);
            }
        } else {
            // 当前方不可缩时尝试另一方；两方均不可缩则退出
            const bool otherM = !shrinkM;
            uint32_t otherCand = otherM ? AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreM) / 2, ALIGN_16)
                                        : AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreN) / 2, ALIGN_16);
            bool otherCan = otherM ? (otherCand >= floorM && otherCand < static_cast<uint32_t>(cubeTiling.singleCoreM))
                                    : (otherCand >= floorN && otherCand < static_cast<uint32_t>(cubeTiling.singleCoreN));
            if (!otherCan) {
                break;
            }
            if (otherM) {
                cubeTiling.singleCoreM = static_cast<int32_t>(otherCand);
            } else {
                cubeTiling.singleCoreN = static_cast<int32_t>(otherCand);
            }
        }
        shrinkM = !shrinkM;
    }
    // 以收缩后 tile 尺寸重跑 tiling（api-matmul：GetTiling 后 M/N/Ka/Kb 须与单核 tile 一致）
    const int32_t tileM = cubeTiling.singleCoreM;
    const int32_t tileN = cubeTiling.singleCoreN;
    const int32_t orgK = cubeTiling.Ka;  // K 维不切分，保持原值
    mmTiling.SetShape(tileM, tileN, orgK);
    (void)mmTiling.GetTiling(cubeTiling);  // 失败时保持收缩前结果兜底，网格按当前 singleCore* 计算
    outMCnt = CeilDivU32(m, static_cast<uint32_t>(cubeTiling.singleCoreM));
    outNCnt = CeilDivU32(n, static_cast<uint32_t>(cubeTiling.singleCoreN));
}

}  // namespace

namespace optiling {

ge::graphStatus FusedLinearCrossEntropyLossGradTilingArch35(gert::TilingContext *context)
{
    // ── 1. 输入读取（shape/dtype 真值取自输入 desc；op_api 已完成参数校验）──
    auto inputShape = context->GetInputShape(FLCEG_INPUT_IDX)->GetOriginShape();
    auto weightShape = context->GetInputShape(FLCEG_WEIGHT_IDX)->GetOriginShape();
    const uint64_t bt = static_cast<uint64_t>(inputShape.GetDim(0));
    const uint64_t h = static_cast<uint64_t>(inputShape.GetDim(1));
    const uint64_t v = static_cast<uint64_t>(weightShape.GetDim(0));

    // ── 2. 模式判定（softmaxOptional 空与否；组合合法性由共享 op_api 拦截 161001）──
    auto softmaxTensor = context->GetOptionalInputTensor(FLCEG_SOFTMAX_IDX);
    if (softmaxTensor == nullptr) {
        OP_LOGE(context->GetNodeName(),
            "[flceg-arch35] memory-saving mode (softmax absent) is not supported in iteration 1; "
            "it will be delivered in iteration 2 (DESIGN.md section 7).");
        return ge::GRAPH_FAILED;
    }

    // ── 迭代一 dtype 交付范围：fp16 × int64（PLAN.md 迭代一主线；其余组合迭代二扩展）──
    const ge::DataType inDtype = context->GetInputTensor(FLCEG_INPUT_IDX)->GetDataType();
    const ge::DataType idxDtype = context->GetInputTensor(FLCEG_TARGET_IDX)->GetDataType();
    if (inDtype != ge::DT_FLOAT16 || idxDtype != ge::DT_INT64) {
        OP_LOGE(context->GetNodeName(),
            "[flceg-arch35] iteration 1 supports input=fp16 and masked_target=int64 only "
            "(got input dtype=%d, masked_target dtype=%d); full dtype matrix arrives in iteration 2.",
            static_cast<int32_t>(inDtype), static_cast<int32_t>(idxDtype));
        return ge::GRAPH_FAILED;
    }

    // ── 4. 平台参数（运行期动态获取，禁硬编码）──
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    const uint32_t blockDim = aicNum < aivNum ? aicNum : aivNum;  // MIX_AIC_1_1 核组数

    // ── 3. TilingKey（声明顺序 T_IDX→T_IN→MODE；KEY = mode×4 + inDtype×2 + idxDtype）──
    ASCENDC_TPL_SEL_PARAM(context, FLCEG_T_IDX_INT64, FLCEG_T_IN_FP16, FLCEG_MODE_HIGH_PERF);

    // ── tiling 数据填充（plain struct；共享注册 max_tiling_data_size=2048B，本结构 ≈ 700B）──
    FlcegTilingData *tilingData = context->GetTilingData<FlcegTilingData>();
    *tilingData = FlcegTilingData{};  // 整体清零：未用字段（fwdT/stripe 等）不残留脏数据
    tilingData->bt = static_cast<int64_t>(bt);
    tilingData->v = static_cast<int64_t>(v);
    tilingData->h = static_cast<int64_t>(h);
    tilingData->tilingKey = static_cast<uint32_t>(FLCEG_T_IDX_INT64 + FLCEG_T_IN_FP16 * 2 +
                                                  FLCEG_MODE_HIGH_PERF * 4);  // 运行期镜像
    tilingData->blockDim = blockDim;

    // ── 边界短路（BT=0 / H=0）：GEMM/Vector tiling 不参与，kernel 侧直走短路路径 ──
    if (bt == 0 || h == 0) {
        const int64_t wsUSize = 0;
        tilingData->wsUSize = wsUSize;
        tilingData->wsLogitsSize = 0;
        size_t *workspacesShort = context->GetWorkspaceSizes(1);
        workspacesShort[0] = SYS_WORKSPACE_BYTES + static_cast<size_t>(wsUSize);
        context->SetBlockDim(blockDim);
        OP_LOGI(context->GetNodeName(), "[flceg-arch35] short-circuit: bt=%lu, v=%lu, h=%lu, blockDim=%u.",
            bt, v, h, blockDim);
        return ge::GRAPH_SUCCESS;
    }

    // ── 5. GEMM tiling（dgrad：M=BT,N=H,K=V；wgrad：M=V,N=H,K=BT，transA）──
    auto fillGemmTiling = [&](matmul_tiling::MatmulApiTiling &mmTiling, bool transA, uint32_t m, uint32_t n,
                              uint32_t k, AscendC::tiling::TCubeTiling &cubeTiling, uint32_t &mCnt, uint32_t &nCnt,
                              int32_t &tailM, int32_t &tailN) -> bool {
        mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
            FLCEG_DTYPE_MAP.at(ge::DT_FLOAT16), transA);
        mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
            FLCEG_DTYPE_MAP.at(ge::DT_FLOAT16), false);
        mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
            FLCEG_DTYPE_MAP.at(ge::DT_FLOAT16));
        mmTiling.SetBias(false);
        mmTiling.SetBufferSpace(-1, -1, -1, -1);
        mmTiling.SetShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
        if (mmTiling.GetTiling(cubeTiling) == -1) {
            return false;
        }
        ShrinkSingleCoreTile(m, n, blockDim, mmTiling, cubeTiling, mCnt, nCnt);
        const uint32_t scM = static_cast<uint32_t>(cubeTiling.singleCoreM);
        const uint32_t scN = static_cast<uint32_t>(cubeTiling.singleCoreN);
        tailM = static_cast<int32_t>(m - (mCnt - 1) * scM);
        tailN = static_cast<int32_t>(n - (nCnt - 1) * scN);
        return true;
    };

    {
        matmul_tiling::MatmulApiTiling mmTiling;
        if (!fillGemmTiling(mmTiling, false, static_cast<uint32_t>(bt), static_cast<uint32_t>(h),
            static_cast<uint32_t>(v), tilingData->dgradT, tilingData->dgradMIdxCnt, tilingData->dgradNIdxCnt,
            tilingData->dgradTailM, tilingData->dgradTailN)) {
            OP_LOGE(context->GetNodeName(), "[flceg-arch35] dgrad MatmulApiTiling failed.");
            return ge::GRAPH_FAILED;
        }
    }
    {
        matmul_tiling::MatmulApiTiling mmTiling;
        if (!fillGemmTiling(mmTiling, true, static_cast<uint32_t>(v), static_cast<uint32_t>(h),
            static_cast<uint32_t>(bt), tilingData->wgradT, tilingData->wgradMIdxCnt, tilingData->wgradNIdxCnt,
            tilingData->wgradTailM, tilingData->wgradTailN)) {
            OP_LOGE(context->GetNodeName(), "[flceg-arch35] wgrad MatmulApiTiling failed.");
            return ge::GRAPH_FAILED;
        }
    }
    tilingData->dgradBlockCnt = tilingData->dgradMIdxCnt * tilingData->dgradNIdxCnt;
    tilingData->wgradBlockCnt = tilingData->wgradMIdxCnt * tilingData->wgradNIdxCnt;

    // fwd/stripe 字段：高性能模式置 0（省显存模式迭代二启用）
    tilingData->stripeRows = 0;
    tilingData->stripeCnt = 0;
    tilingData->stripeTailRows = 0;
    tilingData->fwdMBlocksPerStripe = 0;

    // ── 6. Vector/stripe tiling（自研）──
    const uint32_t rb = VEC_BT_TILE;
    uint32_t cb = AlignUpU32(static_cast<uint32_t>(v) < VEC_V_TILE_MAX ? static_cast<uint32_t>(v) : VEC_V_TILE_MAX,
        ALIGN_16);
    if (cb == 0) {
        cb = ALIGN_16;
    }
    tilingData->vecBtTile = rb;
    tilingData->vecVTile = cb;
    tilingData->vecRowCnt = CeilDivU32(static_cast<uint32_t>(bt), rb);
    tilingData->vecRowTail = static_cast<uint32_t>(bt) - (tilingData->vecRowCnt - 1) * rb;
    tilingData->vecColCnt = CeilDivU32(static_cast<uint32_t>(v), cb);
    tilingData->vecColTail = static_cast<uint32_t>(v) - (tilingData->vecColCnt - 1) * cb;
    tilingData->vecTileCnt = tilingData->vecRowCnt * tilingData->vecColCnt;

    // ── 8. workspace（动态计算）：U 全量（inDtype 2B）+ 省显存 logits 双缓冲（本迭代 0）──
    const int64_t wsUSize = bt == 0 ? 0 : AlignUp64(static_cast<int64_t>(bt) * static_cast<int64_t>(v) * 2, ALIGN_32B);
    tilingData->wsUSize = wsUSize;
    tilingData->wsLogitsSize = 0;

    size_t *workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = SYS_WORKSPACE_BYTES + static_cast<size_t>(wsUSize);

    context->SetBlockDim(blockDim);
    OP_LOGI(context->GetNodeName(),
        "[flceg-arch35] highPerf mainline: bt=%lu, v=%lu, h=%lu, blockDim=%u(aic=%u, aiv=%u), "
        "dgradGrid=%ux%u(scM=%d, scN=%d), wgradGrid=%ux%u(scM=%d, scN=%d), vec rb=%u cb=%u tiles=%u, wsU=%ldB.",
        bt, v, h, blockDim, aicNum, aivNum, tilingData->dgradMIdxCnt, tilingData->dgradNIdxCnt,
        tilingData->dgradT.singleCoreM, tilingData->dgradT.singleCoreN, tilingData->wgradMIdxCnt,
        tilingData->wgradNIdxCnt, tilingData->wgradT.singleCoreM, tilingData->wgradT.singleCoreN, rb, cb,
        tilingData->vecTileCnt, static_cast<long>(wsUSize));
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling
