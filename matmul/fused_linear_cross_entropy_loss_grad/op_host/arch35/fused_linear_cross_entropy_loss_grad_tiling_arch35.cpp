/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp
 * \brief fused_linear_cross_entropy_loss_grad A5（arch35）host tiling 实现。
 *
 * 流程（DESIGN.md §3.4）：
 *   1. 输入读取（shape/dtype 全部取自输入 desc，不重新推导；V<128 / labelSmoothing≠0 /
 *      可选输入组合非法由共享 op_api 层拦截，本层不重复校验）；
 *   2. 模式判定：softmaxOptional 非空 → highPerf；为空 → memSave（logitsMax/sumExp 必填，
 *      组法由共享 op_api 拦截 161001）；
 *   3. TilingKey：ASCENDC_TPL_SEL_PARAM 按 T_IDX→T_IN→MODE 声明顺序编码（KEY=mode×4+inDtype×2+idxDtype），
 *      迭代二 8 组合全支持（fp16/bf16 × int64/int32 × 两模式）；
 *   4. 平台参数运行期获取（PlatformAscendC：AIC/AIV 核数，禁硬编码）；
 *   5. GEMM tiling（MatmulApiTiling，逐 GEMM 独立 SetShape/GetTiling + 多核切分扩展：
 *      totalBlock < 核数时交替对半缩小 singleCoreM/N，16 对齐、不小于 base，随后以收缩后
 *      tile 尺寸重跑 SetShape/GetTiling 使 M/N/Ka/Kb 与单核 tile 一致——api-matmul 检查清单）；
 *      memSave 模式增加 fwdT（SetShape(R, V, H)，transB=true，C=FP32——logits 精度面 AP-007），
 *      M/N 网格含 N 列切分（transB 列切片语义，穿刺简化项闭合）；
 *   6. Vector/stripe tiling（自研：rb=16、cb 自适应 16 对齐；R=128，为 rb 整数倍）；
 *   7. workspace 动态计算（U 全量 + 省显存 logits 双缓冲 2×R×V×4B + 系统工作空间）。
 *
 * 迭代二交付范围（PLAN.md iterations[2]）：全 dtype 矩阵（fp16/bf16 × int64/int32）× 两模式
 * （highPerf/memSave）；迭代一的 dtype/mode 门控移除。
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

// Vector 段列 tile 上限（迭代三性能定稿）：cb=1024（rb=16）。依据 probe_regbase_vector
// 全工作量口径（DB 预取链完整拷贝数据，迭代三复核确认 SB 侧计时缺拷贝不可比）：16×1024 较
// 16×512 提速 ~3%（0.6824→0.6606ms），扩列 2048 无进一步收益（8×2048=0.6571ms 持平）——
// 更大连续列块摊销 MTE2 2D 搬运与队列开销。MIX split-core 下 AIV UB 与 AIC Matmul 共享同一
// 物理 UB 池（248KB/核）：cb=1024 时 in 2×64KB + out 2×32KB + aux ~4.4KB ≈ 196KB ≤ 248KB
//（DESIGN §3.10）。小 V 自适应 cb=min(alignUp(V,16),1024)（16 元素对齐保证 UB 行 32B 下限）。
constexpr uint32_t VEC_V_TILE_MAX = 1024;

// 省显存 stripe 行数 R（DESIGN §3.4 步骤 6）：16 对齐、≥ rb 且为 rb 整数倍（128 = 8×16）
constexpr uint32_t STRIPE_ROWS = 128;

const std::map<ge::DataType, matmul_tiling::DataType> FLCEG_DTYPE_MAP = {
    {ge::DT_FLOAT16, matmul_tiling::DataType::DT_FLOAT16},
    {ge::DT_BF16, matmul_tiling::DataType::DT_BFLOAT16},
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

    // ── 2. 模式判定（softmaxOptional 空与否；memSave 时 logitsMax/sumExp 必填由共享 op_api 拦截）──
    auto softmaxTensor = context->GetOptionalInputTensor(FLCEG_SOFTMAX_IDX);
    const bool memSave = (softmaxTensor == nullptr);

    // ── dtype 维度（op_api 已拦截非法组合 161002；此处仅取值映射，防御性兜底报错）──
    const ge::DataType inDtype = context->GetInputTensor(FLCEG_INPUT_IDX)->GetDataType();
    const ge::DataType idxDtype = context->GetInputTensor(FLCEG_TARGET_IDX)->GetDataType();
    if (FLCEG_DTYPE_MAP.find(inDtype) == FLCEG_DTYPE_MAP.end() ||
        (idxDtype != ge::DT_INT64 && idxDtype != ge::DT_INT32)) {
        OP_LOGE(context->GetNodeName(),
            "[flceg-arch35] unsupported dtype combination (input dtype=%d, masked_target dtype=%d); "
            "op_api validation should have rejected it.",
            static_cast<int32_t>(inDtype), static_cast<int32_t>(idxDtype));
        return ge::GRAPH_FAILED;
    }

    // ── 4. 平台参数（运行期动态获取，禁硬编码）──
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    const uint32_t blockDim = aicNum < aivNum ? aicNum : aivNum;  // MIX_AIC_1_2 核组数

    // ── 3. TilingKey（声明顺序 T_IDX→T_IN→MODE；KEY = mode×4 + inDtype×2 + idxDtype）──
    const uint64_t idxTplV = (idxDtype == ge::DT_INT32) ? FLCEG_T_IDX_INT32 : FLCEG_T_IDX_INT64;
    const uint64_t inTplV = (inDtype == ge::DT_BF16) ? FLCEG_T_IN_BF16 : FLCEG_T_IN_FP16;
    const uint64_t modeTplV = memSave ? FLCEG_MODE_MEM_SAVE : FLCEG_MODE_HIGH_PERF;
    ASCENDC_TPL_SEL_PARAM(context, idxTplV, inTplV, modeTplV);

    // ── tiling 数据填充（plain struct；共享注册 max_tiling_data_size=2048B，本结构 ≈ 700B）──
    FlcegTilingData *tilingData = context->GetTilingData<FlcegTilingData>();
    *tilingData = FlcegTilingData{};  // 整体清零：未用字段不残留脏数据
    tilingData->bt = static_cast<int64_t>(bt);
    tilingData->v = static_cast<int64_t>(v);
    tilingData->h = static_cast<int64_t>(h);
    tilingData->tilingKey = static_cast<uint32_t>(modeTplV * 4 + inTplV * 2 + idxTplV);  // 运行期镜像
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

    // ── 5. GEMM tiling（dgrad：M=BT,N=H,K=V；wgrad：M=V,N=H,K=BT，transA；fwd：M=R,N=V,K=H，transB）──
    const matmul_tiling::DataType mmDtype = FLCEG_DTYPE_MAP.at(inDtype);  // fp16/bf16（A/B/C 面）
    auto fillGemmTiling = [&](matmul_tiling::MatmulApiTiling &mmTiling, bool transA, bool transB,
                              matmul_tiling::DataType cDtype, uint32_t m, uint32_t n,
                              uint32_t k, AscendC::tiling::TCubeTiling &cubeTiling, uint32_t &mCnt, uint32_t &nCnt,
                              int32_t &tailM, int32_t &tailN) -> bool {
        mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDtype, transA);
        mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDtype, transB);
        mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, cDtype);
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
        if (!fillGemmTiling(mmTiling, false, false, mmDtype, static_cast<uint32_t>(bt), static_cast<uint32_t>(h),
            static_cast<uint32_t>(v), tilingData->dgradT, tilingData->dgradMIdxCnt, tilingData->dgradNIdxCnt,
            tilingData->dgradTailM, tilingData->dgradTailN)) {
            OP_LOGE(context->GetNodeName(), "[flceg-arch35] dgrad MatmulApiTiling failed.");
            return ge::GRAPH_FAILED;
        }
    }
    {
        matmul_tiling::MatmulApiTiling mmTiling;
        if (!fillGemmTiling(mmTiling, true, false, mmDtype, static_cast<uint32_t>(v), static_cast<uint32_t>(h),
            static_cast<uint32_t>(bt), tilingData->wgradT, tilingData->wgradMIdxCnt, tilingData->wgradNIdxCnt,
            tilingData->wgradTailM, tilingData->wgradTailN)) {
            OP_LOGE(context->GetNodeName(), "[flceg-arch35] wgrad MatmulApiTiling failed.");
            return ge::GRAPH_FAILED;
        }
    }
    tilingData->dgradBlockCnt = tilingData->dgradMIdxCnt * tilingData->dgradNIdxCnt;
    tilingData->wgradBlockCnt = tilingData->wgradMIdxCnt * tilingData->wgradNIdxCnt;

    // ── 段1 fwd/stripe tiling（仅 memSave；高性能模式置 0）──
    // fwdT：SetShape(R, V, H)、transB=true（weight^T）、C=FP32（logits 精度面，AP-007）；
    // M/N 网格含 N 列切分（transB 列切片物理语义 = 物理 weight 行 [n0, n0+curN)，kernel 侧闭合）
    if (memSave) {
        matmul_tiling::MatmulApiTiling mmTiling;
        // fwd 尾块（curM/curN）由 kernel 侧按 min(sc, 剩余) 泛化计算，不落 tiling 字段（占位变量）
        int32_t fwdTailMUnused = 0;
        int32_t fwdTailNUnused = 0;
        if (!fillGemmTiling(mmTiling, false, true, matmul_tiling::DataType::DT_FLOAT, STRIPE_ROWS,
            static_cast<uint32_t>(v), static_cast<uint32_t>(h), tilingData->fwdT, tilingData->fwdMIdxCnt,
            tilingData->fwdNIdxCnt, fwdTailMUnused, fwdTailNUnused)) {
            OP_LOGE(context->GetNodeName(), "[flceg-arch35] fwd MatmulApiTiling failed.");
            return ge::GRAPH_FAILED;
        }
        const uint32_t r = STRIPE_ROWS;
        tilingData->stripeRows = r;
        tilingData->stripeCnt = CeilDivU32(static_cast<uint32_t>(bt), r);
        tilingData->stripeTailRows = static_cast<uint32_t>(bt) - (tilingData->stripeCnt - 1) * r;
        tilingData->waveCnt = CeilDivU32(tilingData->stripeCnt, 2);  // 双缓冲槽（slot = stripe%2）
    } else {
        tilingData->stripeRows = 0;
        tilingData->stripeCnt = 0;
        tilingData->stripeTailRows = 0;
        tilingData->waveCnt = 0;
        tilingData->fwdMIdxCnt = 0;
        tilingData->fwdNIdxCnt = 0;
    }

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

    // ── 8. workspace（动态计算）：U 全量（inDtype 2B）+ 省显存 logits 双缓冲 2×R×V×4B ──
    const int64_t wsUSize = AlignUp64(static_cast<int64_t>(bt) * static_cast<int64_t>(v) * 2, ALIGN_32B);
    const int64_t wsLogitsSize = memSave ?
        AlignUp64(2 * static_cast<int64_t>(STRIPE_ROWS) * static_cast<int64_t>(v) * 4, ALIGN_32B) : 0;
    tilingData->wsUSize = wsUSize;
    tilingData->wsLogitsSize = wsLogitsSize;

    size_t *workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = SYS_WORKSPACE_BYTES + static_cast<size_t>(wsUSize) + static_cast<size_t>(wsLogitsSize);

    context->SetBlockDim(blockDim);
    if (memSave) {
        OP_LOGI(context->GetNodeName(),
            "[flceg-arch35] memSave mainline: bt=%lu, v=%lu, h=%lu, blockDim=%u(aic=%u, aiv=%u), "
            "fwdGrid=%ux%u(scM=%d, scN=%d), dgradGrid=%ux%u(scM=%d, scN=%d), wgradGrid=%ux%u(scM=%d, scN=%d), "
            "stripe R=%u cnt=%u tail=%u waves=%u, vec rb=%u cb=%u, wsU=%ldB, wsLogits=%ldB.",
            bt, v, h, blockDim, aicNum, aivNum, tilingData->fwdMIdxCnt, tilingData->fwdNIdxCnt,
            tilingData->fwdT.singleCoreM, tilingData->fwdT.singleCoreN, tilingData->dgradMIdxCnt,
            tilingData->dgradNIdxCnt, tilingData->dgradT.singleCoreM, tilingData->dgradT.singleCoreN,
            tilingData->wgradMIdxCnt, tilingData->wgradNIdxCnt, tilingData->wgradT.singleCoreM,
            tilingData->wgradT.singleCoreN, tilingData->stripeRows, tilingData->stripeCnt,
            tilingData->stripeTailRows, tilingData->waveCnt, rb, cb, static_cast<long>(wsUSize),
            static_cast<long>(wsLogitsSize));
    } else {
        OP_LOGI(context->GetNodeName(),
            "[flceg-arch35] highPerf mainline: bt=%lu, v=%lu, h=%lu, blockDim=%u(aic=%u, aiv=%u), "
            "dgradGrid=%ux%u(scM=%d, scN=%d), wgradGrid=%ux%u(scM=%d, scN=%d), vec rb=%u cb=%u tiles=%u, wsU=%ldB.",
            bt, v, h, blockDim, aicNum, aivNum, tilingData->dgradMIdxCnt, tilingData->dgradNIdxCnt,
            tilingData->dgradT.singleCoreM, tilingData->dgradT.singleCoreN, tilingData->wgradMIdxCnt,
            tilingData->wgradNIdxCnt, tilingData->wgradT.singleCoreM, tilingData->wgradT.singleCoreN, rb, cb,
            tilingData->vecTileCnt, static_cast<long>(wsUSize));
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling
