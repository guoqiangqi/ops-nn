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
 *   1. 输入读取（shape 取自输入 StorageShape、dtype 取自 GetInputDesc（TOPK-2：元数据与
 *      数据访问分离）；V<128 / labelSmoothing≠0 / 可选输入组合非法由共享 op_api 层拦截，
 *      本层不重复校验；bt/v/h 上界校验（MC2-7.7）；
 *   2. 模式判定：softmaxOptional 非空 → highPerf；为空 → memSave（logitsMax/sumExp 必填，
 *      组法由共享 op_api 拦截 161001）；
 *   3. TilingKey：ASCENDC_TPL_SEL_PARAM 按 T_IDX→T_IN→MODE 声明顺序编码（KEY=mode×4+inDtype×2+idxDtype），
 *      迭代二 8 组合全支持（fp16/bf16 × int64/int32 × 两模式）；
 *   4. 平台参数运行期获取（PlatformAscendC：AIC/AIV 核数，禁硬编码；HOST-3 判空 + 零值拦截）；
 *   5. GEMM tiling（MatmulApiTiling，逐 GEMM 独立 SetShape/GetTiling + 多核切分扩展：
 *      totalBlock < 核数时交替对半缩小 singleCoreM/N，16 对齐、不小于 base，随后以收缩后
 *      tile 尺寸重跑 SetShape/GetTiling 使 M/N/Ka/Kb 与单核 tile 一致——api-matmul 检查清单；
 *      收缩循环内二次 GetTiling 失败走失败路径，TOPK-1）；
 *      memSave 模式增加 fwdT（SetShape(R, V, H)，transB=true，C=FP32——logits 精度面 AP-007），
 *      M/N 网格含 N 列切分（transB 列切片语义，穿刺简化项闭合）；
 *   6. Vector/stripe tiling（自研：rb=16、cb 自适应 16 对齐；R=128，为 rb 整数倍）；
 *   7. workspace 动态计算（U 全量 + 省显存 logits 双缓冲 2×R×V×4B + 系统工作空间）；
 *   8. 成功路径 SetScheduleMode(BATCH_MODE_SCHEDULE)（TOPK-11：kernel 使用 SyncAll 的
 *      多 stream 死锁防护，官方文档约束）。
 *
 * 迭代二交付范围（PLAN.md iterations[2]）：全 dtype 矩阵（fp16/bf16 × int64/int32）× 两模式
 * （highPerf/memSave）；迭代一的 dtype/mode 门控移除。
 */

#include "fused_linear_cross_entropy_loss_grad_tiling_arch35.h"
#include <map>
#include <string>
#include <vector>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "securec.h"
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

// ── GEN-4.2：具名常量替代魔鬼数字（同值多语义必须分别命名）──
constexpr uint32_t STRIPES_PER_WAVE = 2;   // 每 wave stripe 数（= logits 双缓冲槽数，slot = stripe%2）
constexpr uint64_t IN_DTYPE_BYTES = 2;     // input dtype（fp16/bf16）元素字节宽
constexpr uint64_t FLOAT_BYTES = 4;        // FP32 元素字节宽（logits 槽）
// MC2-7.7：bt/v/h 上界（uint64 读入后、uint32 窄化前校验）。INT32_MAX 同时覆盖 TCubeTiling
// 的 int32 字段（M/N/Ka/Kb）与尾块 int32 字段取值域；V/H > 2^32 时网格会按截断值计算而
// workspace 按全值分配（静默错果），本界按检视报告下限取 INT32_MAX。
// BT > 2^32 因 U ≥ BT×256B（≥1TB）实际不可达，如实注明。
constexpr uint64_t SHAPE_DIM_MAX = 0x7FFFFFFFULL;  // INT32_MAX
// TOPK-11：BATCH_MODE_SCHEDULE 取值 1（官方 SetScheduleMode 文档：使用多核同步功能时
// 多 stream 场景必须置 1，否则死锁；CANN 9.0.1 头文件未提供枚举，按文档字面值具名）
constexpr uint32_t SCHED_BATCH_MODE = 1U;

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

// LOG-4/LOG-6：合法输入下 tiling 执行失败的正式错误码上报（EZ1008，development-standard §4
// 路由表「合法输入下Tiling失败」；Arglist=opName,reason 与 libnnopbase 目标版本注册串逐字
// 匹配——REPORT_PREDEFINED_ERR_MSG 三参形态）。reason 携带具体 GEMM 名与 m/n/k 实际值
//（LOG-6 诊断字段；下层 GetTiling 仅返回 -1 静默，无 reason 可透传，rc 如实携带）。
// 注意：本函数为唯一正式首报点，外层 PLOG 上下文须用 OP_LOGE_WITHOUT_REPORT（避免 EZ9999
// 二次上报破坏首错唯一性）。
// SEC-4.1（二轮复检）：snprintf（返回值被 (void) 丢弃，安全函数库违规）→ snprintf_s 并检查
// 返回值（同仓先例 conv_base_numblocks_decision.h FormatString 的 vsnprintf_s 模式；
// securec 签名返回 int，错误/截断返回 -1）；失败（ret<0，含截断）回退静态 reason 文案，
// 保证 EZ1008 上报不中断。
inline void ReportGemmTilingFailed(const char *gemmTag, uint64_t m, uint64_t n, uint64_t k)
{
    static constexpr char FALLBACK_REASON[] = "MatmulApiTiling failed (reason formatting unavailable), rc=-1";
    char reasonBuf[256];
    const int sret = snprintf_s(reasonBuf, sizeof(reasonBuf), sizeof(reasonBuf) - 1,
        "%s MatmulApiTiling failed, m=%llu, n=%llu, k=%llu, rc=-1",
        gemmTag, static_cast<unsigned long long>(m), static_cast<unsigned long long>(n),
        static_cast<unsigned long long>(k));
    const char *reason = (sret < 0) ? FALLBACK_REASON : reasonBuf;
    const std::vector<const char *> keys = {"opName", "reason"};
    const std::vector<const char *> vals = {"FusedLinearCrossEntropyLossGrad", reason};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, vals);
}

// 多核切分扩展（api-matmul「多核切分扩展」）：totalBlock < targetCores 时交替对半缩小 singleCoreM/N，
// 保持 16 对齐且不低于 base；随后以收缩后 tile 重跑 GetTiling（M/N/Ka/Kb 与单核 tile 一致）。
// TOPK-1：重跑 GetTiling 的返回值不丢弃——失败时 cubeTiling 处于「收缩后 M/N + 未重算 Ka/Kb」
// 的混合态（不可作为下发结果），返回 false 由调用方走失败路径（与首次调用同款处理）。
inline bool ShrinkSingleCoreTile(uint32_t m, uint32_t n, uint32_t targetCores,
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
    if (mmTiling.GetTiling(cubeTiling) == -1) {
        return false;  // TOPK-1：失败走失败路径，禁止 (void) 静默丢弃
    }
    outMCnt = CeilDivU32(m, static_cast<uint32_t>(cubeTiling.singleCoreM));
    outNCnt = CeilDivU32(n, static_cast<uint32_t>(cubeTiling.singleCoreN));
    return true;
}

}  // namespace

namespace optiling {

ge::graphStatus FusedLinearCrossEntropyLossGradTilingArch35(gert::TilingContext *context)
{
    // ── 1. 输入读取（shape 真值取自输入 StorageShape；op_api 已完成参数校验）──
    auto inputShape = context->GetInputShape(FLCEG_INPUT_IDX)->GetOriginShape();
    auto weightShape = context->GetInputShape(FLCEG_WEIGHT_IDX)->GetOriginShape();
    const uint64_t bt = static_cast<uint64_t>(inputShape.GetDim(0));
    const uint64_t h = static_cast<uint64_t>(inputShape.GetDim(1));
    const uint64_t v = static_cast<uint64_t>(weightShape.GetDim(0));

    // ── MC2-7.7：上界校验（uint64 读入后、任何 uint32 窄化前）──
    // 超界时网格/尾块按截断值计算而 workspace 按全值分配（静默错果），显式拒绝
    // LOG-4（二轮复检）：用户可纠正的 shape 超界拒绝属参数错误，须正式错误码路由——
    // OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON（EZ0015「单参数 shape size + reason」，
    // development-standard §4「单Tensor shape/rank/size」行；宏与注册串已经目标构建链
    // 核验：build/third_party/opbase pkg_inc/op_common/log/log.h 宏定义、log.cpp 注册串
    // Arglist=param_name,op_name,incorrect_size,reason 逐字匹配，compile_commands 实证
    // include 链 third_party/pkg_inc 优先解析；同仓先例 group_norm_silu/group_norm_grad）。
    // 原裸 OP_LOGE 为 EZ9999 内部码兜底，违反 development-standard 规则 4（内部码不得
    // 兜底）。逐参数独立上报：incorrect_size 精确指向首个超界维度（bt/h 属 input，v 属
    // weight），reason 携带上界与纠正建议；保留 GRAPH_FAILED 返回。
    if (bt > SHAPE_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "input",
            std::to_string(bt).c_str(),
            "dim 0 of input (bt) exceeds supported upper bound 2147483647 (INT32_MAX); "
            "reduce bt to within INT32_MAX");
        return ge::GRAPH_FAILED;
    }
    if (v > SHAPE_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "weight",
            std::to_string(v).c_str(),
            "dim 0 of weight (v) exceeds supported upper bound 2147483647 (INT32_MAX); "
            "reduce v to within INT32_MAX");
        return ge::GRAPH_FAILED;
    }
    if (h > SHAPE_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "input",
            std::to_string(h).c_str(),
            "dim 1 of input (h) exceeds supported upper bound 2147483647 (INT32_MAX); "
            "reduce h to within INT32_MAX");
        return ge::GRAPH_FAILED;
    }

    // ── 2. 模式判定（softmaxOptional 空与否；memSave 时 logitsMax/sumExp 必填由共享 op_api 拦截）──
    auto softmaxTensor = context->GetOptionalInputTensor(FLCEG_SOFTMAX_IDX);
    const bool memSave = (softmaxTensor == nullptr);

    // ── dtype 维度（TOPK-2：元数据一律经 GetInputDesc 获取，仓先例 transpose_batch_mat_mul
    //     arch35 同款；不依赖 GetInputTensor 的阶段可用性。op_api 已拦截非法组合 161002，
    //     此处仅取值映射 + 防御性兜底报错（含 TOPK-6 targetMask dtype 一致性））──
    const auto *inputDesc = context->GetInputDesc(FLCEG_INPUT_IDX);
    const auto *idxDesc = context->GetInputDesc(FLCEG_TARGET_IDX);
    const auto *maskDesc = context->GetInputDesc(FLCEG_MASK_IDX);
    if (inputDesc == nullptr || idxDesc == nullptr || maskDesc == nullptr) {
        OP_LOGE(context->GetNodeName(),
            "[flceg-arch35] input desc unavailable (input/maskedTarget/targetMask).");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType inDtype = inputDesc->GetDataType();
    const ge::DataType idxDtype = idxDesc->GetDataType();
    const ge::DataType maskDtype = maskDesc->GetDataType();
    if (FLCEG_DTYPE_MAP.find(inDtype) == FLCEG_DTYPE_MAP.end() ||
        (idxDtype != ge::DT_INT64 && idxDtype != ge::DT_INT32) ||
        (maskDtype != ge::DT_UINT8 && maskDtype != ge::DT_BOOL)) {
        OP_LOGE(context->GetNodeName(),
            "[flceg-arch35] unsupported dtype combination (input dtype=%d, masked_target dtype=%d, "
            "target_mask dtype=%d); op_api validation should have rejected it.",
            static_cast<int32_t>(inDtype), static_cast<int32_t>(idxDtype), static_cast<int32_t>(maskDtype));
        return ge::GRAPH_FAILED;
    }

    // ── 4. 平台参数（运行期动态获取，禁硬编码；HOST-3：GetPlatformInfo 判空 + 核数 == 0 拦截）──
    if (context->GetPlatformInfo() == nullptr) {
        OP_LOGE(context->GetNodeName(), "[flceg-arch35] platformInfo is nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    // RED-1/HOST-3：blockDim 为 kernel 侧除数与任务轮转 stride 的派生源，零值拦截
    //（uint32 语义按 == 0 拦截；SetBlockDim(0) 为非法启动配置且 kernel 侧除零）
    if (aicNum == 0 || aivNum == 0) {
        OP_LOGE(context->GetNodeName(),
            "[flceg-arch35] invalid platform core numbers: aicNum=%u, aivNum=%u.", aicNum, aivNum);
        return ge::GRAPH_FAILED;
    }
    const uint32_t blockDim = aicNum < aivNum ? aicNum : aivNum;  // MIX_AIC_1_2 核组数

    // ── 3. TilingKey（声明顺序 T_IDX→T_IN→MODE；KEY = mode×4 + inDtype×2 + idxDtype）──
    const uint64_t idxTplV = (idxDtype == ge::DT_INT32) ? FLCEG_T_IDX_INT32 : FLCEG_T_IDX_INT64;
    const uint64_t inTplV = (inDtype == ge::DT_BF16) ? FLCEG_T_IN_BF16 : FLCEG_T_IN_FP16;
    const uint64_t modeTplV = memSave ? FLCEG_MODE_MEM_SAVE : FLCEG_MODE_HIGH_PERF;
    ASCENDC_TPL_SEL_PARAM(context, idxTplV, inTplV, modeTplV);

    // ── tiling 数据填充（plain struct；共享注册 max_tiling_data_size=2048B）──
    FusedLinearCrossEntropyLossGradTilingData *tilingData =
        context->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    *tilingData = FusedLinearCrossEntropyLossGradTilingData{};  // 整体清零：未用字段不残留脏数据
    tilingData->bt = static_cast<int64_t>(bt);
    tilingData->v = static_cast<int64_t>(v);
    tilingData->h = static_cast<int64_t>(h);
    // TOPK-6：maskIsBitmap 为 tiling 数据运行时字段（不进 TilingKey 编码）——
    // uint8 → LSB-first 位图（spec dtype_set=[uint8] 契约）；bool → per-element 逐元素语义
    //（950 注册继承 A2/3 的 8 签名同集含 bool，能力保持要求支持）
    tilingData->maskIsBitmap = (maskDtype == ge::DT_UINT8) ? 1U : 0U;
    tilingData->blockDim = blockDim;

    // ── 边界短路（BT=0 / H=0）：GEMM/Vector tiling 不参与，kernel 侧直走短路路径 ──
    if (bt == 0 || h == 0) {
        const int64_t wsUSize = 0;
        tilingData->wsUSize = wsUSize;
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
        if (!ShrinkSingleCoreTile(m, n, blockDim, mmTiling, cubeTiling, mCnt, nCnt)) {
            return false;  // TOPK-1：收缩后重跑 GetTiling 失败同款失败路径
        }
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
            // LOG-4：正式 EZ1008 首报（唯一上报点）；LOG-6：PLOG 上下文携带 m/n/k 实际值与 rc
            ReportGemmTilingFailed("dgrad", bt, h, v);
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                "[flceg-arch35] dgrad MatmulApiTiling failed, m(bt)=%llu, n(h)=%llu, k(v)=%llu, rc=-1.",
                static_cast<unsigned long long>(bt), static_cast<unsigned long long>(h),
                static_cast<unsigned long long>(v));
            return ge::GRAPH_FAILED;
        }
    }
    {
        matmul_tiling::MatmulApiTiling mmTiling;
        if (!fillGemmTiling(mmTiling, true, false, mmDtype, static_cast<uint32_t>(v), static_cast<uint32_t>(h),
            static_cast<uint32_t>(bt), tilingData->wgradT, tilingData->wgradMIdxCnt, tilingData->wgradNIdxCnt,
            tilingData->wgradTailM, tilingData->wgradTailN)) {
            ReportGemmTilingFailed("wgrad", v, h, bt);
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                "[flceg-arch35] wgrad MatmulApiTiling failed, m(v)=%llu, n(h)=%llu, k(bt)=%llu, rc=-1.",
                static_cast<unsigned long long>(v), static_cast<unsigned long long>(h),
                static_cast<unsigned long long>(bt));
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
            ReportGemmTilingFailed("fwd", STRIPE_ROWS, v, h);
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                "[flceg-arch35] fwd MatmulApiTiling failed, m(R)=%u, n(v)=%llu, k(h)=%llu, rc=-1.",
                STRIPE_ROWS, static_cast<unsigned long long>(v), static_cast<unsigned long long>(h));
            return ge::GRAPH_FAILED;
        }
        const uint32_t r = STRIPE_ROWS;
        tilingData->stripeRows = r;
        tilingData->stripeCnt = CeilDivU32(static_cast<uint32_t>(bt), r);
        tilingData->stripeTailRows = static_cast<uint32_t>(bt) - (tilingData->stripeCnt - 1) * r;
        tilingData->waveCnt = CeilDivU32(tilingData->stripeCnt, STRIPES_PER_WAVE);  // 双缓冲槽（slot = stripe%2）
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

    // ── 8. workspace（动态计算）：U 全量（inDtype 2B）+ 省显存 logits 双缓冲 STRIPES_PER_WAVE×R×V×4B ──
    const int64_t wsUSize = AlignUp64(static_cast<int64_t>(bt) * static_cast<int64_t>(v) *
        static_cast<int64_t>(IN_DTYPE_BYTES), ALIGN_32B);
    const int64_t wsLogitsSize = memSave ?
        AlignUp64(static_cast<int64_t>(STRIPES_PER_WAVE) * static_cast<int64_t>(STRIPE_ROWS) *
            static_cast<int64_t>(v) * static_cast<int64_t>(FLOAT_BYTES), ALIGN_32B) : 0;
    tilingData->wsUSize = wsUSize;

    size_t *workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = SYS_WORKSPACE_BYTES + static_cast<size_t>(wsUSize) + static_cast<size_t>(wsLogitsSize);

    context->SetBlockDim(blockDim);
    // ── TOPK-11：成功路径使能 batchmode 调度（KERNEL 段间/wave 循环使用 SyncAll，多 stream
    //    场景必须置 BATCH_MODE_SCHEDULE 否则死锁——官方 SetScheduleMode 文档约束；按返回值处理）──
    const ge::graphStatus schedRet = context->SetScheduleMode(SCHED_BATCH_MODE);
    if (schedRet != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(),
            "[flceg-arch35] SetScheduleMode(BATCH_MODE_SCHEDULE=%u) failed, ret=%d.",
            SCHED_BATCH_MODE, static_cast<int32_t>(schedRet));
        return schedRet;
    }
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
