/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * op/op_host/arch35/in_training_update_grad_gamma_beta_tiling_arch35.cpp
 * =============================================================================
 * ROLE: REAL host-side Tiling implementation for INTrainingUpdateGradGammaBeta
 *       (Reduction 范式 · Tuple Reduce 变体, N_REDUCES = 2:
 *        0 = res_gamma→pd_gamma, 1 = res_beta→pd_beta) on arch35 (Ascend 950).
 *
 * 实现口径（本文件自洽声明，公式逐条内联；常量不凭记忆）：
 * 注：注释中的 N.N 编号为各文件内部分段/流程编号（对应代码分段注释与函数名），不指向任何仓外文档。
 *   - host tiling 流程 3.1 platform gate / 3.2 异常值校验 (order:
 *     null → dtype → format → rank → shape 一致性 → 负维) / 3.4 空 tensor
 *     短路 (EMPTY_A > EMPTY_R, 合轴之前) / 3.5 合轴四步 / 4.1–4.3 UB 三步
 *     切分 / 4.5 EMPTY_R 切分 / 5.1–5.3 多核切分 / 6.1–6.4 group 判定与
 *     workspace / 7 填 TilingData + SetTilingKey/SetBlockDim / 8 注册 / 9
 *     整体结构
 *   - tiling data 结构 1 (struct 布局) / tiling key 编码 1 (TPL 双
 *     bool 轴位编码: GET_TPL_TILING_KEY(v_isGroup, v_isEmpty) =
 *     v_isGroup | (v_isEmpty << 1), key 集 {0,1,2})
 *   - 分支路由 2 (判定顺序: 契约校验 → 空 tensor →
 *     ShouldUseGroup 单值布尔二分) / 各分支流程
 *     2「具体切分计算」(branch constants 与公式)
 *
 * Tuple Reduce 落实 (host tiling 流程 4.6): 两路归约共用同一份 TilingData /
 * UB 切分 / workspace —— 切分只用 res_gamma 的 shape (res_beta 同形由 3.2
 * 前置校验保证), 禁止在任何预算或切分公式中乘 N_REDUCES。
 * =============================================================================
 */

#include "../../op_kernel/arch35/in_training_update_grad_gamma_beta_tiling_data.h"
// TPL 双 bool 轴声明 + GET_TPL_TILING_KEY 位编码 (tiling key 编码 1)
#include "ascendc/host_api/tiling/template_argument.h"

#include "exe_graph/runtime/tiling_context.h"     // gert::TilingContext
#include "graph/types.h"                          // ge::GRAPH_SUCCESS / GRAPH_FAILED
#include "graph/utils/type_utils.h"               // ge::TypeUtils::DataTypeToSerialString/FormatToSerialString
#include "register/op_def_registry.h"             // IMPL_OP_OPTILING
#include "op_common/log/log.h"                    // OP_LOGE / OP_LOGI / OP_CHECK_*
#include "op_common/op_host/util/platform_util.h" // Ops::Base::GetUbBlockSize/GetCacheLineSize/GetVRegSize
#include "tiling/platform/platform_ascendc.h"     // platform_ascendc::PlatformAscendC
#include "securec.h"                              // memset_s / EOK

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "in_training_update_grad_gamma_beta_tiling_arch35.h"

namespace optiling {

// ---------------------------------------------------------------------------
// TPL 双 bool 轴（tiling key 编码 1 原文）: isGroup(bit0) / isEmptyTensor(bit1)。
// GET_TPL_TILING_KEY(v_isGroup, v_isEmpty) = v_isGroup | (v_isEmpty << 1)，
// key 集 {0,1,2}（base×1 + group×1 + empty×1；key=3 设计性空位不实例化）。
// host 侧仅用于 tilingKey 位编码（kernel 侧 TPL 实例化由 kernel 实现阶段落地）。
// ---------------------------------------------------------------------------
ASCENDC_TPL_ARGS_DECL(INTrainingUpdateGradGammaBeta,
                      ASCENDC_TPL_BOOL_DECL(isGroup, 0, 1),      // 0 = base/empty，1 = group（A×R 2D 分核）
                      ASCENDC_TPL_BOOL_DECL(isEmptyTensor, 0, 1) // 0 = 非空，1 = 空 tensor（EMPTY_A / EMPTY_R 共用）
);

ASCENDC_TPL_SEL(
    // base 模板：GET_TPL_TILING_KEY(0, 0) = 0b00 = 0 → sub-kernel 后缀 _0
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isGroup, 0), ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0)),
    // 空 tensor 模板：GET_TPL_TILING_KEY(0, 1) = 0b10 = 2 → sub-kernel 后缀 _2
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isGroup, 0), ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 1)),
    // group 模板（isEmptyTensor 固定 0，与 empty 互斥）：GET_TPL_TILING_KEY(1, 0) = 0b01 = 1 → sub-kernel 后缀 _1
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isGroup, 1), ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0)));

namespace {

constexpr const char* kOpTypeStr = "INTrainingUpdateGradGammaBeta";

// ---------------------------------------------------------------------------
// 本地对齐助手（host tiling 流程 量纲口径：字节 / 元素统一，无 bits 混算）
// ---------------------------------------------------------------------------
inline int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

inline int64_t CeilAlign(int64_t v, int64_t f) { return CeilDiv(v, f) * f; }

inline int64_t FloorAlign(int64_t v, int64_t f) { return (v / f) * f; }

// null-safe entity name：OP_LOGE_FOR_INVALID_*_WITH_REASON 家族的 entityName
// 会进 std::string 构造（nullptr 即 UB），故做一次回退。
inline const char* EntityNameOf(const gert::TilingContext* context)
{
    const ge::char_t* name = (context == nullptr) ? nullptr : context->GetNodeName();
    return (name != nullptr) ? name : kOpTypeStr;
}

inline std::string ShapeToString(const std::vector<int64_t>& shape)
{
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            s += ", ";
        }
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

// ---------------------------------------------------------------------------
// Tiling 中间上下文（host tiling 流程 各步骤的载体）
// ---------------------------------------------------------------------------
struct INTrainingUpdateGradGammaBetaCtx {
    // 3.1 平台参数（全部经接口获取，严禁写死）
    int64_t coreNum = 0;       // GetCoreNumAiv()，核数
    int64_t ubSize = 0;        // GetCoreMemSize(UB)，字节
    int64_t blockSize = 0;     // Ops::Base::GetUbBlockSize()，字节（典型 32）
    int64_t cacheLineSize = 0; // Ops::Base::GetCacheLineSize()，字节（典型 256）
    int64_t vectorSize = 0;    // Ops::Base::GetVRegSize()，字节（典型 256）

    // 3.2 输入（res_gamma 原始 storage shape；Tuple Reduce 只看这一路）
    std::vector<int64_t> xShape;

    // 3.5 合轴四步产出（A 起头严格交替：i 偶→A、i 奇→R）
    int32_t axisNum = 0;
    int64_t axisShape[MAX_PATTERN_RANK] = {1, 1, 1};

    // 4 UB 切分
    int32_t aSplitIdx = 0;
    int32_t rSplitIdx = 0;
    int64_t aUbFactor = 0;       // 元素数
    int64_t rUbFactor = 0;       // 元素数
    int64_t rUbFactorAlign = 0;  // 元素数（padded UB 行 stride）
    int64_t innerAProdAlign = 1; // 元素数（padded）
    int64_t innerRProdAlign = 1; // 元素数（padded）

    // 5 多核切分
    int64_t aLoopCntTotal = 0;
    int64_t aSplitChunkCnt = 0;
    int64_t aBigCoreLoopCnt = 0;
    int64_t aSmallCoreLoopCnt = 0;
    int32_t aBigCoreCnt = 0;
    int32_t usedCoreNum = 0; // 核数
    int64_t rLoopCntTotal = 0;

    // 6 group
    bool isGroup = false;
    int64_t rGroupCnt = 0;

    // 7 buffer 字节数
    int64_t preBufSize = 0;
    int64_t postBufSize = 0;
    int64_t cacheBufUbSize = 16 * 1024; // 恒定 16KB（二分缓存树专用）

    // 3.4/4.5 empty 通路
    int64_t aTotalEmpty = 0; // ∏(非归约维)，EMPTY_R 用
};

// ---------------------------------------------------------------------------
// 3.1 硬件参数获取（5 参数全走 platform 接口、逐个非 0 校验，严禁写死）
// ---------------------------------------------------------------------------
ge::graphStatus GetPlatformInfo(gert::TilingContext* context, INTrainingUpdateGradGammaBetaCtx& ctx)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    ctx.coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(ctx.coreNum == 0, OP_LOGE(context, "CoreNum is 0"), return ge::GRAPH_FAILED);

    uint64_t ub = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    ctx.ubSize = static_cast<int64_t>(ub);
    OP_CHECK_IF(ctx.ubSize == 0, OP_LOGE(context, "UbSize is 0"), return ge::GRAPH_FAILED);

    ctx.blockSize = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context));       // 不写死 32
    ctx.cacheLineSize = static_cast<int64_t>(Ops::Base::GetCacheLineSize(context)); // 不写死 256/512
    ctx.vectorSize = static_cast<int64_t>(Ops::Base::GetVRegSize(context));
    OP_CHECK_IF(ctx.blockSize == 0 || ctx.cacheLineSize == 0 || ctx.vectorSize == 0,
                OP_LOGE(context, "BlockSize=%ld or cacheLineSize=%ld or vectorSize=%ld is 0", ctx.blockSize,
                        ctx.cacheLineSize, ctx.vectorSize),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// 3.2 异常值校验（TilingFunc 入口硬门禁；顺序不可换：
// null → dtype → format → 维度 → attr(N/A) → shape 一致性 → 负维防御）
// ---------------------------------------------------------------------------
ge::graphStatus ValidateInputs(gert::TilingContext* context, INTrainingUpdateGradGammaBetaCtx& ctx)
{
    // ── 0) null 输入（null_input）──
    auto gammaShapePtr = context->GetInputShape(0); // res_gamma
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShapePtr);
    auto betaShapePtr = context->GetInputShape(1); // res_beta
    OP_CHECK_NULL_WITH_CONTEXT(context, betaShapePtr);

    // ── 1) dtype（dtype_not_supported）：两输入均 DT_FLOAT ──
    for (size_t i = 0; i < 2; ++i) {
        auto desc = context->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        ge::DataType dt = desc->GetDataType();
        OP_CHECK_IF(dt != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        EntityNameOf(context), ("input[" + std::to_string(i) + "]").c_str(),
                        ge::TypeUtils::DataTypeToSerialString(dt).c_str(), "only float32 is supported"),
                    return ge::GRAPH_FAILED);
    }

    // ── 2) format：四公有格式 + ND 稠密别名 + 两输入一致（不一致 → shape_mismatch）──
    // 公开契约格式（NCHW/NHWC/NCDHW/NDHWC）在 GE/GEIR 图通路直达本层，照旧严格校验。
    // FORMAT_ND 为稠密线性视图别名补列：AscendC kernel 构建对全部 IO 硬编码
    // format_match_mode=FormatAgnostic（CANN ascendc_bin_param_build.py）→ 部署
    // binary_info_config.json formatMode=static_nd_agnostic，执行器侧 format 在
    // 参数校验/二进制匹配/tiling desc 全链以 ND 口径处理，本层拒绝 ND 会使该
    // formatMode 下的调用全量不可执行。950 AscendC 生态同构证据：ops-nn arch35
    // relu6_d / smooth_l1_loss_grad tiling 显式 "legal format=ND"；batch_norm_v3 将
    // ND 作为一等分支处理；built-in static_nd_agnostic 算子（FusedMulApplyMomentum 等）
    // ops-info 均含 ND。ND 列语义 = 稠密线性视图别名（本算子沿 dim0 归约、kernel 不
    // 区分 format，四公有格式稠密张量与 ND 布局逐元素一致）；L2 负向套件 format
    // 拒绝用例为 FRACTAL_NZ，不受影响。
    // 注：仓内 TilingUT 的 RejectUnsupportedFormat 用例锚定 FRACTAL_NZ/私有格式拒绝
    // （ND 为稠密别名合法输入，不作为拒绝用例）。
    const std::set<ge::Format> supportedFmts = {ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC,
                                                ge::FORMAT_ND};
    ge::Format gammaFmt = context->GetInputDesc(0)->GetStorageFormat();
    ge::Format betaFmt = context->GetInputDesc(1)->GetStorageFormat();
    OP_CHECK_IF(supportedFmts.find(gammaFmt) == supportedFmts.end(),
                OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(EntityNameOf(context), "input[0]",
                                                       ge::TypeUtils::FormatToSerialString(gammaFmt),
                                                       "format not in the supported list"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(gammaFmt != betaFmt,
                OP_LOGE(context, "res_beta format %s != res_gamma format %s (TUPLE_REDUCE same-format required)",
                        ge::TypeUtils::FormatToSerialString(betaFmt).c_str(),
                        ge::TypeUtils::FormatToSerialString(gammaFmt).c_str()),
                return ge::GRAPH_FAILED);

    // ── 3) 维度（shape_mismatch）：rank ∈ {4, 5}（GetDimNum() 返回 size_t，须 static_cast）──
    const gert::Shape& gammaS = gammaShapePtr->GetStorageShape();
    const gert::Shape& betaS = betaShapePtr->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(gammaS.GetDimNum());
    OP_CHECK_IF(rank != 4 && rank != 5,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    EntityNameOf(context), "input[0]", ("rank " + std::to_string(rank)).c_str(), "rank must be 4 or 5"),
                return ge::GRAPH_FAILED);

    // ── 3b) origin format 与具体 rank 配对（unknown-rank 输入在推导阶段暂缓判定，具体化后
    //     在此端到端复核：NCHW/NHWC 对应 rank 4，NCDHW/NDHWC 对应 rank 5；ND 稠密别名不限）──
    for (size_t i = 0; i < 2; ++i) {
        auto desc = context->GetInputDesc(i);
        if (desc == nullptr) {
            continue;
        }
        const ge::Format originFmt = desc->GetOriginFormat();
        bool pairingOk = true;
        switch (originFmt) {
            case ge::FORMAT_NCHW:
            case ge::FORMAT_NHWC:
                pairingOk = (rank == 4);
                break;
            case ge::FORMAT_NCDHW:
            case ge::FORMAT_NDHWC:
                pairingOk = (rank == 5);
                break;
            default:
                break; // ND 不限 rank；其余 origin 格式已在推导阶段格式域校验拒绝
        }
        OP_CHECK_IF(!pairingOk,
                    OP_LOGE(context, "input[%zu] origin format %s does not match concrete rank %ld", i,
                            ge::TypeUtils::FormatToSerialString(originFmt).c_str(), rank),
                    return ge::GRAPH_FAILED);
    }

    // ── 4) attr 值域：N/A（无属性算子，无值域可校验）──

    // ── 5) shape 一致性（shape_mismatch）：res_beta.shape == res_gamma.shape 逐维相等（含 0/1/非对齐维）──
    OP_CHECK_IF(betaS.GetDimNum() != gammaS.GetDimNum(),
                OP_LOGE(context, "res_beta rank %zu != res_gamma rank %zu", betaS.GetDimNum(), gammaS.GetDimNum()),
                return ge::GRAPH_FAILED);
    for (size_t i = 0; i < gammaS.GetDimNum(); ++i) {
        OP_CHECK_IF(betaS.GetDim(i) != gammaS.GetDim(i),
                    OP_LOGE(context, "res_beta dim[%zu]=%ld != res_gamma dim[%zu]=%ld (no broadcast)", i,
                            betaS.GetDim(i), i, gammaS.GetDim(i)),
                    return ge::GRAPH_FAILED);
    }

    // ── 6) 负维防御（动态 shape 下界）──
    for (size_t i = 0; i < gammaS.GetDimNum(); ++i) {
        OP_CHECK_IF(gammaS.GetDim(i) < 0, OP_LOGE(context, "res_gamma dim[%zu]=%ld is negative", i, gammaS.GetDim(i)),
                    return ge::GRAPH_FAILED);
        ctx.xShape.push_back(gammaS.GetDim(i));
    }

    // ── 7) 输出 shape 契约（shape_mismatch；输出 shape 推导总则）：pd_gamma.shape ==
    //     res_gamma.shape 且 dim0 置 1
    //     （axis=0 + keepdims 固定语义），pd_beta.shape == pd_gamma.shape。
    //     防御性拦截：凡输出 shape 存储存活到 tiling 阶段且由调用方/上层提供的执行形态，
    //     不校验则 kernel 按推导 shape 写出，输出 buffer 小于推导 shape 时越界写
    //     （L2 负向 EX-S5/S6 场景）。输出 shape 指针为
    //     null 的通路（未实例化输出）无法校验，跳过不视为违约；TTK-GEIR 通路在回调前
    //     清空声明 shape，该契约在该通路不触发（已知限制）。
    for (size_t outIdx = 0; outIdx < 2; ++outIdx) {
        auto outShapePtr = context->GetOutputShape(outIdx); // 0=pd_gamma, 1=pd_beta
        if (outShapePtr == nullptr) {
            continue;
        }
        const gert::Shape& outS = outShapePtr->GetStorageShape();
        const char* outName = (outIdx == 0) ? "pd_gamma" : "pd_beta";
        OP_CHECK_IF(outS.GetDimNum() != gammaS.GetDimNum(),
                    OP_LOGE(context, "%s rank %zu != res_gamma rank %zu (output must keep input rank, keepdims)",
                            outName, outS.GetDimNum(), gammaS.GetDimNum()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(outS.GetDim(0) != 1,
                    OP_LOGE(context, "%s dim[0]=%ld != 1 (keepdims: output dim0 must be 1)", outName, outS.GetDim(0)),
                    return ge::GRAPH_FAILED);
        for (size_t i = 1; i < gammaS.GetDimNum(); ++i) {
            OP_CHECK_IF(
                outS.GetDim(i) != gammaS.GetDim(i),
                OP_LOGE(context, "%s dim[%zu]=%ld != res_gamma dim[%zu]=%ld (output = input shape with dim0 set to 1)",
                        outName, i, outS.GetDim(i), i, gammaS.GetDim(i)),
                return ge::GRAPH_FAILED);
        }
    }

    // INFO 日志：打印每个输入的 shape / dtype / format（范式 3.1 约束；origin+storage 双
    // 格式均记录——static_nd_agnostic formatMode 下 origin/storage 以 ND 口径处理，
    //     GE/GEIR 图通路保持公有格式）
    OP_LOGI(context, "inputs: res_gamma shape=%s dtype=float32 format=%s (origin=%s); res_beta same-shape-same-format",
            ShapeToString(ctx.xShape).c_str(), ge::TypeUtils::FormatToSerialString(gammaFmt).c_str(),
            ge::TypeUtils::FormatToSerialString(context->GetInputDesc(0)->GetOriginFormat()).c_str());
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// 3.4 空 tensor 分类（合轴四步之前；优先级 EMPTY_A > EMPTY_R）
// ---------------------------------------------------------------------------
enum class EmptyKind { NONE, EMPTY_A, EMPTY_R };

EmptyKind ClassifyEmptyTensor(const std::vector<int64_t>& shape)
{
    // dim0 = R（axis=0 固定归约轴）；dim1..rank-1 = A
    for (size_t i = 1; i < shape.size(); ++i) {
        if (shape[i] == 0) {
            return EmptyKind::EMPTY_A; // 任一 A 轴为 0 → 输出空张量（[2,0,1,1] → [1,0,1,1]）
        }
    }
    if (shape[0] == 0) {
        return EmptyKind::EMPTY_R; // R=0 且 A 全 >0 → 输出全 0（空集求和，[0,64,1,1] → [1,64,1,1] 全 0）
    }
    return EmptyKind::NONE;
}

// ---------------------------------------------------------------------------
// 3.5 合轴四步（顺序不可换：去 1 轴 → 合轴 → 补 leading A → 补 R 增广）
// 载体：带类型轴列表（size + isR）；dim0 → R，dim1..rank-1 → A（axis=0 固定语义）
// ---------------------------------------------------------------------------
struct FuseAxisDesc {
    int64_t size = 0;
    bool isR = false;
};

// 1. 去 1 轴：删除所有 size==1 的轴（A/R 均删；N=1 档的 R 也删）
//    不变量：全 1 退化（∏shape==1）时保留 1 根占位 A=1，不允许轴列表为空
void DropSizeOneAxes(std::vector<FuseAxisDesc>& axes)
{
    std::vector<FuseAxisDesc> kept;
    for (const auto& a : axes) {
        if (a.size != 1) {
            kept.push_back(a);
        }
    }
    if (kept.empty()) {
        kept.push_back({1, false}); // 占位 A=1
    }
    axes = std::move(kept);
}

// 2. 合轴：连续同类型轴（偶下标 A / 奇下标 R）乘积合并为 1 根
void FuseAxis(std::vector<FuseAxisDesc>& axes)
{
    std::vector<FuseAxisDesc> fused;
    for (const auto& a : axes) {
        if (!fused.empty() && fused.back().isR == a.isR) {
            fused.back().size *= a.size;
        } else {
            fused.push_back(a);
        }
    }
    axes = std::move(fused);
}

// 3. 补 leading A：第 0 轴为 R 时前置 A=1
void PadLeadingOneA(std::vector<FuseAxisDesc>& axes)
{
    if (!axes.empty() && axes[0].isR) {
        axes.insert(axes.begin(), {1, false});
    }
}

// 4. 补 R 增广（纯 A 退化路径）：A=1（全 1 退化）→ 末尾补 [R=1] 变 AR（tail-R）；
//    A>1（如 N=1 且 C>1）→ 前置 [A=1, R=1] 变 ARA（tail-A）。
//    ⛔ A>1 时禁止末尾补 R=1 的 AR——tail R=1 而 A>1 会使 UB burst 长度塌到底
void PadRIfPureA(std::vector<FuseAxisDesc>& axes)
{
    bool hasR = false;
    for (const auto& a : axes) {
        hasR = hasR || a.isR;
    }
    if (hasR) {
        return;
    }
    if (axes[0].size == 1) {
        axes.push_back({1, true}); // AR，tail-R
    } else {
        axes.insert(axes.begin(), {1, true}); // [A=1, R=1, ...A] → ARA，tail-A
        axes.insert(axes.begin(), {1, false});
    }
}

// ---------------------------------------------------------------------------
// 4.1 Step 1 ComputeAUbFactor：联合爬坡定 aSplitIdx / aUbFactor / innerAProdAlign
// A、R 轴一起从最内轴向外爬坡，目标上界 cachelineTmp（一个 cache line 的
// 元素数）；R 轴参与 product 累乘但不进 innerAProdAlign。终止条件用 `>`
// 而非 `>=`（tail-A 下当 CeilAlign(LastA) == cachelineTmp 时仍吸入 LastA，
// 保证 innerAProdAlign 含 CeilAlign(LastA) 因子、aUnit 一定对齐）。
// ---------------------------------------------------------------------------
void ComputeAUbFactor(INTrainingUpdateGradGammaBetaCtx& ctx)
{
    const int64_t bsElem = ctx.blockSize / static_cast<int64_t>(sizeof(float)); // D_T=float，元素数取整用
    const int64_t cachelineTmp = FloorAlign(ctx.cacheLineSize / static_cast<int64_t>(sizeof(float)), bsElem);

    // (2) 联合爬坡：从最内轴向外吸入 product；尾轴（无论 A/R）一律 CeilAlign 到 block 对齐（burst 尾轴方向）
    int64_t product = 1;
    int32_t idx = ctx.axisNum - 1;
    while (idx >= 0) {
        int64_t axisSize = (idx == ctx.axisNum - 1) ? CeilAlign(ctx.axisShape[idx], bsElem) : ctx.axisShape[idx];
        if (product * axisSize > cachelineTmp) {
            break;
        } // 用 > 而非 >=（见上）
        product *= axisSize;
        idx--;
    }

    // (3) 切分点判定：idx<0 全驻 → aSplitIdx=0；idx 偶（A）→ 切该轴；idx 奇（R）→ 左移到左侧第一根 A
    if (idx < 0) {
        ctx.aSplitIdx = 0;
        ctx.aUbFactor = ctx.axisShape[0];
    } else if (idx % 2 == 0) { // A 轴（A 起头+严格交替，偶下标=A）
        ctx.aSplitIdx = idx;
        ctx.aUbFactor = std::min(cachelineTmp / product, ctx.axisShape[idx]); // 向下取整
    } else {                                                                  // R 轴不能作 A 切分点
        ctx.aSplitIdx = idx - 1;
        ctx.aUbFactor = 1; // 每 chunk 取 1（R 左侧必为 A）
    }

    // (4) innerAProdAlign：只统计 aSplitIdx 右侧的 A 轴（不含切分轴），tail-A 时最内 A 轴 CeilAlign
    ctx.innerAProdAlign = 1;
    const bool isTailA = (ctx.axisNum % 2 == 1);
    for (int32_t k = ctx.aSplitIdx + 2; k < ctx.axisNum; k += 2) {
        if (k == ctx.axisNum - 1 && isTailA) {
            ctx.innerAProdAlign *= CeilAlign(ctx.axisShape[k], bsElem);
        } else {
            ctx.innerAProdAlign *= ctx.axisShape[k];
        }
    }
    // aUnit = aUbFactor × innerAProdAlign（UB 内 A 维元素数；tail-A 下 aUnit 一定 block 对齐）
}

// ---------------------------------------------------------------------------
// 4.2 Step 2 ComputeRUbFactor：UB 预算反解 r_i_max + R 端 Climb
// 先算 postBufSize，再用 UB 预算反解每核单 chunk 的 R 元素上限 r_i_max，
// R 端从最内 R 轴向外爬坡（本算子 rseg=1 恒单根 R 轴）。
// ---------------------------------------------------------------------------
ge::graphStatus ComputeRUbFactor(gert::TilingContext* context, INTrainingUpdateGradGammaBetaCtx& ctx)
{
    const int64_t bsElem = ctx.blockSize / static_cast<int64_t>(sizeof(float));
    const int64_t maxDtypeSize = std::max(static_cast<int64_t>(sizeof(float)),
                                          static_cast<int64_t>(sizeof(float))); // fp32: 4，字节容量用
    const int64_t aUnit = ctx.aUbFactor * ctx.innerAProdAlign;
    const int64_t ubAvailable = ctx.ubSize - ctx.cacheBufUbSize; // 先扣固定 16KB

    // 1) postBufSize：post 阶段单份字节（1D，必须 blockSize 对齐）
    ctx.postBufSize = CeilAlign(aUnit * maxDtypeSize, ctx.blockSize);

    // 2) UB 预算反解 r_i_max（P_pre=1、P_pre_ext=1、P_post=1，1 表代入）
    const int64_t aOnlyBytes = 1 * ctx.postBufSize;                   // P_post × postBufSize
    const int64_t bytesPerRElem = (1 + 1) * aUnit * maxDtypeSize;     // (P_pre+P_pre_ext) × aUnit × maxDtypeSize
    const int64_t rImax = (ubAvailable - aOnlyBytes) / bytesPerRElem; // 向下取整
    OP_CHECK_IF(rImax <= 0, OP_LOGE(context, "r_i_max=%ld not positive, aUnit=%ld", rImax, aUnit),
                return ge::GRAPH_FAILED);

    // 3) R 端 Climb：从最内 R 轴向外吸入 innerRProdAlign（本算子 rseg=1，恒单根 R 轴）
    const bool isTailR = (ctx.axisNum % 2 == 0);
    const int32_t lastRIdx = (ctx.axisNum % 2 == 0) ? ctx.axisNum - 1 : ctx.axisNum - 2; // 最大奇数下标
    ctx.innerRProdAlign = 1;
    ctx.rSplitIdx = lastRIdx;
    while (ctx.rSplitIdx > 1) {
        int64_t axisSize = (ctx.rSplitIdx == lastRIdx && isTailR) ?
                               CeilAlign(ctx.axisShape[ctx.rSplitIdx], bsElem) // 尾轴 R 先对齐再比较
                               :
                               ctx.axisShape[ctx.rSplitIdx];
        if (axisSize * ctx.innerRProdAlign > rImax) {
            break;
        }
        ctx.innerRProdAlign *= axisSize;
        ctx.rSplitIdx -= 2; // 向外移动一根 R 轴（跳过中间 A 轴）
    }

    // 4) rUbFactor / rUbFactorAlign
    ctx.rUbFactor = std::min(rImax / ctx.innerRProdAlign, ctx.axisShape[ctx.rSplitIdx]);
    const bool isBurstTailR = isTailR && (ctx.rSplitIdx == lastRIdx);
    if (isBurstTailR) {
        if (ctx.rUbFactor < ctx.axisShape[ctx.rSplitIdx]) {
            ctx.rUbFactor = FloorAlign(ctx.rUbFactor, bsElem); // 切多 chunk：burst 尾轴方向 block 对齐
            OP_CHECK_IF(ctx.rUbFactor == 0, OP_LOGE(context, "rUbFactor underflows one block, rImax=%ld", rImax),
                        return ge::GRAPH_FAILED);
            ctx.rUbFactorAlign = ctx.rUbFactor;
        } else {
            ctx.rUbFactorAlign = CeilAlign(ctx.rUbFactor, bsElem); // 整轴：CeilAlign 后校验不超预算
            if (ctx.rUbFactorAlign * ctx.innerRProdAlign > rImax) {
                ctx.rUbFactor = FloorAlign(ctx.rUbFactor, bsElem); // 放大后超预算，退回切多 chunk
                OP_CHECK_IF(ctx.rUbFactor == 0, OP_LOGE(context, "rUbFactor underflows one block"),
                            return ge::GRAPH_FAILED);
                ctx.rUbFactorAlign = ctx.rUbFactor;
            }
        }
    } else {
        ctx.rUbFactorAlign = ctx.rUbFactor; // 非 burst 尾轴方向，不需要对齐
    }
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// 4.3 Step 3 ExpandAIfRFullyLoaded：所有 R 全驻后扩 A
// 若 rUbFactor == axisShape[rSplitIdx] 且 rSplitIdx 已在最外 R（本算子 rseg=1，
// 即 R 单轴全载），用剩余 UB 反解更大的 aUnitMax 回头扩 A（重做 A 端爬坡，
// 只爬 A 轴）。
// ---------------------------------------------------------------------------
void ExpandAIfRFullyLoaded(INTrainingUpdateGradGammaBetaCtx& ctx)
{
    const bool noOuterR = (ctx.rSplitIdx == 1); // rseg=1：R 单轴即最外 R
    if (ctx.rUbFactor != ctx.axisShape[ctx.rSplitIdx] || !noOuterR) {
        return;
    }

    const int64_t maxDtypeSize = 4; // fp32
    const int64_t bsElem = ctx.blockSize / static_cast<int64_t>(sizeof(float));
    const int64_t ubAvailable = ctx.ubSize - ctx.cacheBufUbSize;
    const int64_t rPaddedElems = ctx.rUbFactorAlign * ctx.innerRProdAlign;

    // 1) 解 aUnitMax：R 端固定占用代回预算不等式提公因式
    //    (P_pre+P_pre_ext) × aUnitMax × rPaddedElems × 4 + P_post × aUnitMax × 4 ≤ ubAvailable
    int64_t aUnitMax = ubAvailable / (maxDtypeSize * ((1 + 1) * rPaddedElems + 1));
    int64_t aTotalProd = 1;
    for (int32_t k = 0; k < ctx.axisNum; k += 2) {
        aTotalProd *= ctx.axisShape[k];
    }
    aUnitMax = std::min(aUnitMax, aTotalProd); // 不超过所有 A 轴总乘积
    // 2) ★ cacheBuf 硬约束：R 全驻即 cacheCount=1，aUnitMax ≤ cacheBufUbSize/sizeof(float)=4096（不钳制会树溢出）
    aUnitMax = std::min(aUnitMax, ctx.cacheBufUbSize / static_cast<int64_t>(sizeof(float)));
    if (ctx.axisNum % 2 == 1) {                  // tail-A：aUnit 是 burst 尾轴方向
        aUnitMax = FloorAlign(aUnitMax, bsElem); // ⚠ 必须在 min(∏A) 钳制之后 FloorAlign
    }

    if (aUnitMax > ctx.aUbFactor * ctx.innerAProdAlign) { // 扩 A 无效时保持 Step 1 结果
        // 3) 重做 A 端爬坡（只爬 A 轴，R 已全驻不参与 product）
        int64_t product = 1;
        int32_t idx = (ctx.axisNum % 2 == 1) ? ctx.axisNum - 1 : ctx.axisNum - 2; // LastAAxisIdx
        while (idx >= 0) {
            int64_t axisSize = (idx == ctx.axisNum - 1 && ctx.axisNum % 2 == 1) ?
                                   CeilAlign(ctx.axisShape[idx], bsElem) :
                                   ctx.axisShape[idx];
            if (product * axisSize > aUnitMax) {
                break;
            }
            product *= axisSize;
            idx -= 2;
        }
        if (idx < 0) {
            ctx.aSplitIdx = 0;
            ctx.aUbFactor = ctx.axisShape[0];
        } else {
            ctx.aSplitIdx = idx;
            ctx.aUbFactor = std::min(aUnitMax / product, ctx.axisShape[idx]);
        }
        // 重算 innerAProdAlign（同 4.1 (4)）
        ctx.innerAProdAlign = 1;
        for (int32_t k = ctx.aSplitIdx + 2; k < ctx.axisNum; k += 2) {
            ctx.innerAProdAlign *= (k == ctx.axisNum - 1 && ctx.axisNum % 2 == 1) ?
                                       CeilAlign(ctx.axisShape[k], bsElem) :
                                       ctx.axisShape[k];
        }
        // 扩 A 后 aUnit 增大 → postBufSize 重算（rUbFactor 不变，R 已全驻，预算仍满足）
        ctx.postBufSize = CeilAlign(ctx.aUbFactor * ctx.innerAProdAlign * maxDtypeSize, ctx.blockSize);
    }
}

// ---------------------------------------------------------------------------
// 4.5 EMPTY_R UB 切分（empty 模板专用，按 a 元素数切）
// aUbFactor 4 约束取 min（P_post(empty) = 1）；EMPTY_A 无 UB 切分（零计算零 IO）。
// ---------------------------------------------------------------------------
void ComputeEmptyRTiling(INTrainingUpdateGradGammaBetaCtx& ctx)
{
    constexpr int64_t MAX_SINGLE_UB_BYTES = 64 * 1024; // 单 buf 封顶 64KB
    constexpr int64_t MIN_BYTES_PER_CORE = 4096;       // 4KB buffer 下界
    const int64_t maxDtypeSize = 4;                    // fp32
    const int64_t aTotal = ctx.aTotalEmpty;            // ∏(所有 A 轴 size)，>0（EMPTY_R 前提）

    // c) UB 上限：maxBufSize = min(ubSize / P_post, 64KB) → max_ub_factor
    const int64_t maxUbFactor = std::min(ctx.ubSize / 1, MAX_SINGLE_UB_BYTES) / maxDtypeSize;
    // a) 4KB 下界 → min_a_per_core；b) 优先多核 → CeilDiv(aTotal, coreNum)
    const int64_t minAPerCore = CeilDiv(MIN_BYTES_PER_CORE, maxDtypeSize);
    int64_t aUbFactor = std::max(minAPerCore, CeilDiv(aTotal, ctx.coreNum));
    aUbFactor = std::min(aUbFactor, maxUbFactor);
    aUbFactor = std::min(aUbFactor, aTotal); // d) aTotal 兜底
    aUbFactor = std::max<int64_t>(aUbFactor, 1);

    ctx.aUbFactor = aUbFactor;
    // postBufSize：唯一分配的 buffer（Duplicate(0) 落点 + CopyOut 源），单份至少 1 个 block
    ctx.postBufSize = CeilAlign(std::max(aUbFactor * maxDtypeSize, ctx.blockSize), ctx.blockSize);
    // aTotal == 0 不会走到 EMPTY_R（A 有 0 已被 EMPTY_A 抢走）
}

// ---------------------------------------------------------------------------
// 5.1 ComputeFusedALoopSplit：外层 A loop 扁平 + 大小核均衡
// 切分点左侧轴 + 切分轴 .o → 循环；切分轴 .i + 右侧轴 → 驻 UB。
// ---------------------------------------------------------------------------
void ComputeFusedALoopSplit(INTrainingUpdateGradGammaBetaCtx& ctx)
{
    // aSplitChunkCnt = CeilDiv(切分轴 size, aUbFactor)；整轴即 aUbFactor==axisSize → 1
    ctx.aSplitChunkCnt = CeilDiv(ctx.axisShape[ctx.aSplitIdx], ctx.aUbFactor);

    // aLoopCntTotal = ∏(aSplitIdx 左侧外层 A 轴) × aSplitChunkCnt
    // 线性编码 row-major（aSplitIdx chunk 在最内）；解码先 % aSplitChunkCnt 再逐轴 % /（UnravelALoop）
    int64_t outerAProd = 1;
    for (int32_t k = 0; k < ctx.aSplitIdx; k += 2) { // 偶下标 = A
        outerAProd *= ctx.axisShape[k];
    }
    ctx.aLoopCntTotal = outerAProd * ctx.aSplitChunkCnt;

    // 大小核均衡（核数动态取自 GetCoreNumAiv()，禁止硬编码）：前 aBigCoreCnt 核多 1 块，最大负载差 ≤ 1
    ctx.aSmallCoreLoopCnt = ctx.aLoopCntTotal / ctx.coreNum;
    ctx.aBigCoreCnt = static_cast<int32_t>(ctx.aLoopCntTotal % ctx.coreNum);
    ctx.aBigCoreLoopCnt = ctx.aSmallCoreLoopCnt + (ctx.aBigCoreCnt > 0 ? 1 : 0);
    ctx.usedCoreNum = (ctx.aSmallCoreLoopCnt > 0) ? static_cast<int32_t>(ctx.coreNum) :
                                                    ctx.aBigCoreCnt; // ==0 等价仅前 aBigCoreCnt 核工作
}

// ---------------------------------------------------------------------------
// 5.2 ComputeRLoopCnt：R 外层循环总数
// ---------------------------------------------------------------------------
void ComputeRLoopCnt(INTrainingUpdateGradGammaBetaCtx& ctx)
{
    int64_t outerRProd = 1;
    for (int32_t k = 1; k < ctx.rSplitIdx; k += 2) { // 奇下标 = R，rSplitIdx 左侧外层 R 轴
        outerRProd *= ctx.axisShape[k];
    }
    ctx.rLoopCntTotal = outerRProd * CeilDiv(ctx.axisShape[ctx.rSplitIdx], ctx.rUbFactor);
}

// ---------------------------------------------------------------------------
// 5.3 EMPTY_R 多核切分（大小核均衡，按 a 元素数切）
// ---------------------------------------------------------------------------
void ComputeEmptyRMultiCore(INTrainingUpdateGradGammaBetaCtx& ctx)
{
    const int64_t aTotal = ctx.aTotalEmpty;
    const int64_t aLoopCntTotal = CeilDiv(aTotal, ctx.aUbFactor);
    ctx.aSmallCoreLoopCnt = aLoopCntTotal / ctx.coreNum;
    ctx.aBigCoreCnt = static_cast<int32_t>(aLoopCntTotal % ctx.coreNum);
    ctx.aBigCoreLoopCnt = ctx.aSmallCoreLoopCnt + (ctx.aBigCoreCnt > 0 ? 1 : 0);
    ctx.usedCoreNum = (ctx.aSmallCoreLoopCnt > 0) ? static_cast<int32_t>(ctx.coreNum) :
                                                    std::max<int64_t>(ctx.aBigCoreCnt, 1);
}

// ---------------------------------------------------------------------------
// 6.1 Group 触发判定 ShouldUseGroup
// 阈值取 coreNum/2：A×R 2D 分核时 A 切片不可再分（UB 切分后最小调度单元），
// aOuter > coreNum/2 时即使 rGroupCnt=2 也会 usedCoreNum > coreNum → SyncAll 挂死
// ---------------------------------------------------------------------------
bool ShouldUseGroup(const INTrainingUpdateGradGammaBetaCtx& ctx)
{
    // aOuter = aLoopCntTotal（A 方向外层总 chunk 数）；rOuter = rLoopCntTotal（R 方向外层总数）
    if (ctx.aLoopCntTotal > ctx.coreNum / 2) {
        return false;
    } // A 够分核 → base
    if (ctx.rLoopCntTotal <= 1) {
        return false;
    } // R 无并行度 → base
    return true; // A 用不满核 且 R 有并行度 → group
}

// ---------------------------------------------------------------------------
// 6.2 ComputeGroupSplit：A×R 2D 分核
// ---------------------------------------------------------------------------
void ComputeGroupSplit(INTrainingUpdateGradGammaBetaCtx& ctx)
{
    const int64_t aOuter = ctx.aLoopCntTotal;
    const int64_t rOuter = ctx.rLoopCntTotal;
    const int64_t totalOuter = aOuter * rOuter;

    const int64_t perCoreNum = CeilDiv(totalOuter, ctx.coreNum);
    int64_t numBlocks = CeilDiv(totalOuter, perCoreNum);

    // 对齐到 aOuter——保 2D 网格整齐、负载均匀（aOuter < numBlocks 恒成立，由触发条件保证）
    if (CeilAlign(numBlocks, aOuter) <= ctx.coreNum) {
        numBlocks = CeilAlign(numBlocks, aOuter);
    } else {
        numBlocks = FloorAlign(numBlocks, aOuter);
    }

    ctx.usedCoreNum = static_cast<int32_t>(numBlocks);
    ctx.rGroupCnt = numBlocks / aOuter; // 整除（numBlocks 已对齐 aOuter）
    ctx.isGroup = true;
    // aPerCore = 1 恒成立：numBlocks 是 aOuter 的倍数 → 每核只处理 1 个 A chunk
}

// ---------------------------------------------------------------------------
// 6.4 Workspace 分配（SetWorkspaceSize）
// base/empty：ws[0] = sysWorkspaceSize（无用户 workspace，必须显式设置）；
// group：ws[0] = sysWorkspaceSize + rGroupCnt × aTotal × sizeof(fp32)，
//        布局 [rGroupCnt, aTotal] fp32 dense 行优先（Tuple Reduce 复用，禁止 ×2）
// ---------------------------------------------------------------------------
ge::graphStatus SetWorkspaceSize(gert::TilingContext* context, const INTrainingUpdateGradGammaBetaCtx& ctx)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    size_t usrSize = 0;
    if (ctx.isGroup) {
        // aTotal = ∏ 所有 A 轴 size（合轴后）；布局 [rGroupCnt, aTotal] fp32 dense 行优先
        int64_t aTotal = 1;
        for (int32_t k = 0; k < ctx.axisNum; k += 2) {
            aTotal *= ctx.axisShape[k];
        }
        usrSize = static_cast<size_t>(ctx.rGroupCnt) * static_cast<size_t>(aTotal) * sizeof(float);
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    currentWorkspace[0] = usrSize + sysWorkspaceSize; // base/empty：usrSize=0，仅 sysWorkspaceSize（必须显式设置）
    OP_LOGI(context, "Set ws size:%lu, usrSize:%lu", currentWorkspace[0], usrSize);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// 7.2 FillAndLogTilingData（base / group，Generic struct 全字段 + OP_LOGI 全量打印）
// axisStride：row-major dense（3.5）：axisStride[i] = ∏_{j>i} axisShape[j]
// ---------------------------------------------------------------------------
ge::graphStatus FillAndLogTilingData(gert::TilingContext* context, const INTrainingUpdateGradGammaBetaCtx& ctx)
{
    INTrainingUpdateGradGammaBetaTilingData* td = context->GetTilingData<INTrainingUpdateGradGammaBetaTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    OP_CHECK_IF(memset_s(td, sizeof(INTrainingUpdateGradGammaBetaTilingData), 0,
                         sizeof(INTrainingUpdateGradGammaBetaTilingData)) != EOK,
                OP_LOGE(context, "Memset tilingdata error"), return ge::GRAPH_FAILED);

    int64_t axisStride[MAX_PATTERN_RANK] = {0};
    for (int32_t i = 0; i < ctx.axisNum; ++i) { // row-major dense（3.5）
        int64_t prod = 1;
        for (int32_t j = i + 1; j < ctx.axisNum; ++j) {
            prod *= ctx.axisShape[j];
        }
        axisStride[i] = prod;
    }
    // ─── pattern 描述 ───
    td->axisNum = ctx.axisNum;
    for (int32_t i = 0; i < MAX_PATTERN_RANK; ++i) {
        td->axisShape[i] = (i < ctx.axisNum) ? ctx.axisShape[i] : 1;
        td->axisStride[i] = (i < ctx.axisNum) ? axisStride[i] : 0;
    }
    // ─── 多核切分 ───
    td->aLoopCntTotal = ctx.aLoopCntTotal;
    td->aSplitChunkCnt = ctx.aSplitChunkCnt;
    td->aBigCoreLoopCnt = ctx.aBigCoreLoopCnt;
    td->aSmallCoreLoopCnt = ctx.aSmallCoreLoopCnt;
    td->aBigCoreCnt = ctx.aBigCoreCnt;
    td->usedCoreNum = ctx.usedCoreNum;
    // ─── UB 切分 ───
    td->aSplitIdx = ctx.aSplitIdx;
    td->rSplitIdx = ctx.rSplitIdx;
    td->aUbFactor = ctx.aUbFactor;
    td->rUbFactor = ctx.rUbFactor;
    td->rUbFactorAlign = ctx.rUbFactorAlign;
    td->innerAProdAlign = ctx.innerAProdAlign;
    td->innerRProdAlign = ctx.innerRProdAlign;
    // ─── 外层 R loop ───
    td->rLoopCntTotal = ctx.rLoopCntTotal;
    // ─── UB buffer 字节数 ───
    td->preBufSize = ctx.preBufSize;
    td->postBufSize = ctx.postBufSize;
    td->cacheBufUbSize = 16 * 1024;
    // ─── group 模板 ───
    td->rGroupCnt = ctx.rGroupCnt; // base 不读（tiling data 结构 2.1）

    // OP_LOGI 全量打印（TilingData 每字段必须打印；数组拼接为字符串）
    OP_LOGI(context, "INTrainingUpdateGradGammaBeta tiling: axisNum=%d usedCoreNum=%d isGroup=%d", td->axisNum,
            td->usedCoreNum, static_cast<int>(ctx.isGroup));
    OP_LOGI(context, "  aSplitIdx=%d aUbFactor=%ld rSplitIdx=%d rUbFactor=%ld rUbFactorAlign=%ld", td->aSplitIdx,
            td->aUbFactor, td->rSplitIdx, td->rUbFactor, td->rUbFactorAlign);
    OP_LOGI(context, "  innerAProdAlign=%ld innerRProdAlign=%ld rLoopCntTotal=%ld", td->innerAProdAlign,
            td->innerRProdAlign, td->rLoopCntTotal);
    OP_LOGI(context, "  UB: preBuf=%ld postBuf=%ld cache=%ld", td->preBufSize, td->postBufSize, td->cacheBufUbSize);
    OP_LOGI(
        context,
        "  aLoopCntTotal=%ld aSplitChunkCnt=%ld aBigCoreLoopCnt=%ld aSmallCoreLoopCnt=%ld aBigCoreCnt=%d rGroupCnt=%ld",
        td->aLoopCntTotal, td->aSplitChunkCnt, td->aBigCoreLoopCnt, td->aSmallCoreLoopCnt, td->aBigCoreCnt,
        td->rGroupCnt);
    std::string shapeStr = "[";
    for (int32_t i = 0; i < td->axisNum; ++i) {
        if (i > 0) {
            shapeStr += ", ";
        }
        shapeStr += std::to_string(td->axisShape[i]);
    }
    shapeStr += "]";
    OP_LOGI(context, "  axisShape=%s", shapeStr.c_str());
    std::string strideStr = "[";
    for (int32_t i = 0; i < td->axisNum; ++i) {
        if (i > 0) {
            strideStr += ", ";
        }
        strideStr += std::to_string(td->axisStride[i]);
    }
    strideStr += "]";
    OP_LOGI(context, "  axisStride=%s", strideStr.c_str());
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// 7.3 FillEmptyTilingData（独立 struct，EMPTY_A / EMPTY_R 共用）
// EMPTY_A：usedCoreNum=0 + 其余字段全 0（memset 兜底）+ SetBlockDim(1)
// ---------------------------------------------------------------------------
ge::graphStatus FillEmptyTilingData(gert::TilingContext* context, const INTrainingUpdateGradGammaBetaCtx& ctx)
{
    INTrainingUpdateGradGammaBetaEmptyTilingData*
        td = context->GetTilingData<INTrainingUpdateGradGammaBetaEmptyTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    OP_CHECK_IF(memset_s(td, sizeof(INTrainingUpdateGradGammaBetaEmptyTilingData), 0,
                         sizeof(INTrainingUpdateGradGammaBetaEmptyTilingData)) != EOK,
                OP_LOGE(context, "Memset empty tilingdata error"), return ge::GRAPH_FAILED);

    td->usedCoreNum = ctx.usedCoreNum; // EMPTY_A: 0（kernel 全核早退）；EMPTY_R: 切分核数
    td->aTotal = ctx.aTotalEmpty;      // EMPTY_A 不读（填 0）
    td->aUbFactor = ctx.aUbFactor;
    td->aBigCoreCnt = ctx.aBigCoreCnt;
    td->aBigCoreLoopCnt = ctx.aBigCoreLoopCnt;
    td->aSmallCoreLoopCnt = ctx.aSmallCoreLoopCnt;
    td->postBufSize = ctx.postBufSize;

    OP_LOGI(context,
            "INTrainingUpdateGradGammaBeta EMPTY: kind=%s aTotal=%ld aUbFactor=%ld usedCoreNum=%d "
            "aBigCoreCnt=%d aBigCoreLoopCnt=%ld aSmallCoreLoopCnt=%ld postBuf=%ld",
            (ctx.usedCoreNum == 0) ? "EMPTY_A" : "EMPTY_R", td->aTotal, td->aUbFactor, td->usedCoreNum, td->aBigCoreCnt,
            td->aBigCoreLoopCnt, td->aSmallCoreLoopCnt, td->postBufSize);
    return ge::GRAPH_SUCCESS;
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// 9 Tiling 整体结构：契约校验 → 空 tensor 短路 → 合轴四步 → UB 三步切分 →
// 多核切分 → ShouldUseGroup 二分 → 填 TilingData → SetTilingKey/SetBlockDim/
// SetWorkspaceSize（顺序不可换，前步通过才进后步）
// ---------------------------------------------------------------------------
ge::graphStatus INTrainingUpdateGradGammaBetaTilingFunc(gert::TilingContext* context)
{
    // Pinned guard: a null tiling context must be rejected, never dereferenced.
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    INTrainingUpdateGradGammaBetaCtx ctx;

    // ── 3.1 平台参数（5 参数 + 逐个非 0 校验）──
    OP_CHECK_IF(GetPlatformInfo(context, ctx) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo failed"),
                return ge::GRAPH_FAILED);

    // ── 3.2 契约校验（null → dtype → format → rank → shape 一致性 → 负维；
    //    任一失败 OP_LOGE_FOR_INVALID_*_WITH_REASON + GRAPH_FAILED，不进任何 tilingKey 分支）──
    OP_CHECK_IF(ValidateInputs(context, ctx) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ValidateInputs failed"),
                return ge::GRAPH_FAILED);

    // ===== 3.4 空 tensor 短路（合轴之前）=====
    const EmptyKind emptyKind = ClassifyEmptyTensor(ctx.xShape);
    if (emptyKind != EmptyKind::NONE) {
        if (emptyKind == EmptyKind::EMPTY_R) {
            // aTotal = ∏(原始 shape 非归约维)（不经合轴四步；>0 由 EMPTY_R 前提保证）
            ctx.aTotalEmpty = 1;
            for (size_t i = 1; i < ctx.xShape.size(); ++i) {
                ctx.aTotalEmpty *= ctx.xShape[i];
            }
            ComputeEmptyRTiling(ctx);    // 4.5：aUbFactor 4 约束 + postBufSize（封顶 64KB）
            ComputeEmptyRMultiCore(ctx); // 5.3：按 a 元素数切 + 大小核均衡
        }
        // else EMPTY_A：usedCoreNum=0，其余字段全 0（FillEmptyTilingData memset 兜底）
        OP_CHECK_IF(FillEmptyTilingData(context, ctx) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "FillEmptyTilingData failed"), return ge::GRAPH_FAILED);
        // 7.4：key = GET_TPL_TILING_KEY(0, 1) = 0b10 = 2；blockDim = max(usedCoreNum, 1)（EMPTY_A → 1，严禁 0）
        const uint64_t tilingKeyEmpty = GET_TPL_TILING_KEY(static_cast<uint64_t>(0U), static_cast<uint64_t>(1U));
        context->SetTilingKey(tilingKeyEmpty);
        context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(ctx.usedCoreNum, 1)));
        OP_CHECK_IF(SetWorkspaceSize(context, ctx) != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetWorkspaceSize failed"),
                    return ge::GRAPH_FAILED);
        OP_LOGI(context, "Set tilingKey=%lu (isGroup=0, isEmptyTensor=1), blockDim=%u", tilingKeyEmpty,
                static_cast<uint32_t>(std::max<int64_t>(ctx.usedCoreNum, 1)));
        return ge::GRAPH_SUCCESS;
    }

    // ===== 3.5 非空主路径：合轴四步（去 1 轴 → 合轴 → 补 leading A → 补 R 增广；顺序不可换）=====
    std::vector<FuseAxisDesc> fuseAxes;
    for (size_t i = 0; i < ctx.xShape.size(); ++i) {
        fuseAxes.push_back({ctx.xShape[i], i == 0}); // dim0 → R（axis=0 固定语义），dim1.. → A
    }
    DropSizeOneAxes(fuseAxes);
    FuseAxis(fuseAxes);
    PadLeadingOneA(fuseAxes);
    PadRIfPureA(fuseAxes);

    ctx.axisNum = static_cast<int32_t>(fuseAxes.size());
    for (int32_t i = 0; i < ctx.axisNum; ++i) {
        ctx.axisShape[i] = fuseAxes[static_cast<size_t>(i)].size;
    }
    // 合轴合法性校验：2 ≤ axisNum ≤ MAX_PATTERN_RANK(3)（防御性——本算子恒 ∈ {2, 3}）
    OP_CHECK_IF(ctx.axisNum < 2 || ctx.axisNum > MAX_PATTERN_RANK,
                OP_LOGE(context, "fused axisNum=%d out of [2, %d]", ctx.axisNum, MAX_PATTERN_RANK),
                return ge::GRAPH_FAILED);

    // ===== 4 UB 三步切分 =====
    ComputeAUbFactor(ctx); // 4.1 Step1：aSplitIdx/aUbFactor/innerAProdAlign
    OP_CHECK_IF(ComputeRUbFactor(context, ctx) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ComputeRUbFactor failed"),
                return ge::GRAPH_FAILED);
    ExpandAIfRFullyLoaded(ctx); // 4.3 Step3：R 全驻 → aUnitMax 反解扩 A（cacheBuf 4096 钳制）

    // ===== 5 多核切分 =====
    ComputeFusedALoopSplit(ctx); // 5.1：aLoopCntTotal + 大小核均衡 → usedCoreNum
    ComputeRLoopCnt(ctx);        // 5.2：rLoopCntTotal
    if (ShouldUseGroup(ctx)) {   // 6.1
        ComputeGroupSplit(ctx);  // 6.2：A×R 2D 分核 → rGroupCnt（aPerCore=1 恒成立）
        // 6.3 Group 必设（SyncAll 要求，防多核同步挂死）；base/empty 不设置
        OP_CHECK_IF(context->SetScheduleMode(1) != ge::GRAPH_SUCCESS, OP_LOGE(context, "Failed to set ScheduleMode!"),
                    return ge::GRAPH_FAILED);
    }

    // ===== 7.1/7.3 buffer 大小（postBufSize 已在 Step2/Step3 就绪）=====
    const int64_t maxDtypeSize = 4; // fp32 全链：max(sizeof(D_T), sizeof(float))
    ctx.preBufSize = ctx.aUbFactor * ctx.innerAProdAlign * ctx.rUbFactorAlign * ctx.innerRProdAlign * maxDtypeSize;

    // ===== 7.2 填 TilingData（Generic struct 全字段 + OP_LOGI）=====
    OP_CHECK_IF(FillAndLogTilingData(context, ctx) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "FillAndLogTilingData failed"), return ge::GRAPH_FAILED);

    // ===== 7.4 key = GET_TPL_TILING_KEY(isGroup, 0) → base=0 / group=1 =====
    const uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(ctx.isGroup ? 1U : 0U),
                                                  static_cast<uint64_t>(0U));
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(ctx.usedCoreNum, 1))); // 严禁 0、严禁超物理核数
    OP_CHECK_IF(SetWorkspaceSize(context, ctx) != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetWorkspaceSize failed"),
                return ge::GRAPH_FAILED);
    OP_LOGI(context, "Set tilingKey=%lu (isGroup=%d, isEmptyTensor=0), blockDim=%u", tilingKey,
            static_cast<int>(ctx.isGroup), static_cast<uint32_t>(std::max<int64_t>(ctx.usedCoreNum, 1)));
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// 8 Host 侧注册（无 TilingInputsDataDependency——无值依赖输入，2.1）。
// TilingParse：本算子无 host 侧编译期信息需要从 tiling 结果回填（无值依赖、
// 无 attr），直接返回 GRAPH_SUCCESS；INTrainingUpdateGradGammaBetaCompileInfo
// 为空结构体（声明于本文件配套 .h），保留注册位以对齐范式注册三件套形态。
// ---------------------------------------------------------------------------
static ge::graphStatus TilingParseForINTrainingUpdateGradGammaBeta([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(INTrainingUpdateGradGammaBeta)
    .Tiling(INTrainingUpdateGradGammaBetaTilingFunc)
    .TilingParse<INTrainingUpdateGradGammaBetaCompileInfo>(TilingParseForINTrainingUpdateGradGammaBeta);

} // namespace optiling
