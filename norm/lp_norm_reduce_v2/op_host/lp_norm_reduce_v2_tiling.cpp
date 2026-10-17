/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lp_norm_reduce_v2_tiling.cpp
 * \brief LpNormReduceV2算子的tiling实现（AscendC工程方式）
 *
 * 职责（对齐 canndev「axes 规范化 + 切分计划 + TilingData 填充」的 tiling 分工，
 * 切分计划由本文件显式计算，替代 TBE 的 AutoTiling PATTERN_REDUCE）：
 *
 *  1. 平台信息：AIV 核数（GetCoreNumAiv），用于行块多核分配；
 *  2. 输入校验：rank ∈ [0,8]、dtype ∈ {fp16, fp32, bf16}、numel 溢出保护；
 *  3. 属性解析：p（Float，值域 [0,+inf) ∪ {+inf/-inf 哨兵}，哨兵按家族约定
 *     编码为 2147483647.0/-2147483648.0，isclose 容差识别）；axes 规范化
 *     （空 -> 全轴、负轴 +rank 折算、去重、升序）并要求归约轴构成单个
 *     连续段（kernel 双通路数据布局约束）；keepdim/epsilon 透传；
 *  4. 轴融合：outer = ∏ 前缀非归约轴，R = ∏ 连续归约段，inner = ∏ 后缀
 *     非归约轴，输出 y 为 outer*inner 个连续元素（与 keepdim 无关）；
 *  5. 分支路由（TilingKey）：
 *       Mode: p==0 -> 0（非零计数）| p==1 -> 1 | p==2 -> 2 | +inf哨兵 -> 3
 *             | -inf哨兵 -> 4 | 其余 p>0 -> 5（log-exp，运行时 p_val）
 *       Inner: inner==1 -> 0（行归约通路，主流）| inner>1 -> 1（逐 r 累加通路）
 *  6. 多核：任务粒度 = ceil(outer/16) [* ceil(inner/128)]，BlockDim =
 *     min(核数, 任务数)，行块跨核均分（pl.range 步进分配，确定性归约）；
 *  7. 空张量：A==0（输出空）返回成功、BlockDim=1，kernel 空转；
 *     R==0（归约维长度 0）拒绝——p=+-inf 无单位元；求和类空归约按 aclnn
 *     家族约定由 API 层 FillScalar 填 0，不进入 kernel。
 *  8. workspace：无（归约在核内 UB 完成，确定性归约树）。
 */

#include <algorithm>
#include <cmath>
#include <set>
#include <vector>

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
// PyPTO 生成的头文件（顺序：tilingkey在前，tiling在后），路径由 pypto_include_tiling_gen() 注入。
// LpNormReduceV2Tiling 与 op_kernel/lp_norm_reduce_v2.py 中的同名 dataclass 共享布局，
// host 与 kernel 无需手写副本。
#include "LpNormReduceV2TilingKey_tilingkey.h"
#include "LpNormReduceV2Tiling_tiling.h"

namespace optiling {

// ---------------------------------------------------------------------------
// 常量（属性下标与 op_host/lp_norm_reduce_v2_def.cpp 声明序一致）
// ---------------------------------------------------------------------------
constexpr int64_t INPUT_X_IDX = 0;       // 唯一数据输入 x 的下标
constexpr int64_t ATTR_P_IDX = 0;        // attr p（Float，默认 2.0）
constexpr int64_t ATTR_AXES_IDX = 1;     // attr axes（ListInt，默认 {} = 全归约）
constexpr int64_t ATTR_KEEP_DIM_IDX = 2; // attr keepdim（Bool，默认 false）
constexpr int64_t ATTR_EPSILON_IDX = 3;  // attr epsilon（Float，默认 1e-12，Reduce 段不参与计算）

// kernel tile 几何（与 op_kernel/lp_norm_reduce_v2.py 一致）
constexpr int64_t TILE_ROWS = 16;
constexpr int64_t TILE_W = 128;
constexpr int64_t MAX_RANK = 8;

// p 值哨兵（家族约定：Float 属性无法稳定序列化 +-inf，全链路统一编码）
constexpr float INF_POS_SENTINEL = 2147483647.0f;
constexpr float INF_NEG_SENTINEL = -2147483648.0f;
constexpr float INF_SENTINEL_TOL = 1.0f; // isclose 容差：哨兵为整型精确值，1 ULP 内识别

// TilingKey 字段值（与 op_kernel/lp_norm_reduce_v2.py 的 LpNormReduceV2TilingKey 一致）
constexpr uint64_t MODE_P0 = 0;          // p == 0：非零计数
constexpr uint64_t MODE_P1 = 1;          // p == 1：绝对值求和
constexpr uint64_t MODE_P2 = 2;          // p == 2：平方和（vmul 连乘）
constexpr uint64_t MODE_PINF = 3;        // p == +inf 哨兵：max|x|
constexpr uint64_t MODE_PNEGINF = 4;     // p == -inf 哨兵：min|x|
constexpr uint64_t MODE_PGEN = 5;        // 其余 p > 0：log-exp 幂和（运行时 p_val）
constexpr uint64_t INNER_PATH1 = 0;      // inner == 1：行归约通路
constexpr uint64_t INNER_PATH2 = 1;      // inner > 1：逐 r 累加通路
constexpr uint64_t MULTISEG_OFF = 0;     // 单连续段（path1/path2）
constexpr uint64_t MULTISEG_SHALLOW = 1; // 非连续且 <=3 外层段/<=3 mid 轴（旧模板，逐字节不变）
constexpr uint64_t MULTISEG_DEEP = 2;    // 非连续且 4..6 槽（深模板，rank<=8 全覆盖）

// 多段通路容量（kernel 循环层数）：外层单轴段 <=6 + 最内段；mid 轴 <=6。
// rank<=8 时多段结构要求 >=2 归约轴 + >=1 夹层非归约轴，故
// segs = #reduce-1 <= 6、mid ⊆ non-reduce <= 6：6 槽即覆盖全部合法输入
// （axes 无限制）。超限仅在 rank>9 时可达，作为防御性校验保留（UT 直调覆盖）。
constexpr int64_t MAX_OUTER_SEGS = 6;
constexpr int64_t MAX_MID_AXES = 6;

// numel 溢出总闸（对齐 V1 LpNormReduce 口径）：非零维连乘（按最宽 fp32 元素
// 字节折算）超 int64 表示域时干净拒绝，杜绝溢出流入 stride/循环数计算。
constexpr int64_t FP32_BYTES = 4;
constexpr int64_t kNumelLimit = (std::numeric_limits<int64_t>::max() - 4096) / FP32_BYTES;

// ---------------------------------------------------------------------------
// TilingData 注册：字段与 PyPTO 生成的 LpNormReduceV2Tiling 一一对应。
// ---------------------------------------------------------------------------
BEGIN_TILING_DATA_DEF(LpNormReduceV2TilingData)
TILING_DATA_FIELD_DEF(int64_t, outer)
TILING_DATA_FIELD_DEF(int64_t, inner)
TILING_DATA_FIELD_DEF(int64_t, r_total)
TILING_DATA_FIELD_DEF(float, p_val)
TILING_DATA_FIELD_DEF(int64_t, mid_total)
TILING_DATA_FIELD_DEF(int64_t, mid_d0)
TILING_DATA_FIELD_DEF(int64_t, mid_d1)
TILING_DATA_FIELD_DEF(int64_t, mid_d2)
TILING_DATA_FIELD_DEF(int64_t, mid_d3)
TILING_DATA_FIELD_DEF(int64_t, mid_d4)
TILING_DATA_FIELD_DEF(int64_t, mid_d5)
TILING_DATA_FIELD_DEF(int64_t, mid_s0)
TILING_DATA_FIELD_DEF(int64_t, mid_s1)
TILING_DATA_FIELD_DEF(int64_t, mid_s2)
TILING_DATA_FIELD_DEF(int64_t, mid_s3)
TILING_DATA_FIELD_DEF(int64_t, mid_s4)
TILING_DATA_FIELD_DEF(int64_t, mid_s5)
TILING_DATA_FIELD_DEF(int64_t, o_stride_b)
TILING_DATA_FIELD_DEF(int64_t, o_stride_e)
TILING_DATA_FIELD_DEF(int64_t, seg0_len)
TILING_DATA_FIELD_DEF(int64_t, seg0_stride)
TILING_DATA_FIELD_DEF(int64_t, seg1_len)
TILING_DATA_FIELD_DEF(int64_t, seg1_stride)
TILING_DATA_FIELD_DEF(int64_t, seg2_len)
TILING_DATA_FIELD_DEF(int64_t, seg2_stride)
TILING_DATA_FIELD_DEF(int64_t, seg3_len)
TILING_DATA_FIELD_DEF(int64_t, seg3_stride)
TILING_DATA_FIELD_DEF(int64_t, seg4_len)
TILING_DATA_FIELD_DEF(int64_t, seg4_stride)
TILING_DATA_FIELD_DEF(int64_t, seg5_len)
TILING_DATA_FIELD_DEF(int64_t, seg5_stride)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(LpNormReduceV2, LpNormReduceV2TilingData)

// 编译信息结构体（本算子无静态编译期 tiling 信息）
struct LpNormReduceV2CompileInfo {};

/*!
 * \brief axes 规范化与连续段校验
 *
 * 空 axes（nullptr 或 size==0）-> 全轴 [0, rank)；负轴 +rank 折算到 [0, rank)；
 * 越界拒绝；转正后同轴去重（首次出现生效）；升序排序保证合轴确定性。
 * 归约轴连续时走单段双通路（列 stride 恒为 1）；非连续多段（如 axes={0,2}）
 * 走 MultiSeg fiber 通路（rank<=8 内任意轴集合均支持）。
 */
static bool NormalizeAxes(const char* nodeName, const gert::TypedContinuousVector<int64_t>* axesVec, int64_t rank,
                          std::vector<int64_t>& reduceAxes)
{
    const int64_t axesNum = (axesVec == nullptr) ? 0 : static_cast<int64_t>(axesVec->GetSize());
    std::set<int64_t> seen;
    reduceAxes.clear();
    if (axesNum == 0) {
        for (int64_t i = 0; i < rank; ++i) {
            reduceAxes.push_back(i);
        }
        return true;
    }
    const int64_t* data = axesVec->GetData();
    if (data == nullptr) {
        OP_LOGE(nodeName, "axes ListInt attr data ptr is null");
        return false;
    }
    for (int64_t i = 0; i < axesNum; ++i) {
        const int64_t v = data[i];
        if (v < -rank || v >= rank) {
            OP_LOGE(nodeName, "axes[%ld] = %ld is out of range [-%ld, %ld)", static_cast<long>(i), static_cast<long>(v),
                    static_cast<long>(rank), static_cast<long>(rank));
            return false;
        }
        const int64_t norm = (v < 0) ? (v + rank) : v;
        (void)seen.insert(norm); // 重复轴按首次出现去重
    }
    reduceAxes.assign(seen.begin(), seen.end()); // set 迭代即升序；非连续由多段通路承接
    return true;
}

/*!
 * \brief 多段轴分析（非连续 axes 的 fiber 循环参数）
 *
 * 归约轴拆为单轴段：最内归约轴保留 [r_total, inner] 列批量；其余（<=3）为
 * 外层 r 循环层（字节偏移进 addptr 基址）。夹在归约轴之间的非归约轴（mid，
 * <=3 个）构成行外层循环（混合进制，低位=最后一个 mid 轴）。前缀非归约轴为
 * 行（规则 stride）。全部地址 stride 分两套单位：addptr 用字节，make_tensor
 * 用元素。
 */
struct MultiSegPlan {
    bool multiSeg = false;                  // true = 非单连续段（走 MultiSeg 通路）
    bool innermostInvalid = false;          // P1 容量超限 / P4 空归约轴 -> 调用方报错
    bool deep = false;                      // 超出旧 3 槽容量 -> 深模板（TilingKey.MultiSeg=2）
    int64_t outer = 1;                      // 前缀非归约轴积（行）
    int64_t inner = 1;                      // 最内归约轴之后的非归约轴积（列宽）
    int64_t rTotal = 1;                     // 最内归约轴长度
    int64_t midTotal = 1;                   // mid 轴积（行外层循环数）
    int64_t midD[6] = {1, 1, 1, 1, 1, 1};   // 混合进制（低位在前；1=该位不存在）
    int64_t midS[6] = {0, 0, 0, 0, 0, 0};   // mid 轴地址 stride（字节）
    int64_t oStrideB = 0;                   // 行 stride（字节， addptr）
    int64_t oStrideE = 1;                   // 行 stride（元素， make_tensor）
    int64_t segLen[6] = {0, 0, 0, 0, 0, 0}; // 外层单轴段长度（0=无）
    int64_t segStr[6] = {0, 0, 0, 0, 0, 0}; // 外层段 stride（字节）
};

static MultiSegPlan PlanSegments(const std::vector<int64_t>& xShape, const std::vector<int64_t>& reduceAxes,
                                 int64_t rank, int64_t dtypeSize)
{
    MultiSegPlan p;
    // 连续性：单段且夹层无非归约轴 -> 单连续段（midTotal==1 且外层段数==0）
    bool contiguous = true;
    for (size_t i = 1; i < reduceAxes.size(); ++i) {
        if (reduceAxes[i] != reduceAxes[i - 1] + 1) {
            contiguous = false;
            break;
        }
    }
    const int64_t firstRed = reduceAxes.front();
    const int64_t innermostAxis = reduceAxes.back();
    if (contiguous) {
        // 单连续段：中间无夹层轴（段连续则 [firstRed, innermostAxis] 全为归约轴）
        p.multiSeg = false;
        return p; // 现有 outer/rTotal/inner 语义由主 tiling 填充
    }
    p.multiSeg = true;

    std::set<int64_t> red(reduceAxes.begin(), reduceAxes.end());
    auto strideElems = [&](int64_t axis) {
        int64_t s = 1;
        for (int64_t j = axis + 1; j < rank; ++j) {
            s *= xShape[static_cast<size_t>(j)];
        }
        return s;
    };
    auto strideBytes = [&](int64_t axis) { return strideElems(axis) * dtypeSize; };

    // 前缀非归约轴（首个归约轴之前）：最内一个作行块（规则 stride），
    // 其余并入 mid（行主序线性化支持任意轴集合）；outer==1 时行块单行。
    std::vector<int64_t> prefixAxes;
    for (int64_t i = 0; i < firstRed; ++i) {
        if (red.count(i) == 0) {
            prefixAxes.push_back(i);
        }
    }
    // inner：最内归约轴之后的非归约轴
    for (int64_t i = innermostAxis + 1; i < rank; ++i) {
        if (red.count(i) == 0) {
            p.inner *= xShape[static_cast<size_t>(i)];
        }
    }
    p.rTotal = xShape[static_cast<size_t>(innermostAxis)];
    // mid：夹层非归约轴（firstRed..innermostAxis）
    std::vector<int64_t> midAxes;
    for (int64_t i = firstRed; i <= innermostAxis; ++i) {
        if (red.count(i) == 0) {
            midAxes.push_back(i);
        }
    }
    // ========================================================
    // P2 修复：≥2 前缀轴时全部并入 mid（多前缀轴行块 stride 不均匀，
    // 不能作为 tile 行维度）；≤1 前缀轴保持原行为（单轴 stride 均匀）。
    // 并入 mid 后 y 布局 [1, prefix*mid, inner] 的行主序恰好等于
    // y 的原轴序（前缀轴在 y 中排在夹层轴之前）。
    // ========================================================
    if (prefixAxes.size() <= 1) {
        if (prefixAxes.empty()) {
            p.outer = 1;
            p.oStrideE = 1;
            p.oStrideB = 0; // row_off 恒 0，基址偏移不依赖行
        } else {
            const int64_t lastPrefix = prefixAxes.back();
            p.outer = xShape[static_cast<size_t>(lastPrefix)];
            p.oStrideE = strideElems(lastPrefix);
            p.oStrideB = p.oStrideE * dtypeSize;
        }
    } else {
        // ≥2 前缀轴：全部并入 mid（原轴序：前缀轴在夹层轴之前）
        p.outer = 1;
        p.oStrideE = 1;
        p.oStrideB = 0;
        midAxes.insert(midAxes.begin(), prefixAxes.begin(), prefixAxes.end());
    }
    // 槽位分级：超旧 3 槽容量 -> 深模板（TilingKey.MultiSeg=2，4..6 槽）；
    // 超 6 槽 fail-fast 拒绝（rank<=8 内不可达：segs<=6、mid<=6 恒成立，
    // 仅 rank>=9 直调可触发，防御性保留）。
    // 注意：必须在 ≥2 前缀轴并入 mid 之后判定（前缀轴参与 mid 槽位占用）。
    const int64_t outerSegCount = static_cast<int64_t>(reduceAxes.size()) - 1;
    const bool overLegacy = (outerSegCount > 3) || (static_cast<int64_t>(midAxes.size()) > 3);
    if (outerSegCount > MAX_OUTER_SEGS || static_cast<int64_t>(midAxes.size()) > MAX_MID_AXES) {
        p.innermostInvalid = true;
        return p;
    }
    p.deep = overLegacy;
    p.midTotal = 1;
    for (int64_t a : midAxes) {
        p.midTotal *= xShape[static_cast<size_t>(a)];
    }
    // 混合进制：低位 = 最后一个 mid 轴（行主序线性化）
    for (int64_t slot = 0; slot < MAX_MID_AXES; ++slot) {
        const int64_t idx = static_cast<int64_t>(midAxes.size()) - 1 - slot; // 反转
        if (idx >= 0) {
            const int64_t axis = midAxes[static_cast<size_t>(idx)];
            p.midD[slot] = xShape[static_cast<size_t>(axis)];
            p.midS[slot] = strideBytes(axis);
        } else {
            p.midD[slot] = 1;
            p.midS[slot] = 0;
        }
    }
    // 外层单轴段：除最内归约轴外的全部归约轴（升序），最多 3 个
    std::vector<int64_t> outerAxes;
    for (int64_t a : reduceAxes) {
        if (a != innermostAxis) {
            outerAxes.push_back(a);
        }
    }
    for (int64_t slot = 0; slot < MAX_OUTER_SEGS; ++slot) {
        if (slot < static_cast<int64_t>(outerAxes.size())) {
            const int64_t axis = outerAxes[static_cast<size_t>(slot)];
            p.segLen[slot] = xShape[static_cast<size_t>(axis)];
            p.segStr[slot] = strideBytes(axis);
        } else {
            p.segLen[slot] = 0;
            p.segStr[slot] = 0;
        }
    }
    return p;
}

/*!
 * \brief 解析 p 属性并路由 TilingKey.Mode
 *
 * p 值域：p >= 0 或 -inf 哨兵（负 p 除 -inf 哨兵外无 Lp 范数语义，拒绝）。
 * p==0/1/2 走特化模板；+-inf 哨兵走最值模板；其余 p>0（整数 [3,15]、
 * 非整数、大整数）统一走 log-exp 模板（运行时 p_val，语义与 canndev
 * PLogExp/PDyn 一致）；p==2 特化为主流量场景（RMSNorm/梯度裁剪）服务。
 */
static uint64_t ResolveMode(const char* nodeName, float p, bool& ok)
{
    ok = true;
    if (std::fabs(p - INF_POS_SENTINEL) <= INF_SENTINEL_TOL) {
        return MODE_PINF;
    }
    if (std::fabs(p - INF_NEG_SENTINEL) <= INF_SENTINEL_TOL) {
        return MODE_PNEGINF;
    }
    // 负 p 不拒绝（与 canndev 对齐）：走 PGen log-exp 路径，数学上
    // exp(p·ln|x|) 天然覆盖负 p（x=0 时 ln(0)=-inf, p<0 时 p·(-inf)=+inf,
    // exp(+inf)=inf，与 PyTorch vector_norm(ord<0) 行为一致）
    if (p == 0.0f) {
        return MODE_P0;
    }
    if (p == 1.0f) {
        return MODE_P1;
    }
    if (p == 2.0f) {
        return MODE_P2;
    }
    return MODE_PGEN;
}

/*!
 * \brief LpNormReduceV2算子的tiling入口
 */
static ge::graphStatus LpNormReduceV2TilingFunc(gert::TilingContext* context)
{
    // 1、获取平台信息，确定可用的AI Vector核数
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "GetCoreNumAiv returned 0"), return ge::GRAPH_FAILED);

    // 2、获取并校验输入 shape / dtype
    auto xShapePtr = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape& xS = xShapePtr->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(xS.GetDimNum());
    OP_CHECK_IF(rank > MAX_RANK,
                OP_LOGE(context, "LpNormReduceV2: rank of x is %ld, must be in [0, 8]", static_cast<long>(rank)),
                return ge::GRAPH_FAILED);
    std::vector<int64_t> xShape;
    xShape.reserve(static_cast<size_t>(rank));
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t dim = xS.GetDim(static_cast<size_t>(i));
        OP_CHECK_IF(dim < 0,
                    OP_LOGE(context,
                            "LpNormReduceV2: dim[%ld] = %ld is negative (dynamic shape must "
                            "be instantiated before tiling)",
                            static_cast<long>(i), static_cast<long>(dim)),
                    return ge::GRAPH_FAILED);
        xShape.push_back(dim);
    }

    auto xDesc = context->GetInputDesc(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const ge::DataType xDtype = xDesc->GetDataType();
    const std::set<ge::DataType> supportedDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
    OP_CHECK_IF(supportedDtypes.count(xDtype) == 0,
                OP_LOGE(context,
                        "LpNormReduceV2: dtype of x (%d) is not in {DT_FLOAT16, DT_FLOAT, "
                        "DT_BF16} on ascend950",
                        static_cast<int>(xDtype)),
                return ge::GRAPH_FAILED);

    // numel 溢出总闸
    int64_t nonZeroDimProduct = 1;
    for (int64_t dim : xShape) {
        if (dim == 0) {
            continue; // 零维不放大子集乘积
        }
        OP_CHECK_IF(nonZeroDimProduct > kNumelLimit / dim,
                    OP_LOGE(context, "LpNormReduceV2: input is too large (nonzero-dim byte span "
                                     "exceeds the int64 range)"),
                    return ge::GRAPH_FAILED);
        nonZeroDimProduct *= dim;
    }

    // 3、解析属性：p / axes / keepdim / epsilon
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const float* attrP = attrs->GetAttrPointer<float>(ATTR_P_IDX);
    const float p = (attrP == nullptr) ? 2.0f : (*attrP);
    bool modeOk = false;
    const uint64_t mode = ResolveMode(context->GetNodeName(), p, modeOk);
    OP_CHECK_IF(!modeOk, OP_LOGE(context, "LpNormReduceV2: invalid p attribute"), return ge::GRAPH_FAILED);

    std::vector<int64_t> reduceAxes;
    const auto* axesVec = attrs->GetListInt(ATTR_AXES_IDX);
    OP_CHECK_IF(!NormalizeAxes(context->GetNodeName(), axesVec, rank, reduceAxes),
                OP_LOGE(context, "LpNormReduceV2: invalid axes attribute"), return ge::GRAPH_FAILED);

    const bool* attrKeepDim = attrs->GetAttrPointer<bool>(ATTR_KEEP_DIM_IDX);
    const bool keepDim = (attrKeepDim == nullptr) ? false : (*attrKeepDim);
    (void)keepDim; // 输出 shape 由 InferShape 推导；GM 布局与 keepdim 无关（A 连续元素）

    const float* attrEpsilon = attrs->GetAttrPointer<float>(ATTR_EPSILON_IDX);
    const float epsilon = (attrEpsilon == nullptr) ? 1.0e-12f : (*attrEpsilon);
    (void)epsilon; // Reduce 段不参与计算（家族签名对齐保留）

    // 4、轴融合：单连续段 -> outer / r_total / inner；非连续 -> 多段 fiber 计划
    int64_t outer = 1;
    int64_t rTotal = 1;
    int64_t inner = 1;
    const int64_t dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(xDtype));
    const MultiSegPlan plan = (rank == 0) ? MultiSegPlan{} : PlanSegments(xShape, reduceAxes, rank, dtypeSize);
    // P1：容量超限（外层段 >6 / mid 轴 >6）显式拒绝（rank<=8 内不可达，防御性）
    OP_CHECK_IF(plan.innermostInvalid,
                OP_LOGE(context,
                        "LpNormReduceV2: non-contiguous axes exceed kernel "
                        "capacity (outer segments <= %ld, interleaved axes <= %ld). "
                        "Split the call or transpose the input.",
                        static_cast<long>(MAX_OUTER_SEGS), static_cast<long>(MAX_MID_AXES)),
                return ge::GRAPH_FAILED);
    if (rank == 0) {
        // rank-0 标量：空 axes = 单元素全归约，A=1、R=1
        rTotal = 1;
    } else if (!plan.multiSeg) {
        const int64_t k = reduceAxes.front();
        const int64_t m = reduceAxes.back();
        for (int64_t i = 0; i < k; ++i) {
            outer *= xShape[static_cast<size_t>(i)];
        }
        for (int64_t i = k; i <= m; ++i) {
            rTotal *= xShape[static_cast<size_t>(i)];
        }
        for (int64_t i = m + 1; i < rank; ++i) {
            inner *= xShape[static_cast<size_t>(i)];
        }
    } else {
        outer = plan.outer;
        rTotal = plan.rTotal;
        inner = plan.inner;
    }
    const int64_t aTotal = outer * (plan.multiSeg ? plan.midTotal : 1) * inner; // 输出元素数

    // 5、空张量分类
    if (aTotal == 0) {
        // 输出为空：kernel 空转（range 0 次迭代）。TilingData 仍须填充良性值
        // （outer=0 -> row_tiles=0，主循环不执行、不触 GM）：跳过 GetTilingData
        // 会使 tiling data 长度为 0，kernel 读到未定义的 outer/r_total，以野值
        // 访问 GM 触发 VEC_ERROR（ST 空输出用例实测）。
        LpNormReduceV2Tiling* tilingEmpty = context->GetTilingData<LpNormReduceV2Tiling>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tilingEmpty);
        tilingEmpty->outer = 0;
        tilingEmpty->inner = 1;
        tilingEmpty->r_total = 1;
        tilingEmpty->p_val = p;
        size_t* wsEmpty = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, wsEmpty);
        wsEmpty[0] = 0U;
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(MODE_P2), INNER_PATH1, MULTISEG_OFF));
        OP_LOGI(context, "LpNormReduceV2: empty output (aTotal=0), kernel no-op");
        return ge::GRAPH_SUCCESS;
    }
    // P4：检查所有归约轴长度（不只最内段 rTotal）——外层段长度 0 时
    // kernel 的 max(segLen,1)=1 会从空维度读数据（越界 GM）
    if (!plan.multiSeg) {
        OP_CHECK_IF(rTotal == 0,
                    OP_LOGE(context, "LpNormReduceV2: reduce dim length is 0 (rTotal=0). "
                                     "p=+-inf has no unit element; sum-like p should be filled "
                                     "with 0 by the caller (aclnn FillScalar convention)"),
                    return ge::GRAPH_FAILED);
    } else {
        // 多段：检查全部归约轴
        for (int64_t axis : reduceAxes) {
            OP_CHECK_IF(xShape[static_cast<size_t>(axis)] == 0,
                        OP_LOGE(context,
                                "LpNormReduceV2: reduce axis %ld has zero length. "
                                "p=+-inf has no unit element; sum-like p should be "
                                "filled with 0 by the caller",
                                static_cast<long>(axis)),
                        return ge::GRAPH_FAILED);
        }
    }

    // 6、填充 TilingData（布局与 PyPTO 生成的 LpNormReduceV2Tiling 一致）
    LpNormReduceV2Tiling* tilingData = context->GetTilingData<LpNormReduceV2Tiling>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->outer = outer;
    tilingData->inner = inner;
    tilingData->r_total = rTotal;
    tilingData->p_val = p; // 仅 PGen 分支消费（其余模式编译期折叠）
    // 多段字段（单连续段时为缺省良性值）
    tilingData->mid_total = plan.multiSeg ? plan.midTotal : 1;
    tilingData->mid_d0 = plan.midD[0];
    tilingData->mid_d1 = plan.midD[1];
    tilingData->mid_d2 = plan.midD[2];
    tilingData->mid_d3 = plan.midD[3];
    tilingData->mid_d4 = plan.midD[4];
    tilingData->mid_d5 = plan.midD[5];
    tilingData->mid_s0 = plan.midS[0];
    tilingData->mid_s1 = plan.midS[1];
    tilingData->mid_s2 = plan.midS[2];
    tilingData->mid_s3 = plan.midS[3];
    tilingData->mid_s4 = plan.midS[4];
    tilingData->mid_s5 = plan.midS[5];
    tilingData->o_stride_b = plan.oStrideB;
    tilingData->o_stride_e = plan.oStrideE;
    tilingData->seg0_len = plan.segLen[0];
    tilingData->seg0_stride = plan.segStr[0];
    tilingData->seg1_len = plan.segLen[1];
    tilingData->seg1_stride = plan.segStr[1];
    tilingData->seg2_len = plan.segLen[2];
    tilingData->seg2_stride = plan.segStr[2];
    tilingData->seg3_len = plan.segLen[3];
    tilingData->seg3_stride = plan.segStr[3];
    tilingData->seg4_len = plan.segLen[4];
    tilingData->seg4_stride = plan.segStr[4];
    tilingData->seg5_len = plan.segLen[5];
    tilingData->seg5_stride = plan.segStr[5];

    // 7、多核分配与 TilingKey / BlockDim / workspace
    const int64_t rowTiles = (outer + TILE_ROWS - 1) / TILE_ROWS;
    const int64_t tBlocks = (inner + TILE_W - 1) / TILE_W;
    const int64_t totalTasks = (plan.multiSeg ? plan.midTotal : 1) * rowTiles * tBlocks;
    const int64_t blockDim = std::min<int64_t>(coreNum, totalTasks);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U; // 无 workspace：归约在核内 UB 完成（确定性归约树）

    context->SetBlockDim(blockDim);
    const uint64_t multiSegKey = plan.multiSeg ? (plan.deep ? MULTISEG_DEEP : MULTISEG_SHALLOW) : MULTISEG_OFF;
    const uint64_t innerMode = plan.multiSeg ? INNER_PATH2 /* 多段通路固定走 fiber 循环 */
                                               :
                                               ((inner == 1) ? INNER_PATH1 : INNER_PATH2);
    context->SetTilingKey(GET_TPL_TILING_KEY(mode, innerMode, multiSegKey));

    OP_LOGI(context,
            "LpNormReduceV2: outer=%ld inner=%ld rTotal=%ld aTotal=%ld p=%f mode=%lu innerMode=%lu "
            "multiSeg=%lu blockDim=%ld keepDim=%d",
            static_cast<long>(outer), static_cast<long>(inner), static_cast<long>(rTotal), static_cast<long>(aTotal),
            static_cast<double>(p), static_cast<unsigned long>(mode), static_cast<unsigned long>(innerMode),
            static_cast<unsigned long>(multiSegKey), static_cast<long>(blockDim), static_cast<int>(keepDim));
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 解析LpNormReduceV2算子的编译信息，本算子无静态tiling信息
 */
static ge::graphStatus TilingParseForLpNormReduceV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(LpNormReduceV2)
    .Tiling(LpNormReduceV2TilingFunc)
    .TilingParse<LpNormReduceV2CompileInfo>(TilingParseForLpNormReduceV2);
} // namespace optiling
