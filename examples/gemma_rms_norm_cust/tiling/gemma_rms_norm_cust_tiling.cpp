/*
 * gemma_rms_norm_cust_tiling.cpp
 *
 * Phase 4 deliverable — host 侧 tiling 实现：
 *   - TilingFunc                  主入口
 *   - GetWorkspaceSize            workspace 字节数（本算子 = 0，所有中间在 UB / cacheBuf）
 *   - KeyFromContext              6 维度量化 → TilingKey
 *
 * 设计依据：design/01-semantics.md, 02-physical.md, 03-budget.md（fp32 内核，
 * Pattern=AR, needs_bisection=true, reducer=mean, per_buf_elems=5568/6784）。
 *
 * 本文件**不**依赖 ge::OpContext 或 CANN runtime（保持 host-UT 可独立编译，
 * 见 tiling/CMakeLists.txt）。框架对接（OpDef / RuntimeContext） 在 Phase 6
 * 通过 thin 包装层调用本文件的 TilingFunc。
 */

#include "gemma_rms_norm_cust_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace gemma_rms_norm_cust {

// =====================================================================
// trap-021 / H16: VF MicroAPI 64-元素对齐安全口径
//   fp32 oneRepeatSize = 64 元素 = 256 B；
//   host tiling 算 per_buf_elems 时强制 floor(/64)*64，防止
//   LoadAlign 末段 256B 块读越界（errcode 341 / ret=507035）。
// =====================================================================
static constexpr int64_t kVfOneRepeatElems = 64;

inline int64_t MakePerBufElemsSafe(int64_t per_buf_elems_raw) {
    // per_buf_elems_safe = floor(per_buf_elems_raw / 64) * 64
    return (per_buf_elems_raw / kVfOneRepeatElems) * kVfOneRepeatElems;
}

// 与 03-budget §1.5 一致的常量；它们均为 64 元素的整数倍（5568=87*64, 5632=88*64）。
// M2 修复（ACL 507035）：fp32 6784→6144→5632（真因A：6144 零余量贴满 UB，fp32 任意
//   2 块即崩溃）—— 必须与 device 端 gemma_rms_norm_cust_tiling_struct.h::kPerBufElemsFp32
//   同源，否则 host rChunk 与 device InitBuffer 槽尺寸不一致。
//   5632：10槽*5632*4+16384 = 241664B，留 20480B(20KB) 安全余量。详见该头注释。
static constexpr int64_t kPerBufElemsFp32Safe     = 5632;   // 10槽*5632*4+16384=241664，余20KB
static constexpr int64_t kPerBufElemsFp16Bf16Safe = 5568;   // = MakePerBufElemsSafe(5568)

// =====================================================================
// 输入描述（与 ge::Tensor 解耦的 thin POD —— UT 用）
// =====================================================================
struct TilingInput {
    std::vector<int64_t> xShape;
    std::vector<int64_t> gammaShape;
    DType xDtype = DType::kFp32;
    DType gammaDtype = DType::kFp32;
    DType yDtype = DType::kFp32;
    DType rstdDtype = DType::kFp32;
    double epsilon = 1e-6;
    int64_t coreNum = kCoreNumDefault;
};

// =====================================================================
// broadcast H1: 4 个核心 host 自由函数（PadAndSqueeze / FindSplitAxis /
//   MultiCoreSplit / PrecomputeInputStrides），全部 namespace 化，无状态。
//
// 与上一轮内联逻辑功能等价；本次重构是 broadcast 合约的命名/导出要求，
// 同时也保留 broadcast 主合约语义（rank pad / squeeze / 切分轴选择）。
// =====================================================================

// ---------- PadAndSqueeze ----------
//
//   合约语义（broadcast addenda PadAndSqueeze 规约）：
//     1. 把 raw shape 按 kRank padding 到对齐 rank（左侧补 1）；
//     2. 去全 1 轴（squeeze），用于 ARA 兜底 / Pattern 识别；
//     3. 同步预算每输入的 broadcast_stride（前 n 维 stride=0=广播标记）。
//
//   本算子 Pattern=AR 主路径下，所有轴都不可 squeeze（A/R 双轴均非 1），
//   函数仍按合约统一接口实现，UT 覆盖 squeeze / pad 各形态。
//
//   入参:
//     raw_shape       —— 原 shape（不对齐 kRank）
//     gamma_rank      —— gamma 轴数（决定哪些维度是 broadcast 轴）
//     out_norm_shape  —— 归一化后 shape（左侧补 1 到 kRank）
//     out_bcast_stride —— per-input broadcast stride（[0]=x, [1]=gamma；
//                          gamma 前 n 维 stride=0）
struct PadAndSqueezeOut {
    std::vector<int64_t> norm_shape;       // 长度 = kRank
    int64_t broadcast_stride_x[8]     = {0};   // 元素单位
    int64_t broadcast_stride_gamma[8] = {0};   // 元素单位
    int64_t effective_rank = 0;            // squeeze 后非 1 轴数（信息）
};

PadAndSqueezeOut PadAndSqueeze(const std::vector<int64_t>& raw_shape,
                               int64_t gamma_rank,
                               int64_t kRank) {
    PadAndSqueezeOut out;
    out.norm_shape.assign(static_cast<size_t>(kRank), 1);
    const int64_t xRank = static_cast<int64_t>(raw_shape.size());
    // 左对齐：把 raw 写入到 norm_shape 右端（trailing），左侧保持 1
    const int64_t offset = kRank - xRank;
    if (offset < 0) {
        // rank 超出模板档 —— 调用方应当用 kRank=8 模板
        return out;
    }
    for (int64_t i = 0; i < xRank; ++i) {
        out.norm_shape[static_cast<size_t>(offset + i)] = raw_shape[i];
    }
    // squeeze：统计非 1 轴数
    int64_t eff = 0;
    for (auto v : out.norm_shape) {
        if (v != 1) ++eff;
    }
    out.effective_rank = eff;

    // broadcast_stride: x 连续 ND，gamma 前 n 维 stride=0
    int64_t s = 1;
    for (int64_t i = xRank - 1; i >= 0; --i) {
        // 写回到 trailing slot
        const int64_t slot = offset + i;
        out.broadcast_stride_x[slot] = s;
        s *= raw_shape[i];
    }
    const int64_t n = xRank - gamma_rank;
    int64_t gs = 1;
    for (int64_t i = xRank - 1; i >= n; --i) {
        const int64_t slot = offset + i;
        out.broadcast_stride_gamma[slot] = gs;
        gs *= raw_shape[i];
    }
    // 前 n 维已是 0（默认）
    return out;
}

// ---------- FindSplitAxis ----------
//
//   合约语义：在 maximum_bro_shape 内找 UB 切分轴（最内不超 per_buf_elems_safe）。
//   本算子主路径只切 R 轴；FindSplitAxis 返回 split.axis = R-leading 轴位置，
//   split.a_i_seg = 该轴一次切多少元素（用 per_buf_elems_safe 上限）。
//
//   trap-021/H16：per_buf_elems_safe 必须是 64-元素对齐 floor 值。
struct SplitAxisOut {
    int64_t axis    = -1;   // 切分轴在 shape 内的索引；-1 表示无需切分
    int64_t a_i_seg = 0;    // 该轴一次处理的元素数（≤ per_buf_elems_safe）
};

SplitAxisOut FindSplitAxis(const std::vector<int64_t>& maximum_bro_shape,
                           int64_t per_buf_elems_safe) {
    SplitAxisOut s;
    // 从最内维往外累乘，找到第一个不能整体放入 per_buf_elems_safe 的轴
    int64_t acc = 1;
    const int64_t rk = static_cast<int64_t>(maximum_bro_shape.size());
    for (int64_t i = rk - 1; i >= 0; --i) {
        int64_t next = acc * maximum_bro_shape[i];
        if (next > per_buf_elems_safe) {
            // 该轴必须切分
            s.axis = i;
            // a_i_seg = floor(per_buf_elems_safe / acc)
            s.a_i_seg = (acc > 0) ? (per_buf_elems_safe / acc) : per_buf_elems_safe;
            if (s.a_i_seg <= 0) s.a_i_seg = 1;
            return s;
        }
        acc = next;
    }
    // 整张 buffer 都能放下：取最外轴，a_i_seg = 该轴大小
    if (rk > 0) {
        s.axis = 0;
        s.a_i_seg = maximum_bro_shape[0];
    }
    return s;
}

// ---------- MultiCoreSplit ----------
//
//   合约语义：多核切 A 轴。返回 usedCoreNum + per-core a 范围（aChunk / aChunkTail
//   / coresTail）。reduce normal 模板硬约束：禁切 R。
struct MultiCoreSplitOut {
    int64_t usedCoreNum = 0;
    int64_t aChunk      = 0;
    int64_t aChunkTail  = 0;
    int64_t coresTail   = 0;
};

MultiCoreSplitOut MultiCoreSplit(int64_t a_total, int64_t coreNum) {
    MultiCoreSplitOut s;
    if (a_total <= 0 || coreNum <= 0) return s;
    s.usedCoreNum = std::min<int64_t>(coreNum, a_total);
    if (s.usedCoreNum <= 0) s.usedCoreNum = 1;
    s.aChunk = a_total / s.usedCoreNum;
    s.coresTail = a_total % s.usedCoreNum;
    s.aChunkTail = (s.coresTail > 0) ? (s.aChunk + 1) : s.aChunk;
    return s;
}

// ---------- PrecomputeInputStrides ----------
//
//   合约语义：根据 raw shape + maximum_bro_shape，预算 per-input strides
//   到 TilingData.input_strides[N_IN][ND]。
//
//   x  → input_strides[0][:]  连续 ND（全维 stride 有效，无 broadcast 轴）
//   gamma → input_strides[1][:]  前 n 维 stride=0（沿 A_pre 群广播）
//
//   broadcast H4：kernel 主循环禁止重算 stride，必须从此函数预算结果消费。
template <int64_t kRank>
void PrecomputeInputStrides(const std::vector<int64_t>& raw_shape,
                            int64_t gamma_rank,
                            GemmaRmsNormCustTilingData<kRank>& td) {
    const int64_t xRank = static_cast<int64_t>(raw_shape.size());
    // 初始化为 0
    for (int64_t i = 0; i < kRank; ++i) {
        td.input_strides[0][i] = 0;
        td.input_strides[1][i] = 0;
    }
    if (xRank > kRank) return;  // 模板档保护

    // x：连续 ND stride（trailing 写入）
    int64_t s = 1;
    for (int64_t i = xRank - 1; i >= 0; --i) {
        td.input_strides[0][i] = s;
        s *= raw_shape[i];
    }
    // gamma：前 n 维 stride=0（broadcast），后 m 维连续
    const int64_t n = xRank - gamma_rank;
    int64_t gs = 1;
    for (int64_t i = xRank - 1; i >= n; --i) {
        td.input_strides[1][i] = gs;
        gs *= raw_shape[i];
    }
    // 前 n 维已初始化为 0（broadcast 标记）
}

// =====================================================================
// reduce H1: 4 步轴归一化 host 自由函数
//
//   合约语义（reduce addenda 4 步归一化）：
//     1. DropSizeOneAxes        删除 size=1 的轴
//     2. FuseConsecutiveSameType 连续同类型轴融合（A0×A1→A，R0×R1→R）
//     3. PadLeadingA            若融合后首轴是 R，前补 A=1
//     4. PadAraIfPureA          若纯 A，前置 [A=1, R=1] 退化 ARA
//
//   归一化目的：把任意 (axisType[], axisShape[]) 规范成 reduce normal
//   模板的标准 Pattern（AR 或 ARA），与 R-leading / 纯 A 兜底情况。
// =====================================================================

// 轴序列：用 1=A（保留维）/ 2=R（归约维）表示类型；shape 同步
struct AxisSeq {
    std::vector<int> axisType;     // 元素 ∈ {1=A, 2=R}
    std::vector<int64_t> axisShape;
};

// ---------- DropSizeOneAxes ----------
AxisSeq DropSizeOneAxes(const AxisSeq& in) {
    AxisSeq out;
    for (size_t i = 0; i < in.axisType.size(); ++i) {
        if (in.axisShape[i] != 1) {
            out.axisType.push_back(in.axisType[i]);
            out.axisShape.push_back(in.axisShape[i]);
        }
    }
    // 空退化：保 [A=1]
    if (out.axisType.empty()) {
        out.axisType.push_back(1);
        out.axisShape.push_back(1);
    }
    return out;
}

// ---------- FuseConsecutiveSameType ----------
AxisSeq FuseConsecutiveSameType(const AxisSeq& in) {
    AxisSeq out;
    if (in.axisType.empty()) return out;
    out.axisType.push_back(in.axisType[0]);
    out.axisShape.push_back(in.axisShape[0]);
    for (size_t i = 1; i < in.axisType.size(); ++i) {
        if (in.axisType[i] == out.axisType.back()) {
            out.axisShape.back() *= in.axisShape[i];
        } else {
            out.axisType.push_back(in.axisType[i]);
            out.axisShape.push_back(in.axisShape[i]);
        }
    }
    return out;
}

// ---------- PadLeadingA ----------
//   若融合后首轴是 R，前补 A=1，使首轴恒为 A（reduce normal A-起头要求）。
AxisSeq PadLeadingA(const AxisSeq& in) {
    AxisSeq out = in;
    if (!out.axisType.empty() && out.axisType.front() == 2 /*R*/) {
        out.axisType.insert(out.axisType.begin(), 1 /*A*/);
        out.axisShape.insert(out.axisShape.begin(), 1);
    }
    return out;
}

// ---------- PadAraIfPureA ----------
//   纯 A 退化 [A=1, R=1] ARA 三轴（reduce normal Pattern=ARA 兜底）。
AxisSeq PadAraIfPureA(const AxisSeq& in) {
    AxisSeq out = in;
    bool hasR = false;
    for (int t : out.axisType) if (t == 2) { hasR = true; break; }
    if (!hasR) {
        // 纯 A → 在末尾补 R=1，再补 A=1（前置 A=1, R=1 让 Pattern=ARA）
        // 这里采用前置 [A=1, R=1] 形式：把 out 内容打包成一个 A 块，前置两轴
        // 简化做法：若 effective rank ≤ 1，前补 A=1, R=1
        // 严格按 reduce addenda：纯 A → [A=1, R=1, A_orig] 形成 ARA
        AxisSeq res;
        res.axisType.push_back(1);  // A
        res.axisShape.push_back(1);
        res.axisType.push_back(2);  // R
        res.axisShape.push_back(1);
        for (size_t i = 0; i < out.axisType.size(); ++i) {
            res.axisType.push_back(out.axisType[i]);
            res.axisShape.push_back(out.axisShape[i]);
        }
        return res;
    }
    return out;
}

// 工具：将 (x_shape, gamma_rank) 转成 AxisSeq（前 n 维 A，后 m 维 R）
AxisSeq BuildAxisSeqFromShape(const std::vector<int64_t>& x_shape, int64_t gamma_rank) {
    AxisSeq seq;
    const int64_t xRank = static_cast<int64_t>(x_shape.size());
    const int64_t n = xRank - gamma_rank;
    for (int64_t i = 0; i < n; ++i) {
        seq.axisType.push_back(1 /*A*/);
        seq.axisShape.push_back(x_shape[i]);
    }
    for (int64_t i = n; i < xRank; ++i) {
        seq.axisType.push_back(2 /*R*/);
        seq.axisShape.push_back(x_shape[i]);
    }
    return seq;
}

// =====================================================================
// 校验子函数（host 在 InferShape / Tiling 入口都会调用）
// =====================================================================
static TilingStatus ValidateInputShapes(const TilingInput& in) {
    const int64_t xRank = static_cast<int64_t>(in.xShape.size());
    const int64_t gRank = static_cast<int64_t>(in.gammaShape.size());

    if (xRank < 1 || xRank > 8) return TilingStatus::kErrRankOutOfRange;
    if (gRank < 1 || gRank > 8) return TilingStatus::kErrRankOutOfRange;
    if (gRank > xRank) return TilingStatus::kErrGammaRankExceed;

    // gamma.shape == x.shape[n:]
    const int64_t n = xRank - gRank;
    for (int64_t i = 0; i < gRank; ++i) {
        if (in.xShape[n + i] != in.gammaShape[i]) {
            return TilingStatus::kErrShapeMismatch;
        }
    }

    // dtype 校验：x / gamma / y 必须同 dtype；rstd 必须 fp32
    if (in.xDtype != in.gammaDtype) return TilingStatus::kErrDtypeMismatch;
    if (in.xDtype != in.yDtype)     return TilingStatus::kErrDtypeMismatch;
    if (in.rstdDtype != DType::kFp32) return TilingStatus::kErrRstdDtype;
    return TilingStatus::kOk;
}

// 检查空 Tensor：返回 kEmptyA / kEmptyR / kOk
static TilingStatus DetectEmpty(const TilingInput& in, int64_t n,
                                int64_t& aTotal, int64_t& rTotal) {
    aTotal = 1;
    rTotal = 1;
    bool aZero = false, rZero = false;
    for (int64_t i = 0; i < n; ++i) {
        if (in.xShape[i] == 0) aZero = true;
        aTotal *= in.xShape[i];
    }
    for (int64_t i = n; i < static_cast<int64_t>(in.xShape.size()); ++i) {
        if (in.xShape[i] == 0) rZero = true;
        rTotal *= in.xShape[i];
    }
    if (aZero) return TilingStatus::kEmptyA;
    if (rZero) return TilingStatus::kEmptyR;
    return TilingStatus::kOk;
}

// =====================================================================
// 多核切分（broadcast addenda §4 normal 模板 + reduce addenda §4）
//
//   - 只切 A 轴（reduce normal 模板硬约束 trap-002）
//   - usedCoreNum = min(coreNum, A_total)
//   - 前 coresTail 个核多 1 个 A_chunk
// =====================================================================
struct CoreSplit {
    int64_t usedCoreNum = 0;
    int64_t aChunk = 0;
    int64_t aChunkTail = 0;
    int64_t coresTail = 0;
};

static CoreSplit MultiCoreSplitA(int64_t aTotal, int64_t coreNum) {
    CoreSplit s{};
    if (aTotal <= 0 || coreNum <= 0) return s;
    s.usedCoreNum = std::min<int64_t>(coreNum, aTotal);
    if (s.usedCoreNum <= 0) s.usedCoreNum = 1;
    s.aChunk = aTotal / s.usedCoreNum;
    s.coresTail = aTotal % s.usedCoreNum;
    s.aChunkTail = (s.coresTail > 0) ? (s.aChunk + 1) : s.aChunk;
    return s;
}

// =====================================================================
// UB 切分（broadcast addenda §4 + reduce addenda §5）
//
//   - 主路径 Pattern=AR：A 维在外、R 维在内（isTailR=true）
//   - rChunk = per_buf_elems（来自 03-budget §1.5）
//   - rChunkTail = rTotal - (rLoopCntTotal - 1) * rChunk
// =====================================================================
struct UbSplit {
    int64_t rChunk = 0;
    int64_t rChunkTail = 0;
    int64_t rLoopCntTotal = 0;
};

static UbSplit FindUbSplitR(int64_t rTotal, DType dt) {
    UbSplit u{};
    u.rChunk = PerBufElems(dt);
    u.rLoopCntTotal = (rTotal <= 0) ? 0 : CeilDiv(rTotal, u.rChunk);
    if (u.rLoopCntTotal == 0) {
        u.rChunkTail = 0;
    } else {
        u.rChunkTail = rTotal - (u.rLoopCntTotal - 1) * u.rChunk;
    }
    return u;
}

// =====================================================================
// per-input strides 预计算（broadcast addenda §Per-input strides）
//
//   - x / y：每维 stride = prod(后续维度)
//   - gamma：前 n 维 stride=0（broadcast 标记），后 m 维同 x
//   - rstd：前 n 维 stride = prod(x.shape[:n] 后续维度)，后 m 维 stride=0
// =====================================================================
template <int64_t kRank>
static void PrecomputeStrides(const TilingInput& in,
                              int64_t n,
                              GemmaRmsNormCustTilingData<kRank>& td) {
    const int64_t xRank = static_cast<int64_t>(in.xShape.size());
    // 初始化为 0
    for (int64_t i = 0; i < kRank; ++i) {
        td.xStride[i] = 0;
        td.gammaStride[i] = 0;
        td.yStride[i] = 0;
        td.rstdStride[i] = 0;
        td.xShape[i] = 0;
    }

    // 拷贝 xShape（前 xRank 个槽有效，剩余槽保持 0）
    for (int64_t i = 0; i < xRank; ++i) td.xShape[i] = in.xShape[i];

    // x / y stride：连续 ND 布局
    int64_t s = 1;
    for (int64_t i = xRank - 1; i >= 0; --i) {
        td.xStride[i] = s;
        td.yStride[i] = s;
        s *= in.xShape[i];
    }

    // gamma stride：前 n 维 stride=0（broadcast），后 m 维同 x
    for (int64_t i = 0; i < n; ++i) td.gammaStride[i] = 0;
    int64_t gs = 1;
    for (int64_t i = xRank - 1; i >= n; --i) {
        td.gammaStride[i] = gs;
        gs *= in.xShape[i];
    }

    // rstd stride：前 n 维有效（基于 x.shape[:n]），后 m 维 stride=0
    int64_t rs = 1;
    for (int64_t i = n - 1; i >= 0; --i) {
        td.rstdStride[i] = rs;
        rs *= in.xShape[i];
    }
    for (int64_t i = n; i < xRank; ++i) td.rstdStride[i] = 0;
}

// =====================================================================
// 双值字段计算（reduce addenda §6：actual + align 并行存）
// =====================================================================
static void ComputeInnerProds(const TilingInput& in,
                              int64_t n,
                              DType dt,
                              int64_t& innerAProd, int64_t& innerAProdAlign,
                              int64_t& innerRProd, int64_t& innerRProdAlign) {
    // innerAProd = aTotal 实际值（A 维元素积）；
    // innerRProd = rTotal 实际值（R 维元素积）；
    // align 字段按 32B/sizeof(fp32)=8 元素对齐（reduce trap-006：UB 预算 / Reduce srcShape inner / DataCopyPad srcStride 用 align 值）
    innerAProd = 1;
    for (int64_t i = 0; i < n; ++i) innerAProd *= in.xShape[i];
    innerRProd = 1;
    for (int64_t i = n; i < static_cast<int64_t>(in.xShape.size()); ++i) innerRProd *= in.xShape[i];
    const int64_t alignElems = AlignElemsFor(DType::kFp32);  // 内核计算用 fp32，对齐用 fp32 lane
    innerAProdAlign = CeilAlignElems(innerAProd, alignElems);
    innerRProdAlign = CeilAlignElems(innerRProd, alignElems);
    (void)dt;  // dt 暂未参与 align（统一用 fp32 align）
}

// =====================================================================
// KeyFromContext —— TilingKey 6 维度量化
// =====================================================================
template <int64_t kRank>
static int64_t KeyFromContextImpl(const GemmaRmsNormCustTilingData<kRank>& td) {
    return EncodeTilingKey(td.isEmptyTensor,
                           td.isTailR,
                           td.rankClass,
                           td.dtypeX,
                           td.rTotalBucket,
                           td.usedCoreClass);
}

int64_t KeyFromContext(const GemmaRmsNormCustTilingData4& td) {
    return KeyFromContextImpl<kRankTemplateSmall>(td);
}
int64_t KeyFromContext(const GemmaRmsNormCustTilingData8& td) {
    return KeyFromContextImpl<kRankTemplateLarge>(td);
}

// =====================================================================
// GetWorkspaceSize —— 本算子无 workspace（中间结果全部在 UB / cacheBuf）
//   返回 0 字节。若 cacheCount 溢出走 group 兜底时需要 workspace，由 Phase 6
//   框架对接层在 group 模板里分配，本主路径默认 0。
// =====================================================================
size_t GetWorkspaceSize(const TilingInput& in) {
    (void)in;
    return 0;
}

// =====================================================================
// 主入口 TilingFunc
//
//   产出：TilingData (POD)，按 RANK 模板分档：
//     - rank ≤ 4：用 GemmaRmsNormCustTilingData4
//     - rank ∈ [5,8]：用 GemmaRmsNormCustTilingData8
//
//   返回 TilingStatus（kOk / kEmptyA / kEmptyR / kErr* / kTilingFail）
// =====================================================================
template <int64_t kRank>
static TilingStatus TilingFuncImpl(const TilingInput& in,
                                   GemmaRmsNormCustTilingData<kRank>& td) {
    // 清零（覆盖之前的脏数据）—— 用 value-init 替代 memset，避开非平凡 POD 警告
    td = GemmaRmsNormCustTilingData<kRank>{};

    // -------- 1. 校验 --------
    TilingStatus st = ValidateInputShapes(in);
    if (st != TilingStatus::kOk) {
        td.status = static_cast<int32_t>(st);
        return st;
    }

    const int64_t xRank = static_cast<int64_t>(in.xShape.size());
    const int64_t gRank = static_cast<int64_t>(in.gammaShape.size());
    const int64_t n = xRank - gRank;

    // 模板槽位不够（rank > kRank）保护
    if (xRank > kRank) {
        td.status = static_cast<int32_t>(TilingStatus::kErrRankOutOfRange);
        return TilingStatus::kErrRankOutOfRange;
    }

    td.rank = xRank;
    td.gammaOuterAxisCount = n;
    td.dtypeX = static_cast<int32_t>(in.xDtype);
    td.isTailR = 1;  // 主路径 Pattern=AR
    td.pattern = static_cast<int32_t>(Pattern::kAR);

    // -------- 2. 空 Tensor 探测 --------
    int64_t aTotal = 1, rTotal = 1;
    TilingStatus emptySt = DetectEmpty(in, n, aTotal, rTotal);
    td.aTotal = aTotal;
    td.rTotal = rTotal;

    if (emptySt == TilingStatus::kEmptyA || emptySt == TilingStatus::kEmptyR) {
        td.isEmptyTensor = 1;
        td.isEmptyA = (emptySt == TilingStatus::kEmptyA) ? 1 : 0;
        td.isEmptyR = (emptySt == TilingStatus::kEmptyR) ? 1 : 0;
        td.usedCoreNum = (emptySt == TilingStatus::kEmptyA) ? 0 : 1;
        td.blockDim = 1;  // host SetBlockDim(1) — kernel 走 fast-return
        td.rankClass = RankClassOf(xRank);
        td.usedCoreClass = 0;  // single
        td.rTotalBucket = (rTotal == 0) ? 0 : RTotalBucketOf(rTotal, PerBufElems(in.xDtype));
        PrecomputeStrides<kRank>(in, n, td);
        // 同步落 broadcast 合约 H4 + reduce H3 字段（empty 路径也需可观测）
        PrecomputeInputStrides<kRank>(in.xShape, gRank, td);
        td.aBlkSplitAxisIdx = 0;
        td.tilingKey = EncodeTilingKey(1, td.isTailR, td.rankClass, td.dtypeX,
                                       td.rTotalBucket, td.usedCoreClass);
        td.status = static_cast<int32_t>(emptySt);
        return emptySt;  // host 上层据此短路；kernel 仍能从 td 安全启动
    }

    // -------- 3. UB 切分（R 轴） --------
    UbSplit u = FindUbSplitR(rTotal, in.xDtype);
    td.rChunk = u.rChunk;
    td.rChunkTail = u.rChunkTail;
    td.rLoopCntTotal = u.rLoopCntTotal;

    // -------- 4. cacheBuf bisection 设计 --------
    td.cacheCount = ComputeCacheCount(u.rLoopCntTotal);
    if (td.cacheCount > kCacheCountMax) {
        // R 超 cacheCount 上限 → TILING_FAIL 落 group 兜底
        td.status = static_cast<int32_t>(TilingStatus::kErrCacheCountOverflow);
        return TilingStatus::kErrCacheCountOverflow;
    }
    // bisectionPos/Tail 必须与 kernel(impl.h:378-380) 同公式：kernel 忽略 host 下发值并本地
    // FindNearestPower2 重算，旧 rLoopCntTotal/2 在非 2 幂时与 device 实跑几何分歧（CRASH_FIX_REPORT §8）。
    td.bisectionPos = FindNearestPower2(u.rLoopCntTotal > 0 ? u.rLoopCntTotal : 1);
    td.bisectionTail = u.rLoopCntTotal - td.bisectionPos;
    if (td.bisectionTail < 0) td.bisectionTail = 0;

    // -------- 5. cacheBuf 硬约束（reduce addenda §3 必做项 3） --------
    //   cacheCount × aTotalAlign × sizeof(fp32) ≤ kCacheBufUbSize
    //   ⇒ aTotalAlign ≤ kCacheBufMaxFp32Elem / cacheCount
    const int64_t aTotalAlignCap = (td.cacheCount > 0)
        ? (kCacheBufMaxFp32Elem / td.cacheCount) : kCacheBufMaxFp32Elem;
    (void)aTotalAlignCap;  // 当前 A_chunk 切分按 multi-core 均分自动满足；上界仅做断言

    // -------- 6. 双值字段 (actual + align) --------
    ComputeInnerProds(in, n, in.xDtype,
                      td.innerAProd, td.innerAProdAlign,
                      td.innerRProd, td.innerRProdAlign);
    td.aTotalAlign = td.innerAProdAlign;
    td.rTotalAlign = CeilAlignElems(td.rChunk, AlignElemsFor(DType::kFp32));

    // -------- 7. 多核切分（A 轴）--------
    CoreSplit c = MultiCoreSplitA(aTotal, in.coreNum);
    td.usedCoreNum = c.usedCoreNum;
    td.blockDim = c.usedCoreNum;
    td.coresTail = c.coresTail;
    td.aChunk = c.aChunk;
    td.aChunkTail = c.aChunkTail;
    // aLoopMain：tail 核数量(coresTail)；aLoopTail：剩余核
    td.aLoopMain = c.coresTail;
    td.aLoopTail = c.usedCoreNum - c.coresTail;

    // -------- 8. cacheBuf 硬约束二次校验（防止 A_chunk_align 过大）--------
    int64_t aChunkAlign = CeilAlignElems(
        std::max<int64_t>(td.aChunk, td.aChunkTail),
        AlignElemsFor(DType::kFp32));
    if (td.cacheCount > 0 &&
        aChunkAlign * td.cacheCount * 4 > kCacheBufUbSize) {
        // 单核 aChunk 太大与 cacheCount 同时挤爆 cacheBuf → TILING_FAIL
        td.status = static_cast<int32_t>(TilingStatus::kTilingFail);
        return TilingStatus::kTilingFail;
    }

    // -------- 9. 标量 attr (epsilon / invRTotal) --------
    float invRTotalF = (rTotal > 0) ? (1.0f / static_cast<float>(rTotal)) : 0.0f;
    float epsF = static_cast<float>(in.epsilon);
    std::memcpy(&td.invRTotal, &invRTotalF, sizeof(float));
    std::memcpy(&td.epsilon, &epsF, sizeof(float));

    // -------- 10. per-input strides 预计算 --------
    PrecomputeStrides<kRank>(in, n, td);
    // 同步落 broadcast 合约 H4 字段：input_strides[N_IN][ND]
    PrecomputeInputStrides<kRank>(in.xShape, gRank, td);
    // reduce 合约 H3: 本算子 Pattern=AR，A 轴恒为 axisIdx=0
    td.aBlkSplitAxisIdx = 0;

    // -------- 11. TilingKey 6 维度量化 --------
    td.rankClass = RankClassOf(xRank);
    td.rTotalBucket = RTotalBucketOf(rTotal, td.rChunk);
    td.usedCoreClass = (c.usedCoreNum <= 1) ? 0 : 1;
    td.isEmptyTensor = 0;
    td.tilingKey = EncodeTilingKey(td.isEmptyTensor, td.isTailR, td.rankClass,
                                   td.dtypeX, td.rTotalBucket, td.usedCoreClass);

    td.status = static_cast<int32_t>(TilingStatus::kOk);
    return TilingStatus::kOk;
}

// 显式实例化（kRank=4 / kRank=8）
TilingStatus TilingFunc(const TilingInput& in,
                        GemmaRmsNormCustTilingData4& td) {
    return TilingFuncImpl<kRankTemplateSmall>(in, td);
}
TilingStatus TilingFunc(const TilingInput& in,
                        GemmaRmsNormCustTilingData8& td) {
    return TilingFuncImpl<kRankTemplateLarge>(in, td);
}

// 显式实例化 PrecomputeInputStrides（host UT 直接调用，需外部链接符号）
template void PrecomputeInputStrides<kRankTemplateSmall>(
    const std::vector<int64_t>&, int64_t,
    GemmaRmsNormCustTilingData<kRankTemplateSmall>&);
template void PrecomputeInputStrides<kRankTemplateLarge>(
    const std::vector<int64_t>&, int64_t,
    GemmaRmsNormCustTilingData<kRankTemplateLarge>&);

// =====================================================================
// 便捷选择器：根据 rank 自动选模板（封装给 host UT 与 Phase 6 框架层）
//
//   入参：in (含 xShape)
//   出参：td4 或 td8（任一非空）
//   返回：TilingStatus
//
// 注意：调用者必须根据返回的 selectedRank 来判断用哪一份 TilingData。
// =====================================================================
TilingStatus TilingFuncAuto(const TilingInput& in,
                            GemmaRmsNormCustTilingData4* td4,
                            GemmaRmsNormCustTilingData8* td8,
                            int64_t* selectedRank) {
    const int64_t xRank = static_cast<int64_t>(in.xShape.size());
    if (selectedRank) *selectedRank = 0;

    if (xRank >= 1 && xRank <= kRankTemplateSmall) {
        if (!td4) return TilingStatus::kTilingFail;
        if (selectedRank) *selectedRank = kRankTemplateSmall;
        return TilingFunc(in, *td4);
    } else if (xRank > kRankTemplateSmall && xRank <= kRankTemplateLarge) {
        if (!td8) return TilingStatus::kTilingFail;
        if (selectedRank) *selectedRank = kRankTemplateLarge;
        return TilingFunc(in, *td8);
    }
    return TilingStatus::kErrRankOutOfRange;
}

}  // namespace gemma_rms_norm_cust
