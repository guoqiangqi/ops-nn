/* deep_norm_grad_v2 — TilingData POD 结构（RANK 模板分档 + reduce 双值字段）
 *
 * H12：template<int64_t kRank> struct DeepNormGradV2TilingData；至少 <4>+<8> 两份独立类型。
 *   TilingKey 只编码 RANK（broadcast 贡献维），dtype 走 DTYPE_X0。
 *   禁 kRankMax=8 padding 单一非模板 POD。
 *
 * reduce 双值字段（references/04 §6）：innerAProd/innerAProdAlign、innerRProd/innerRProdAlign 必须并行存。
 *   Align 字段：UB 预算 / DataCopyPad srcStride / ReduceXxx srcShape inner。
 *   actual 字段：CopyOut blockCount / ReduceXxx srcShape outer。
 */
#ifndef DEEP_NORM_GRAD_CUST_STRUCT_H
#define DEEP_NORM_GRAD_CUST_STRUCT_H

#include <cstdint>
#include "deep_norm_grad_v2_tiling_impl.h"

namespace deep_norm_grad_v2_tiling {

// RANK 模板分档 TilingData POD。kRank ∈ {4, 8}（broadcast 模板档）。
// 每档独立类型（sizeof 不同）；TilingKey 编码 RANK 选档，dtype 走 DTYPE_X0、RSTATE 走 reduce 有效组合。
template <int64_t kRank>
struct DeepNormGradV2TilingData {
    // ── 形状（effective_shape 折叠后 2D 视图 + 原始 rank 信息）──
    uint64_t rank;                 // 实际 rank（2..8）
    uint64_t aTotal;               // A 维总元素（REDUCE-A: P 维乘积 / REDUCE-B: M 维乘积）
    uint64_t rTotal;               // R 维总元素（REDUCE-A: M / REDUCE-B: P）

    // ── reduce 双值字段（必须并行存，references/04 §6）──
    uint64_t innerAProd;           // A 内层乘积（actual）— CopyOut blockCount / ReduceXxx srcShape outer
    uint64_t innerAProdAlign;      // A 内层乘积（align）— UB 预算 / DataCopyPad srcStride / ReduceXxx srcShape inner
    uint64_t innerRProd;           // R 内层乘积（actual）
    uint64_t innerRProdAlign;      // R 内层乘积（align）

    // ── UB 切分（3-step UB split 产物）──
    uint64_t aUbFactor;            // A 维 tile 因子（actual）
    uint64_t aUbFactorAlign;       // A 维 align 值（CeilAlign）
    uint64_t rUbFactor;            // R 维 tile 因子（actual）
    uint64_t rUbFactorAlign;       // R 维 align 值
    uint64_t rLoopCnt;             // R 维循环段数
    uint64_t aSplitChunkCnt;       // A 维切分段数（= a_o）

    // ── 多核切分（fused-A 线性分核）──
    uint64_t coreNum;              // 实际启用核数
    uint64_t aLoopCntTotal;        // A 维总循环数 = outerAProd × aSplitChunkCnt
    uint64_t aSmallCoreLoopCnt;    // 小核 loop 数
    uint64_t aBigCoreCnt;          // 大核个数
    uint64_t aBigCoreLoopCnt;      // 大核 loop 数

    // ── 二分累加 / cache 树（needs_bisection=true，REDUCE-A 主链路）──
    uint64_t bisectionPos;         // 最大 2 幂中点（host/kernel 同源，trap-018）
    uint64_t cacheCountA;          // REDUCE-A cache 树层数 = CalLog2(bisectionPos)+1
    uint64_t cacheCountB;          // REDUCE-B cache 树层数
    uint64_t rLoopCntTotalA;       // REDUCE-A 的 R 总循环（norm 轴）
    uint64_t rLoopCntTotalB;       // REDUCE-B 的 R 总循环（非 norm 维）

    // ── 标量属性 / 派生常量 ──
    double alpha;                  // double 标量属性
    float oneDiv;                  // -1/N（N=SizeOf(gamma)）
    uint64_t normN;               // N = norm 维元素总数（SizeOf(gamma)）

    // ── 控制位（编译期/运行期分发）──
    int32_t isTailR;               // REDUCE-A 是否 tail R（isTailR=true → ClearPadVf）
    int32_t isEmptyTensor;         // 空 tensor 态（坍缩 isTailR×templateType → RSTATE=e）
    int32_t templateType;          // 0=normal / 1=group（TilingKey RSTATE n,t vs gn,gt 区分；empty 时不读）
    int32_t dtypeKey;              // DTYPE_X0：0=fp32 / 1=fp16 / 2=bf16

    // ── workspace ──
    uint64_t usrWorkspaceBytes;    // 用户 workspace（REDUCE-B 跨核归约 / group 模板；normal 仍设 GetLibApiWorkSpaceSize）
    uint64_t sysWorkspaceBytes;    // 系统 workspace（GetLibApiWorkSpaceSize，≠0 正确，trap-020）

    // ── Per-input / Per-output strides（预计算入 TilingData，kernel 主循环禁重算）──
    uint64_t inStride[kNumIn][kRank];    // 6 路入参 stride（广播轴=0）
    uint64_t outStride[kNumOut][kRank];  // 4 路输出 stride（连续）
    uint64_t effShape[kRank];            // effective_shape（多核 flat→coord 用）
};

// 显式两档（独立类型，sizeof 不同）。
using DeepNormGradV2TilingData4 = DeepNormGradV2TilingData<4>;   // RANK 档 <4>（rank ≤ 4）
using DeepNormGradV2TilingData8 = DeepNormGradV2TilingData<8>;   // RANK 档 <8>（rank 5..8）

} // namespace deep_norm_grad_v2_tiling

#endif // DEEP_NORM_GRAD_CUST_STRUCT_H
