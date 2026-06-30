/* deep_norm_grad_regbase — Phase 4 Tiling 自由函数实现（HEADER/IMPL 单源）
 *
 * 复合类 = broadcast + reduce（融合）| arch35 / DAV_3510 / Ascend950PR
 * 本文件是 tiling 算法的【唯一真值源】：tiling/ 与 op_host/.../tiling_arch35.cpp
 * 都 #include 本头复用同一份自由函数实现（reduce.trap-007，禁两份独立实现）。
 *
 * 设计依据：
 *   - design/01-semantics.md （DAG / A-R 轴 / Pattern AR|ARA / 边界）
 *   - design/02-physical.md  （physical_slots 13/14, P_peak=13, VF 清单）
 *   - design/03-budget.md    （per_buf_elems<=6912 fp32, NET=221184, PEAK=8 槽=32E, cacheBuf 16KB×2）
 *
 * 资源域硬约束（HIGH，逐字遵守）：
 *   - alignment_direction(F2)：按量保留对齐方向。per_buf cap→FloorAlign；
 *     reduce size/factor→CeilAlign(aUbFactorAlign)；纯 R 的 r.i 与"扩 A"→FloorAlign。禁取严统一。
 *   - multicore_axis(C2)：当前实例多核切轴交集 = 只切 A（broadcast 可切任意外轴 ∩ reduce Normal 只切 A）。
 *   - tile_geometry(C1)：factor%64==0 ∧ aUb*rUb*dtypeB<=NET ∧ aUb<=cap(cache 树)。
 *   - tilingkey_space(D1)：RANK{4,8}×DTYPE{fp32,fp16,bf16}×RSTATE{n,t,e,gn,gt}，empty 坍缩
 *     isTailR×templateType → binary=30。RSTATE = templateType{normal,group}×isTailR + empty 坍缩态。
 */
#ifndef DEEP_NORM_GRAD_REGBASE_TILING_IMPL_H
#define DEEP_NORM_GRAD_REGBASE_TILING_IMPL_H

#include <cstdint>
#include <cstddef>

namespace deep_norm_grad_regbase_tiling {

// ───────────────────────────── 常量（phase3 真值 / 资源域硬约束）─────────────────────────────
// UB 总量与预算为 phase3 默认主档；kernel 运行时仍以 GetCoreMemSize(UB) 取真值，host tiling 用此常量精算。
constexpr uint64_t kUbTotalBytes      = 253952ULL;   // 950PR UB = 248KB（02/03-budget）
constexpr uint64_t kCacheBufBytes     = 16384ULL;    // 单类 cacheBuf 固定 16KB（needs_bisection=true）
constexpr uint64_t kIsolateBytes      = kCacheBufBytes * 2ULL;          // 双类正交归约各 1 cache 树
constexpr uint64_t kNetBytes          = kUbTotalBytes - kIsolateBytes;  // 221184（C1 budget）
constexpr uint64_t kPeakSlots         = 8ULL;        // 峰值同时存活独立切片槽（03-budget §3.1，保留供审计）
constexpr uint64_t kFp32Bytes         = 4ULL;        // UB 内驻留全 fp32
// ⚠ bug B 修复（大 M bisection 341）：per_buf 上限必须按 kernel **实际物理分配的 per_buf 槽数** 推导，
//   而非设计 PEAK=8 的峰值存活口径。kernel Init() InitBuffer 物理分配 = buf_[kWorkSlots=9] + tmpBuf_[2]
//   = 11 个 per_buf 槽（fp32）；fp16/bf16 多 castBuf → 12 槽。再加 cacheBuf_[2]=2×16KB(kIsolateBytes)。
//   旧 cap=NET/8=6912：大 M 时 11~12 个 27648B 槽 + 32768B cache = 336896B >> 248KB UB → InitBuffer 物理
//   越界 + ReduceSum 形式2(框架自动申请 tmp) 取不到空间 → 大 M bisection 路径 aivec error 341。
//   小 M（M≤2048）per_buf 远小于 cap 不触界，故仅大 M 崩、小 M PASS（与现象吻合）。
//   修正：cap = ((NET - ReduceSum 临时空间余量) / 物理槽数(12,含 castBuf 最坏)) & ~31。
constexpr uint64_t kPhysPerBufSlots   = 12ULL;       // 9 buf + 2 tmpBuf + 1 castBuf（fp16/bf16 最坏）
constexpr uint64_t kReduceTmpReserve  = 24576ULL;    // ReduceSum<AR,形式2> 框架自动申请临时空间余量
constexpr uint64_t kPerBufBytesCap    =
    (((kNetBytes - kReduceTmpReserve) / kPhysPerBufSlots) & ~static_cast<uint64_t>(31));         // 16384
constexpr uint64_t kPerBufElemsCap    = kPerBufBytesCap / kFp32Bytes;                            // 4096
// 对齐基数：broadcast per_buf 64 元素 floor（VF 对齐），同时 ≥ 32B/8elem(fp32) datablock。
constexpr uint64_t kAlignElems        = 64ULL;       // C1 factor%align==0 的 align
// VF MicroAPI 单 repeat 元素数（trap-021 / H16）：FindSplitAxis 上限须 floor 到此对齐，
//   否则 fp32 路径 LoadAlign 末段 256B 块读越界（errcode 341 / ret=507035）。
constexpr uint64_t kVfOneRepeatElems  = 64ULL;       // = VL(256B)/sizeof(fp32) = 64
constexpr uint64_t kMinBurstBytes     = 2048ULL;     // min_transfer(B5)：单次 MTE2 ≥ 2KB
constexpr uint64_t kMaxRank           = 8ULL;        // 支持 2-8 维
constexpr uint64_t kMinRank           = 2ULL;

// 轴类型（4 步归一化用）
enum class AxisType : int32_t { kA = 0, kR = 1 };

// TilingKey RSTATE 维（reduce 有效组合，5 态 = templateType{normal,group}×isTailR + empty 坍缩态）
//   n / t  = normal(templateType=0) & !isTailR / isTailR
//   e      = empty（isEmptyTensor=1，坍缩 isTailR 与 templateType；group 不与 empty 组合）
//   gn / gt= group(templateType=1) & !isTailR / isTailR（reduce references §1.1 templateType 独立 key bool）
enum class RState : int32_t {
    kNormal = 0 /*n=normal&!isTailR*/, kTailR = 1 /*t=normal&isTailR*/, kEmpty = 2 /*e=空 tensor 坍缩*/,
    kGroupNormal = 3 /*gn=group&!isTailR*/, kGroupTailR = 4 /*gt=group&isTailR*/
};

// templateType（normal vs group，靠 TilingKey 区分；同 kernel 类/TilingData/入口）
enum class TemplateType : int32_t { kNormal = 0, kGroup = 1 };

// ───────────────────────────── 基础算术工具（方向区分，alignment_direction F2）─────────────────────────────
inline uint64_t CeilDiv(uint64_t a, uint64_t b) { return b == 0 ? 0 : (a + b - 1) / b; }
inline uint64_t FloorDiv(uint64_t a, uint64_t b) { return b == 0 ? 0 : a / b; }
// CeilAlign：reduce size/factor 用（aUbFactorAlign）—— 上取整对齐，保证装得下 padding。
inline uint64_t CeilAlign(uint64_t a, uint64_t b) { return b == 0 ? a : CeilDiv(a, b) * b; }
// FloorAlign：per_buf cap、纯 R 的 r.i、"扩 A" 用 —— 下取整对齐，绝不越界。
inline uint64_t FloorAlign(uint64_t a, uint64_t b) { return b == 0 ? a : (a / b) * b; }

// 最大 2 幂中点（trap-018：host/kernel 同源，禁 host /2 + kernel FindNearestPower2 各算一套）
inline uint64_t FindNearestPower2(uint64_t n) {
    if (n < 1) return 1;
    uint64_t p = 1;
    while (p * 2ULL <= n) p *= 2ULL;
    return p;
}
// CalLog2：⌊log2(n)⌋（trap-018：cacheCount=CalLog2(bisectionPos)+1，禁 ⌈log2⌉ 高估一层）
inline int32_t CalLog2(uint64_t n) {
    if (n < 1) return 0;
    int32_t c = 0;
    while ((1ULL << (c + 1)) <= n) c++;
    return c;
}

// ═════════════════════════════ 1. 形状归一化 / PadAndSqueeze ═════════════════════════════
//
// 把 (P..., M...) 多维 shape 折叠成 2D 视图坐标系 effective_shape=(A_total, R_total)。
// broadcast 侧：对齐到 maximum_bro_shape，输出 padded_shape + broadcast_stride（广播轴 stride=0）。
// reduce 侧：4 步归一化（DropSizeOneAxes / FuseConsecutiveSameType / PadLeadingA / PadAraIfPureA）。

// ── reduce 4 步归一化（references/04 §2、§5.1.1）──

// Step1 DropSizeOneAxes：删除 axisShape==1 的轴；返回新长度 N'。
inline int32_t DropSizeOneAxes(uint64_t axisShape[], AxisType axisType[], int32_t n) {
    int32_t w = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (axisShape[i] != 1ULL) {
            axisShape[w] = axisShape[i];
            axisType[w] = axisType[i];
            ++w;
        }
    }
    return w;
}

// Step2 FuseConsecutiveSameType：相邻同类型轴乘积合并为单轴；返回新长度 N'。
inline int32_t FuseConsecutiveSameType(uint64_t axisShape[], AxisType axisType[], int32_t n) {
    if (n <= 0) return 0;
    int32_t w = 0;
    axisShape[0] = axisShape[0];
    for (int32_t i = 1; i < n; ++i) {
        if (axisType[i] == axisType[w]) {
            axisShape[w] *= axisShape[i];          // 同类型乘进当前段
        } else {
            ++w;
            axisShape[w] = axisShape[i];
            axisType[w] = axisType[i];
        }
    }
    return w + 1;
}

// Step3 PadLeadingA：若首轴不是 A（即 R 打头，REDUCE-B 情形），前补 A=1；返回 N(+1)。
// 写入到 axisShape[0..N]（调用方需保证容量 ≥ n+1）。
inline int32_t PadLeadingA(uint64_t axisShape[], AxisType axisType[], int32_t n) {
    if (n > 0 && axisType[0] == AxisType::kA) return n;   // 已是 A 打头，无需补
    for (int32_t i = n; i >= 1; --i) {                    // 后移一位
        axisShape[i] = axisShape[i - 1];
        axisType[i] = axisType[i - 1];
    }
    axisShape[0] = 1ULL;
    axisType[0] = AxisType::kA;
    return n + 1;
}

// Step4 PadAraIfPureA：纯 A（无真实 R，纯 elementwise）时前置 [A=1, R=1]（禁尾部 AR）；返回 N(+2)。
// 仅当 axisType 全为 A 时触发。写入 axisShape[0..N+1]（容量 ≥ n+2）。
inline int32_t PadAraIfPureA(uint64_t axisShape[], AxisType axisType[], int32_t n) {
    bool pureA = true;
    for (int32_t i = 0; i < n; ++i) {
        if (axisType[i] == AxisType::kR) { pureA = false; break; }
    }
    if (!pureA) return n;
    for (int32_t i = n - 1; i >= 0; --i) {                // 后移两位
        axisShape[i + 2] = axisShape[i];
        axisType[i + 2] = axisType[i];
    }
    axisShape[0] = 1ULL; axisType[0] = AxisType::kA;      // 前置 [A=1, R=1]
    axisShape[1] = 1ULL; axisType[1] = AxisType::kR;
    return n + 2;
}

// 完整 4 步归一化流水（就地修改，返回归一化后长度）。
inline int32_t NormalizeAxes(uint64_t axisShape[], AxisType axisType[], int32_t n) {
    n = DropSizeOneAxes(axisShape, axisType, n);
    n = FuseConsecutiveSameType(axisShape, axisType, n);
    n = PadLeadingA(axisShape, axisType, n);
    n = PadAraIfPureA(axisShape, axisType, n);
    return n;
}

// ── CheckBroadcastShape：广播兼容校验（trap-031；每入参轴 inShape∈{1, maxBro}）──
//   每轴要求 inShape[i]==1（广播轴）或 inShape[i]==maxBroShape[i]（一致轴）；否则不可广播 → false。
inline bool CheckBroadcastShape(const uint64_t inShape[], const uint64_t maxBroShape[], int32_t rank) {
    for (int32_t i = 0; i < rank; ++i) {
        if (inShape[i] != 1ULL && inShape[i] != maxBroShape[i]) return false;
    }
    return true;
}

// ── broadcast PadAndSqueeze：把入参对齐到 maximum_bro_shape，产 padded_shape + broadcast_stride ──
//
// inShape[rank]：入参原始（已前/后补 1 到 rank=ndimX）shape。
// maxBroShape[rank]：maximum_bro_shape（= x.shape）。
// 输出 padShape[rank]=maxBroShape；broadcastStride[rank]：广播轴(inShape[i]==1 && maxBroShape[i]>1)→0，
// 否则为该轴在入参连续布局下的 element stride。
inline void PadAndSqueeze(const uint64_t inShape[], const uint64_t maxBroShape[], int32_t rank,
                          uint64_t padShape[], uint64_t broadcastStride[]) {
    // 先算入参连续 stride（行优先，最内连续）
    uint64_t contigStride[kMaxRank] = {0};
    uint64_t acc = 1;
    for (int32_t i = rank - 1; i >= 0; --i) {
        contigStride[i] = acc;
        acc *= inShape[i];
    }
    for (int32_t i = 0; i < rank; ++i) {
        padShape[i] = maxBroShape[i];
        bool isBroAxis = (inShape[i] == 1ULL && maxBroShape[i] > 1ULL);
        broadcastStride[i] = isBroAxis ? 0ULL : contigStride[i];
    }
}

// ═════════════════════════════ 2. FindSplitAxis（broadcast UB 切分轴）═════════════════════════════
//
// 从最内向外扫，累乘超 perBufElems 时切 k 轴：a_i = perBufElems / inner、a_o = ceil(d_k / a_i)、a_i_tail。
// 命中 references/04 §3.4 三分支：末轴溢出 / 全量装入 / 一般情况。
struct SplitAxisResult {
    int32_t axis;        // 切分轴下标（-1 = 全量装入不切）
    uint64_t a_i;        // 内切因子（切轴内 tile 长）
    uint64_t a_o;        // 外切段数 = ceil(d_axis / a_i)
    uint64_t a_i_tail;   // 末段长 = d_axis - (a_o-1)*a_i
    int32_t branch;      // 0=全量装入 / 1=末轴溢出 / 2=一般情况
};

inline SplitAxisResult FindSplitAxis(const uint64_t shape[], int32_t rank, uint64_t perBufElems) {
    SplitAxisResult r{-1, 0, 1, 0, 0};
    uint64_t inner = 1;
    // 全量装入判定：总元素 ≤ perBufElems
    uint64_t total = 1;
    for (int32_t i = 0; i < rank; ++i) total *= shape[i];
    if (total <= perBufElems) {
        r.axis = -1; r.a_i = total; r.a_o = 1; r.a_i_tail = total; r.branch = 0;  // 全量装入
        return r;
    }
    for (int32_t i = rank - 1; i >= 0; --i) {
        uint64_t next = inner * shape[i];
        if (next > perBufElems) {
            r.axis = i;
            r.a_i = (inner == 0) ? 0 : (perBufElems / inner);
            // 对齐方向：per_buf cap → FloorAlign（alignment_direction F2，不取严）
            if (r.a_i >= kAlignElems) r.a_i = FloorAlign(r.a_i, kAlignElems);
            if (r.a_i == 0) r.a_i = 1;                 // 末轴溢出兜底：inner>perBufElems 时至少切 1
            r.a_o = CeilDiv(shape[i], r.a_i);
            r.a_i_tail = shape[i] - (r.a_o - 1) * r.a_i;
            // 分支判定（references/04 §3.4）：
            //   末轴溢出(1)：最内轴(i==rank-1)单轴即超 perBuf（inner==1，最内连续段本身装不下，须切最内 R 轴）
            //   一般情况(2)：累乘到某外层轴才溢出（inner>1，最内若干轴已装入，切外层）
            r.branch = (i == rank - 1) ? 1 : 2;
            return r;
        }
        inner = next;
    }
    // 不应到达（total>perBufElems 但无轴溢出）；保守按最外轴切
    r.axis = 0; r.a_i = perBufElems; r.a_o = CeilDiv(shape[0], r.a_i);
    r.a_i_tail = shape[0] - (r.a_o - 1) * r.a_i; r.branch = 2;
    return r;
}

// FindSplitAxisSafe（trap-021 / H16）：上限用 per_buf_elems_safe = floor(perBufElems/64)*64，
//   保证 VF LoadAlign 末段 256B 块读不越界。host tiling 必经此入口，禁直接传原始 perBufElems。
inline SplitAxisResult FindSplitAxisSafe(const uint64_t shape[], int32_t rank, uint64_t perBufElems) {
    uint64_t per_buf_elems_safe = (perBufElems / kVfOneRepeatElems) * kVfOneRepeatElems;  // floor(/64)*64
    if (per_buf_elems_safe == 0) per_buf_elems_safe = kVfOneRepeatElems;
    return FindSplitAxis(shape, rank, per_buf_elems_safe);
}

// ═════════════════════════════ 3. MultiCoreSplit（多核切分）═════════════════════════════
//
// C2 硬约束：当前实例只切 A 轴。两侧分核函数并存，受 C2 交集收口（只切 A）。

// ── broadcast 侧 MultiCoreSplit：total = outerProd × a_o，按 numCores 均分，前 coresTail 个核多 1 tile ──
struct MultiCoreResult {
    uint64_t numCores;       // 实际启用核数 = min(numCores, totalTiles)
    uint64_t totalTiles;     // 总 tile 数
    uint64_t tilesMain;      // 每核基本 tile 数（= totalTiles / numCores）
    uint64_t coresTail;      // 前 coresTail 个核多 1 tile（= totalTiles % numCores）
};

inline MultiCoreResult MultiCoreSplit(uint64_t outerProd, uint64_t a_o, uint64_t numCores) {
    MultiCoreResult m{0, 0, 0, 0};
    m.totalTiles = outerProd * a_o;
    if (m.totalTiles == 0 || numCores == 0) { m.numCores = 0; return m; }
    m.numCores = (m.totalTiles < numCores) ? m.totalTiles : numCores;
    m.tilesMain = m.totalTiles / m.numCores;
    m.coresTail = m.totalTiles % m.numCores;
    return m;
}

// ── reduce 侧 fused-A 线性分核（references/04 §4；PR4488 已废弃旧 block-split 字段，trap-017）──
//
// ComputeALoopCntTotal：只数 A 轴（步长 2 越过 R 轴 = "不切 R" 结构保证），累乘 outerAProd，
//   再 aLoopCntTotal = outerAProd × aSplitChunkCnt。
// axisShape/axisType：归一化后轴序列（A/R 交替）；aSplitAxisIdx：UB 切分所在轴下标；
// aSplitChunkCnt：切轴上的 chunk 段数（= a_o）。
inline uint64_t ComputeALoopCntTotal(const uint64_t axisShape[], const AxisType axisType[],
                                     int32_t aSplitAxisIdx, uint64_t aSplitChunkCnt) {
    uint64_t outerAProd = 1;
    // for k=0;k<aSplitAxisIdx;k+=2 —— 步长 2 越过 R 轴，只累乘外层 A 轴（不切 R 的结构保证）
    for (int32_t k = 0; k < aSplitAxisIdx; k += 2) {
        if (axisType[k] == AxisType::kA) outerAProd *= axisShape[k];
    }
    return outerAProd * aSplitChunkCnt;
}

// ComputeCoreBalance：大小核均衡。
struct CoreBalanceResult {
    uint64_t aSmallCoreLoopCnt;   // 小核 loop 数 = aLoopCntTotal / coreNum
    uint64_t aBigCoreCnt;         // 大核个数 = aLoopCntTotal % coreNum
    uint64_t aBigCoreLoopCnt;     // 大核 loop 数 = small + (big>0 ? 1 : 0)
    uint64_t coresUsed;           // 实际启用核数
};

inline CoreBalanceResult ComputeCoreBalance(uint64_t aLoopCntTotal, uint64_t coreNum) {
    CoreBalanceResult c{0, 0, 0, 0};
    if (coreNum == 0) return c;
    c.aSmallCoreLoopCnt = aLoopCntTotal / coreNum;
    c.aBigCoreCnt = aLoopCntTotal % coreNum;
    c.aBigCoreLoopCnt = c.aSmallCoreLoopCnt + (c.aBigCoreCnt > 0 ? 1ULL : 0ULL);
    c.coresUsed = (aLoopCntTotal < coreNum) ? aLoopCntTotal : coreNum;
    return c;
}

// group 路由判据（references/04 §Group）：aLoopCntTotal ≤ coreNum/2 && rLoopCntTotal ≥ 2 → group 模板。
inline TemplateType PickTemplateType(uint64_t aLoopCntTotal, uint64_t rLoopCntTotal, uint64_t coreNum) {
    if (aLoopCntTotal <= coreNum / 2ULL && rLoopCntTotal >= 2ULL) return TemplateType::kGroup;
    return TemplateType::kNormal;
}

// group 模板 workspace 字节（trap-026）：usrWorkspace = rGroupCnt × aTotal × sizeof(float) + lib。
//   kernel 侧 ProcessGroup 配套调 SetScheduleMode(1)（trap-025，否则跨核 SyncAll 挂死）。
inline uint64_t ComputeGroupWorkspaceBytes(uint64_t rGroupCnt, uint64_t aTotal, uint64_t libWorkspaceBytes) {
    return rGroupCnt * aTotal * static_cast<uint64_t>(sizeof(float)) + libWorkspaceBytes;
}

// ═════════════════════════════ 4. 3-step UB split（reduce UB 切分）═════════════════════════════
//
// references/04 §5：Step1 A 维初始切分 / Step2 R 维切分（解预算反解 r.i_max）/ Step3 R 满载回扩 A。
struct UbSplitResult {
    uint64_t aUbFactor;        // A 维 tile 因子（actual）
    uint64_t aUbFactorAlign;   // A 维 align 值（CeilAlign，用于 UB 预算 / srcShape inner）
    uint64_t rUbFactor;        // R 维 tile 因子（actual）
    uint64_t rUbFactorAlign;   // R 维 align 值
    uint64_t rLoopCnt;         // R 维循环段数
    bool isTailR;              // 是否 tail R（rUbFactor < R_total）
};

// Step1：A 维初始切分。atmp = MAX_INNER_A_INIT / sizeof(D_T)；tail R 时下界 CeilDiv(totalA, coreNum)。
//   maxInnerAInit：A 维初始上限（字节）；dtypeBytes：输入 dtype 字节数；
//   totalA：A 维总元素；coreNum：核数；isTailRHint：是否存在 tail R（影响下界）。
inline uint64_t UbSplitStep1_InitA(uint64_t maxInnerAInit, uint64_t dtypeBytes,
                                   uint64_t totalA, uint64_t coreNum, bool isTailRHint) {
    uint64_t atmp = (dtypeBytes == 0) ? maxInnerAInit : (maxInnerAInit / dtypeBytes);
    if (atmp == 0) atmp = 1;
    uint64_t aInit = (atmp < totalA) ? atmp : totalA;
    if (isTailRHint && coreNum > 0) {
        uint64_t lower = CeilDiv(totalA, coreNum);     // tail R 时 A 下界，保证分核覆盖
        if (aInit < lower) aInit = (lower < totalA) ? lower : totalA;
    }
    if (aInit == 0) aInit = 1;
    return aInit;
}

// Step2：R 维切分。解预算反解 r.i_max；tailR + 单 chunk 时 skip FloorAlign（避免 FloorAlign(8,16)=0 退化）。
//   ubAvailable：可用 UB 字节（NET）；aTotalForBudget：A 维参与预算的元素数（aUbFactorAlign×innerAProdAlign）；
//   bytesPerRElem：每 R 元素占字节（含 reduce 簿记）；rTotal：R 维总元素；alignR：R 对齐基数。
inline uint64_t UbSplitStep2_R(uint64_t ubAvailable, uint64_t aTotalForBudget,
                               uint64_t bytesPerRElem, uint64_t rTotal, uint64_t alignR,
                               uint64_t outBytes, bool& outIsTailR) {
    uint64_t denom = aTotalForBudget * bytesPerRElem;
    uint64_t rIMax = (denom == 0) ? rTotal
                                  : ((ubAvailable > outBytes) ? (ubAvailable - outBytes) / denom : 1ULL);
    if (rIMax == 0) rIMax = 1;
    uint64_t rUb = (rIMax < rTotal) ? rIMax : rTotal;
    bool singleChunk = (rUb >= rTotal);
    outIsTailR = (rUb < rTotal);
    // tailR + 单 chunk 时 skip FloorAlign（references/04 §5.2.3）——避免 FloorAlign(8,16)=0 退化
    if (!(outIsTailR && singleChunk) && rUb >= alignR) {
        rUb = FloorAlign(rUb, alignR);                 // 纯 R 的 r.i → FloorAlign（F2）
        if (rUb == 0) rUb = alignR;
    }
    if (rUb == 0) rUb = 1;
    return rUb;
}

// Step3：R 满载回扩 A。R 已全装入（rUb>=rTotal）时用 FloorAlign/FloorDiv 回扩 A（绝不 CeilAlign）。
//   只有 "R 已全装入" 才回扩（guard: rUbFactor >= rTotal）；否则保持 Step1 的 aInit。
inline uint64_t UbSplitStep3_ExpandA(uint64_t aInit, uint64_t rUbFactor, uint64_t rTotal,
                                     uint64_t ubAvailable, uint64_t bytesPerAElem,
                                     uint64_t totalA, uint64_t alignA, uint64_t outBytes) {
    // guard：仅当 R 已全装入才回扩 A（rUbFactor >= rTotal）
    if (rUbFactor < rTotal) return aInit;              // R 未全装入 → 不回扩（守卫，对应出口检查 grep）
    uint64_t denom = bytesPerAElem;
    uint64_t aMax = (denom == 0) ? totalA
                                 : ((ubAvailable > outBytes) ? (ubAvailable - outBytes) / denom : aInit);
    uint64_t aExp = (aMax < totalA) ? aMax : totalA;
    if (aExp < aInit) aExp = aInit;                    // 回扩不应缩小
    // 扩 A → FloorAlign（alignment_direction F2，绝不 CeilAlign）
    if (aExp >= alignA) aExp = FloorAlign(aExp, alignA);
    if (aExp == 0) aExp = 1;
    return aExp;
}

// ── cacheBuf 硬约束运行时校验（needs_bisection=true）──
// cacheCount × aTotalAlign × innerAProdAlign × sizeof(float) ≤ cacheBufUbSize(16384)。
// 超阈 → 返回 false（TILING_FAIL，交 group 模板，overbudget_fallback L4）。
inline bool CheckCacheBudget(uint64_t rLoopCntTotal, uint64_t aTotalAlign, uint64_t innerAProdAlign) {
    uint64_t bisectionPos = FindNearestPower2(rLoopCntTotal);
    int32_t cacheCount = CalLog2(bisectionPos) + 1;
    uint64_t need = static_cast<uint64_t>(cacheCount) * aTotalAlign * innerAProdAlign * kFp32Bytes;
    return need <= kCacheBufBytes;
}
inline int32_t ComputeCacheCount(uint64_t rLoopCntTotal) {
    return CalLog2(FindNearestPower2(rLoopCntTotal)) + 1;
}

// ── min-burst ≥ 2KB 校验（min_transfer B5）──
// 最内连续搬运量 = innerContigElems × dtypeBytes ≥ 2048。
inline bool CheckMinBurst(uint64_t innerContigElems, uint64_t dtypeBytes) {
    return innerContigElems * dtypeBytes >= kMinBurstBytes;
}

// ═════════════════════════════ 5. 地址计算函数 ═════════════════════════════

// FlatToEffectiveCoord：把 flat tile 序号映射到 effective_shape 多维坐标（行优先）。
//   flatIdx：tile 线性序号；effShape[rank]：effective_shape；coordOut[rank]：输出坐标。
inline void FlatToEffectiveCoord(uint64_t flatIdx, const uint64_t effShape[], int32_t rank,
                                 uint64_t coordOut[]) {
    for (int32_t i = rank - 1; i >= 0; --i) {
        uint64_t d = effShape[i];
        coordOut[i] = (d == 0) ? 0 : (flatIdx % d);
        flatIdx = (d == 0) ? 0 : (flatIdx / d);
    }
}

// CalcInputOffset：按 per-input stride（广播轴 stride=0）算入参 GM 偏移。
//   coord[rank]：effective_shape 坐标；stride[rank]：该入参 broadcast_stride（广播轴=0）。
inline uint64_t CalcInputOffset(const uint64_t coord[], const uint64_t stride[], int32_t rank) {
    uint64_t off = 0;
    for (int32_t i = 0; i < rank; ++i) off += coord[i] * stride[i];
    return off;
}

// CalcTransfer：算单次 tile 的搬运参数（连续段长 + 段数）。
//   tileShape[rank]：本 tile 各维长；返回 burst 连续元素数（最内维）+ blockCount（外层乘积）。
struct TransferParam {
    uint64_t burstElems;    // 最内连续段元素数
    uint64_t blockCount;    // 外层块数
};
inline TransferParam CalcTransfer(const uint64_t tileShape[], int32_t rank) {
    TransferParam t{1, 1};
    if (rank <= 0) return t;
    t.burstElems = tileShape[rank - 1];
    for (int32_t i = 0; i < rank - 1; ++i) t.blockCount *= tileShape[i];
    return t;
}

// ═════════════════════════════ 6. Per-input strides 预计算 ═════════════════════════════
//
// 在 Tiling 阶段一次性算好 N_IN/N_OUT 路 stride（广播轴 stride=0）存入 TilingData。
// Kernel 主循环禁重算 stride。

constexpr int32_t kNumIn = 6;    // dy, x, gx, gamma, mean, rstd
constexpr int32_t kNumOut = 4;   // dx, dgx, dbeta, dgamma

// 入参广播轴掩码（按 01-semantics broadcast stride 表）：
//   dy/x/gx：全连续（无广播轴）；gamma：沿 P 广播（非 norm 维 stride=0）；
//   mean/rstd：沿 M 广播（norm 维 stride=0）。
// inShapes[kNumIn][rank]：各入参对齐后 shape（1 表示广播轴）；maxBroShape[rank]：x.shape。
// strideOut[kNumIn][rank]：输出 per-input stride（广播轴=0）。
inline void PrecomputeInputStrides(const uint64_t inShapes[][kMaxRank], const uint64_t maxBroShape[],
                                   int32_t rank, uint64_t strideOut[][kMaxRank]) {
    for (int32_t p = 0; p < kNumIn; ++p) {
        uint64_t padShape[kMaxRank];
        PadAndSqueeze(inShapes[p], maxBroShape, rank, padShape, strideOut[p]);
    }
}

// PrecomputeOutputStrides：输出 dx/dgx = x.shape（连续）；dbeta/dgamma = gamma.shape（连续）。
// outShapes[kNumOut][rank]：各输出 shape。strideOut[kNumOut][rank]：连续 stride（输出无广播）。
inline void PrecomputeOutputStrides(const uint64_t outShapes[][kMaxRank], int32_t rank,
                                    uint64_t strideOut[][kMaxRank]) {
    for (int32_t o = 0; o < kNumOut; ++o) {
        uint64_t acc = 1;
        for (int32_t i = rank - 1; i >= 0; --i) {
            strideOut[o][i] = acc;
            acc *= outShapes[o][i];
        }
    }
}

// ═════════════════════════════ 7. TilingKey 编码（D1）═════════════════════════════
//
// 维度并集：RANK{4,8} × DTYPE{fp32,fp16,bf16} × RSTATE{n,t,e,gn,gt} → binary=30。
//   RSTATE 5 态 = templateType{normal,group} × isTailR + empty 坍缩态：
//     normal: n(!isTailR)=0 / t(isTailR)=1；empty: e=2（坍缩 isTailR×templateType）；
//     group:  gn(!isTailR)=3 / gt(isTailR)=4（reduce references §1.1 templateType 为独立 key bool）。
//   group 不与 empty 组合（reduce §1.1/§G.6 互斥），故 e 态唯一、每 (RANK,DTYPE) 仅 1 个。
// encoded = (rankIdx*3 + dtypeIdx)*5 + rstateIdx，全表 unique（0..29）。
enum class DtypeX : int32_t { kFp32 = 0, kFp16 = 1, kBf16 = 2 };

constexpr int32_t kRStateCount = 5;             // RSTATE 维基数（n,t,e,gn,gt）

inline int32_t RankToIdx(uint64_t rank) {
    // broadcast RANK 模板分档：rank ≤ 4 → 档<4>（idx0）；rank > 4 → 档<8>（idx1）。
    return (rank <= 4ULL) ? 0 : 1;
}

// 把 (templateType, isTailR, isEmpty) 归一到 RSTATE 5 态。
//   isEmpty=true → 强制 e（坍缩 isTailR 与 templateType；group 不与 empty 组合）。
//   normal(kNormal) → n/t；group(kGroup) → gn/gt，由 isTailR 选。
inline RState ResolveRState(TemplateType tt, bool isTailR, bool isEmpty) {
    if (isEmpty) return RState::kEmpty;          // 坍缩态
    if (tt == TemplateType::kGroup) return isTailR ? RState::kGroupTailR : RState::kGroupNormal;
    return isTailR ? RState::kTailR : RState::kNormal;
}

// 主编码入口：从结构化 tiling 决策（templateType / isTailR / isEmpty）直接编码。
inline int32_t EncodeTilingKey(uint64_t rank, DtypeX dt, TemplateType tt, bool isTailR, bool isEmpty) {
    int32_t rankIdx = RankToIdx(rank);
    int32_t dtypeIdx = static_cast<int32_t>(dt);
    int32_t rstateIdx = static_cast<int32_t>(ResolveRState(tt, isTailR, isEmpty));
    return (rankIdx * 3 + dtypeIdx) * kRStateCount + rstateIdx;
}

// 便捷重载：直接给定已归一的 RSTATE（empty 仍强制坍缩为 e，防越权传 gn/gt+empty）。
inline int32_t EncodeTilingKey(uint64_t rank, DtypeX dt, RState rs, bool isEmpty) {
    int32_t rankIdx = RankToIdx(rank);
    int32_t dtypeIdx = static_cast<int32_t>(dt);
    int32_t rstateIdx = isEmpty ? static_cast<int32_t>(RState::kEmpty) : static_cast<int32_t>(rs);
    return (rankIdx * 3 + dtypeIdx) * kRStateCount + rstateIdx;
}
constexpr int32_t kTilingKeyBinaryCount = 30;   // 2(RANK) × 3(DTYPE) × 5(RSTATE)

} // namespace deep_norm_grad_regbase_tiling

#endif // DEEP_NORM_GRAD_REGBASE_TILING_IMPL_H
