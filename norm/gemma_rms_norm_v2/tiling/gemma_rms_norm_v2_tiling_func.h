/* gemma_rms_norm_v2 — Tiling 自由函数（host 端，函数模块独立实现）
 *
 * 复合算子 class = broadcast + reduce（PRIMARY=broadcast / SECONDARY=reduce）。
 * 目标 Ascend950 / arch35 / RegBase / NpuArch=3510。
 *
 * ⚠ 共享纪律（§12 + trap-007）：本 header 是 tiling/ 与 op_host/.../tiling_arch35.cpp 的
 *   **唯一一份**函数实现。op_host 侧 tiling_arch35.cpp 直接 `#include` 本文件复用，禁止两份独立实现。
 *   本文件为纯算术 host 函数 + POD 定义，**不依赖** CANN/AscendC 头（便于函数模块独立 UT 编译）。
 *   运行时取 UB/coreNum 由调用方（op_host）注入 GemmaTilingEnv，本文件不硬编码硬件值。
 *
 * 对齐方向（F2 HIGH 逐量保留，禁取严统一）：
 *   - per_buf cap（broadcast）          → FloorAlign（向下）   : CapFloorAlign
 *   - reduce size/factor(aUbFactorAlign)→ CeilAlign（向上）    : CeilAlign
 *   - 纯 R 的 r.i 与「扩 A」(reduce)     → FloorAlign（向下）   : FloorAlign
 *   align 基数恒 = 64（broadcast 64 元素 VF floor ∩ reduce block 对齐相容）。
 */
#ifndef GEMMA_RMS_NORM_CUST_TILING_FUNC_H
#define GEMMA_RMS_NORM_CUST_TILING_FUNC_H

#include <cstdint>
#include <cstddef>

namespace gemma_tiling {

// ------------------------------------------------------------------ 常量
constexpr int64_t kAlign            = 64;        // tile 因子对齐基数（64 元素 floor / cache 相容）
constexpr int64_t kCacheBufUbBytes  = 16384;     // reduce cacheBuf 隔离扣减（16KB，两路通用）
constexpr int64_t kBlockBytes       = 32;        // 32B datablock 对齐
constexpr int64_t kMinBurstBytes    = 2048;      // reduce 单次 MTE2 ≥ 2KB 下限（min_transfer B5）
constexpr int64_t kSizeofFp32       = 4;         // per_buf 配额恒按 fp32 4B（buffer_byte_width X4 / G2）
constexpr int64_t kMaxRank          = 8;         // x rank 1..8
constexpr int64_t kPoolSlots        = 7;         // 切片池同时存活峰值槽（cacheBuf 隔离不入池），phase3 §1.1
// ⚠ 修 507035（真机坐实）：kernel 用 pipe_.InitBuffer **静态分配** 8 块 perBuf 大小的 TBuf
//   （tmpBuf=2 + xInBuf[0] + xInBuf[1] + rstdOut + rstdBrc + gammaIn + yOut），TBuf 不分时复用、
//   全 kernel 生命期常驻。03-budget §2 的「峰值同时存活 7 槽（max 非求和）」是 *逻辑* 峰值模型，
//   与 *物理* InitBuffer 静态分配不一致：实际 UB 占用 = cacheBuf(16384) + 8×perBuf，恒 8 槽。
//   per_buf 必须按 **物理槽数 8** 反解 cap（NET/8），否则 slot=aUbFA×rUbFA 取到 8480 时
//   16384 + 8×8480×4 = 287744 > UB_TOTAL(253952) → B5/B6/B7 基址越 UB 顶 → VF LoadAlign/StoreAlign
//   末段 256B 块读越界（aivec error code 341）→ 507035 向量核异常。NET/8 → cap=7424 → 总占恰 ≤ UB。
constexpr int64_t kPhysPerBufSlots  = 8;         // kernel InitBuffer 静态分配的 perBuf 物理槽数（UB cap 反解用）
constexpr int64_t kNumOut           = 2;         // y + rstd
constexpr int64_t kMaxInputSlotsT   = 2;         // input_strides 第一维（x + gamma；与 OpDef Input 一致）
constexpr int64_t kMaxOutputSlotsT  = 2;         // output_strides 第一维（y + rstd；与 OpDef Output 一致）
constexpr int64_t kVfOneRepeatElems = 64;        // 256B / fp32 4B = 64（VF 块读对齐安全口径基数，trap-021）

// dtype 枚举（与 OpDef DataType 注册一致；rstd 恒 fp32 不参与 key）
enum class GemmaDtype : int { kFp32 = 0, kFp16 = 1, kBf16 = 2 };

// reduce 有效组合维（RSTATE，坍缩后）：n=!isTailR / t=isTailR / e=empty 坍缩（isTailR 不读）
enum class RState : int { kNormal = 0, kTailR = 1, kEmpty = 2 };

// schMode 档（RANK 双档进 TilingKey，SCH_MODE 机制）：RANK≤4→0 / RANK≥5→1。
// 设计 = Normal 模板（R 不跨核切），无跨核归约分流，故仅此一个调度维。
constexpr int kSchModeRank4 = 0;   // TPL_SCH_MODE_0
constexpr int kSchModeRank8 = 1;   // TPL_SCH_MODE_2

// ------------------------------------------------------------------ 环境（运行时注入，禁硬编码）
struct GemmaTilingEnv {
    int64_t ubTotalBytes;   // GetCoreMemSize(UB) 真值（如 253952）
    int64_t coreNum;        // GetCoreNumAiv / 多核切分核数
};

// ============================================================ 对齐工具（逐量方向保留）
inline int64_t CeilDiv(int64_t a, int64_t b) { return b == 0 ? 0 : (a + b - 1) / b; }
inline int64_t FloorDiv(int64_t a, int64_t b) { return b == 0 ? 0 : a / b; }

// size/factor 向上（reduce aUbFactorAlign）：算大不会漏数据，CopyOut 末块靠 tail 修正
inline int64_t CeilAlign(int64_t x, int64_t align) {
    if (align <= 0) return x;
    return ((x + align - 1) / align) * align;
}
// 纯 R 的 r.i / 「扩 A」向下（reduce）：装入容量不可超，必须向下
inline int64_t FloorAlign(int64_t x, int64_t align) {
    if (align <= 0) return x;
    return (x / align) * align;
}
// per_buf cap 向下（broadcast）：cap 是容量上界，向下保证不越界
inline int64_t CapFloorAlign(int64_t x, int64_t align) { return FloorAlign(x, align); }

// 2 幂工具（cache tree；host/kernel 同源 trap-018）
inline int64_t FindNearestPower2(int64_t v) {
    if (v <= 1) return 1;
    int64_t p = 1;
    while ((p << 1) <= v) p <<= 1;
    return p;                                  // ≤ v 的最大 2 幂
}
inline int64_t CalLog2(int64_t v) {            // ⌊log2 v⌋
    int64_t r = 0;
    while ((int64_t(1) << (r + 1)) <= v) ++r;
    return r;
}

inline int64_t DtypeBytes(GemmaDtype dt) {
    return dt == GemmaDtype::kFp32 ? 4 : 2;    // fp16/bf16 = 2B
}

// ============================================================ TilingData POD（双值字段 + RANK 模板分档）
// 6b reduce 双值字段：actual 用于 CopyOut blockCount / ReduceXxx srcShape outer；
//                    align 用于 UB 预算 / DataCopyPad srcStride / ReduceXxx srcShape inner。
// 6a broadcast：template<int64_t kRank> 模板分档，至少 <4>+<8> 两份独立类型；
//   TilingKey 只编码 RANK，dtype 走 DTYPE_X0；禁 kRankMax=8 padding 单一非模板 POD。
// ⚠ 字段布局与 op_kernel/arch35/gemma_rms_norm_v2_tiling_struct.h::GemmaRmsNormV2TilingData<kRank>
//   逐字段同名同序同类型（trap-007 单源头；kernel GET_TILING_DATA_WITH_STRUCT 直读，二进制兼容）。
template <int64_t kRank>
struct GemmaRmsNormV2TilingData {
    static constexpr int64_t kRankValue = kRank;

    // ---- 多核切分（C2：只切 A 轴；Normal 模板，R 不跨核）----
    int64_t coreNum;            // 实际使用核数
    int64_t aLoopCntTotal;      // 所有外层 A 轴 fused 乘积 × aSplitChunkCnt
    int64_t aBigCoreLoopCnt;    // 大核每核 A loop 数
    int64_t aSmallCoreLoopCnt;  // 小核每核 A loop 数
    int64_t aBigCoreCnt;        // 大核个数（= aLoopCntTotal % coreNum）
    int64_t blockDim;           // 实际下发 BlockDim（= coreNum）
    int64_t tailA;              // A 维尾块长度

    // ---- UB split（A 维）双值字段 ----
    int64_t innerAProd;         // actual：A bundle 内层乘积
    int64_t innerAProdAlign;    // align：UB 预算 / srcShape inner
    int64_t aUbFactor;          // actual：A 维单 tile 因子
    int64_t aUbFactorAlign;     // align（CeilAlign）：UB 预算 / DataCopyPad srcStride
    int64_t aBlockFactor;       // 单核单 tile A 行数（= aUbFactor）

    // ---- UB split（R 维）双值字段 ----
    int64_t innerRProd;         // actual：R bundle 内层乘积
    int64_t innerRProdAlign;    // align：ReduceXxx srcShape inner
    int64_t rUbFactor;          // actual：R 维单 tile（chunk）因子
    int64_t rUbFactorAlign;     // align

    // ---- 256B 对齐安全口径（trap-021）----
    int64_t perBufElemsSafe;    // = FloorAlign(per_buf_elems, kVfOneRepeatElems)
    int64_t perBufElems;        // 未对齐 per_buf 元素数（审计；FindSplitAxis 禁用）

    // ---- reduce cache tree（needs_bisection=true）----
    int64_t rLoopCntTotal;      // R 轴 chunk 总数
    int64_t bisectionPos;       // FindNearestPower2(rLoopCntTotal)
    int64_t bisectionTail;      // rLoopCntTotal - bisectionPos
    int64_t cacheCount;         // CalLog2(bisectionPos)+1
    int64_t cacheBufUbSize;     // cacheBuf 实占字节（≤ 16KB）
    int64_t aSplitChunkCnt;     // A 维切分后每外层 A 的 chunk 数

    // ---- 形状元信息 ----
    int64_t aTotal;             // 前缀维（A）总元素数 = prod(x_shape[:m])
    int64_t rTotal;             // norm 维（R）总元素数 = n = prod(x_shape[m:])
    int64_t mPrefix;            // m = x.dims() - gamma.dims()
    int64_t rankActual;         // 实际 rank（1..8）

    // ---- post_op / 常量（修 Bug B：int64 位承载，绕过 float 字段 tiling 传输破坏，与 _struct.h 同布局）----
    int64_t invRTotalBits;      // bit-cast of float (1/n, mul_invRTotal)
    int64_t epsilonBits;        // bit-cast of float (eps, mean+eps)

    // ---- per-input strides（broadcast §5：预计算入 TilingData，kernel 主循环禁重算，B6/H4）----
    int64_t input_strides[kMaxInputSlotsT][kRank];     // [x, gamma] 逐轴 stride（广播轴=0）
    int64_t output_strides[kMaxOutputSlotsT][kRank];   // [y, rstd] 逐轴 stride

    // ---- 兼容别名视图（与 input_strides/output_strides 内容等价，NDDMA 语义命名直取）----
    int64_t xStride[kRank];        // == input_strides[0]
    int64_t gammaStride[kRank];    // == input_strides[1]
    int64_t rstdStride[kRank];     // == output_strides[1]
    int64_t yStride[kRank];        // == output_strides[0]

    // ---- TilingKey 维度（schMode 由 key/模板携带；rstate/dtype 编码字段）----
    int schMode;                // 0 TPL_SCH_MODE_0(RANK≤4) / 1 TPL_SCH_MODE_2(RANK≥5)
    int rState;                 // RState（0 n / 1 t / 2 e）
    int dtypeKey;               // GemmaDtype（0 fp32 / 1 fp16 / 2 bf16）
    int isEmptyTensor;          // 1=空 Tensor 短路；rState=kEmpty 时 isTailR 不读（坍缩）

    // GetInvRTotal / GetEpsilon：从 int64 位承载字段 bit-cast 回 float（host 侧审计/日志；与 _struct.h 同口径）。
    inline float GetInvRTotal() const {
        uint32_t bits = static_cast<uint32_t>(invRTotalBits);
        float f; __builtin_memcpy(&f, &bits, sizeof(float)); return f;
    }
    inline float GetEpsilon() const {
        uint32_t bits = static_cast<uint32_t>(epsilonBits);
        float f; __builtin_memcpy(&f, &bits, sizeof(float)); return f;
    }
};

// ============================================================ 1b. reduce 4 步归一化
// 轴类型：A=0（前缀/行维，输出仍存在）/ R=1（norm 维，被归约）。
enum AxisType : int { AX_A = 0, AX_R = 1 };

// Step1 DropSizeOneAxes：删除 axisShape==1 的轴 → 返回新轴数 N'
inline int64_t DropSizeOneAxes(int64_t axisShape[], int axisType[], int64_t N) {
    int64_t w = 0;
    for (int64_t i = 0; i < N; ++i) {
        if (axisShape[i] != 1) {
            axisShape[w] = axisShape[i];
            axisType[w]  = axisType[i];
            ++w;
        }
    }
    return w;
}

// Step2 FuseConsecutiveSameType：连续同类型相乘融合 → N'
inline int64_t FuseConsecutiveSameType(int64_t axisShape[], int axisType[], int64_t N) {
    if (N <= 0) return 0;
    int64_t w = 0;
    axisShape[0] = axisShape[0];
    for (int64_t i = 1; i < N; ++i) {
        if (axisType[i] == axisType[w]) {
            axisShape[w] *= axisShape[i];      // 同类型融合
        } else {
            ++w;
            axisShape[w] = axisShape[i];
            axisType[w]  = axisType[i];
        }
    }
    return w + 1;
}

// Step3 PadLeadingA：融合后首轴若是 R（非 A）→ 前置 [A=1] → N+1
inline int64_t PadLeadingA(int64_t axisShape[], int axisType[], int64_t N) {
    if (N <= 0) return N;
    if (axisType[0] == AX_A) return N;          // 首轴已是 A，无需补
    for (int64_t i = N; i > 0; --i) {           // 右移腾首位
        axisShape[i] = axisShape[i - 1];
        axisType[i]  = axisType[i - 1];
    }
    axisShape[0] = 1;
    axisType[0]  = AX_A;
    return N + 1;
}

// Step4 PadAraIfPureA：纯 A（无 R 轴，elementwise 退化）→ 前置 [A=1, R=1] → N+2
//   ⚠ 前置 [A=1,R=1]，禁尾部 AR（避免末-R 起头）。
inline int64_t PadAraIfPureA(int64_t axisShape[], int axisType[], int64_t N) {
    bool hasR = false;
    for (int64_t i = 0; i < N; ++i) if (axisType[i] == AX_R) { hasR = true; break; }
    if (hasR) return N;                          // 有 R 轴，不退化
    for (int64_t i = N + 1; i > 1; --i) {        // 右移 2 位
        axisShape[i] = axisShape[i - 2];
        axisType[i]  = axisType[i - 2];
    }
    axisShape[0] = 1; axisType[0] = AX_A;        // 前置 A=1
    axisShape[1] = 1; axisType[1] = AX_R;        // 前置 R=1
    return N + 2;
}

// 4 步归一化串联：输入原始 axisShape/axisType（长度 N），原地归一，返回归一后轴数。
// 归一后本算子恒 Pattern = AR（axisNum=2, isTailR=true），m≥1 保证不退化（ASSUMPTION-1）。
inline int64_t NormalizeAxes(int64_t axisShape[], int axisType[], int64_t N) {
    N = DropSizeOneAxes(axisShape, axisType, N);
    N = FuseConsecutiveSameType(axisShape, axisType, N);
    N = PadLeadingA(axisShape, axisType, N);
    N = PadAraIfPureA(axisShape, axisType, N);
    return N;
}

// isTailR = (axisNum % 2 == 0)
inline bool ComputeIsTailR(int64_t axisNum) { return (axisNum % 2) == 0; }

// ============================================================ 2b. reduce 3-step UB split
// Step1（A 维初始切分）：atmp = MAX_INNER_A_INIT / sizeof(D_T)；tailR 时下界 CeilDiv(totalA, coreNum)
constexpr int64_t kMaxInnerAInitBytes = 8192;   // A 维初始切分上界字节（references/04 §5.1）

struct UbSplitResult {
    int64_t aUbFactor;
    int64_t aUbFactorAlign;     // CeilAlign(向上)
    int64_t rUbFactor;          // chunk 长
    int64_t rUbFactorAlign;
    int64_t rLoopCnt;           // R 轴 chunk 数
    bool    skipFloorAlign;     // step2 单 chunk tailR 时 skip FloorAlign（避免 Floor(8,16)=0）
};

// Step1：A 维初始 tile（CeilAlign 向上，size/factor 方向）
inline int64_t UbSplitStep1A(int64_t totalA, int64_t coreNum, int64_t dtypeBytes, bool isTailR) {
    int64_t atmp = kMaxInnerAInitBytes / (dtypeBytes <= 0 ? 4 : dtypeBytes);
    int64_t aUb = atmp;
    if (aUb > totalA) aUb = totalA;
    if (isTailR) {
        int64_t lower = CeilDiv(totalA, coreNum <= 0 ? 1 : coreNum);  // tailR 下界
        if (aUb < lower) aUb = lower;
    }
    if (aUb < 1) aUb = 1;
    return aUb;
}

// Step2（R 维切分）：预算反解 r.i_max；tailR + 单 chunk 时 skip FloorAlign（references/04 §5.2.3）
//   budget = NET - outBytes；每 R elem 字节 bytesPerRElem。
inline UbSplitResult UbSplitStep2R(int64_t totalA, int64_t totalR, int64_t coreNum,
                                   GemmaDtype dt, int64_t netBytes) {
    UbSplitResult res{};
    int64_t dtb = DtypeBytes(dt);
    bool isTailR = true;                          // 本算子 Pattern=AR 恒 isTailR=true
    int64_t aUb = UbSplitStep1A(totalA, coreNum, dtb, isTailR);
    res.aUbFactor = aUb;
    res.aUbFactorAlign = CeilAlign(aUb, kAlign);  // size/factor → CeilAlign 向上（F2）

    // bytesPerRElem = (DB×N_pre_reuse + N_pre_parallel)×sizeof(D_T) + 2×sizeof(float)
    //   DB=2, N_pre_reuse=1, N_pre_parallel=1 → (2+1)×dtb + 2×4
    int64_t bytesPerRElem = (2 * 1 + 1) * dtb + 2 * kSizeofFp32;
    int64_t outBytes = kNumOut * res.aUbFactorAlign * dtb;  // N_out × aTotal × sizeof(D_T)
    int64_t avail = netBytes - outBytes;
    if (avail < 0) avail = 0;
    int64_t denom = res.aUbFactorAlign * bytesPerRElem;
    int64_t riMax = denom <= 0 ? totalR : avail / denom;    // R 单 tile 上界
    if (riMax < 1) riMax = 1;

    // ── per_buf 槽预算硬上界（修 Bug A，对齐 03-budget §1.2 / B1·HIGH ub_budget）──
    //   8 物理槽（cacheBuf 隔离 16KB + 7 切片池槽 B1..B7），per_buf 一律按 fp32 4B 计：
    //   per_buf_elems = aUbFactorAlign × rUbFactorAlign ≤ PerBufElemsCap(NET, P_pool=7)。
    //   上面的 bytesPerRElem 预算只计了 preReduce(x reuse DB=2 + gamma)+tmp×2，**漏计 B4/B5/B6/B7
    //   四个 broadcast/输出槽**（各 4B/elem），故 b16（dtb 小）下 riMax 偏大 → 7 槽 × per_buf 溢出 256KB UB
    //   → broadcast 相位访问越界 UB（B5/B6/B7 基址 > UB_TOTAL）触发 AIV 向量核异常 507035。
    //   此处按设计 per_buf cap 收缩 rUb（大 norm 维由 rUbFactor 切多 R chunk，cache tree 收敛），
    //   与 fp32 既有（已 PASS）行为一致。非改设计：03-budget 早已锁 per_buf ≤ NET/7。
    //   ⚠ 修 507035：cap 按 **物理 InitBuffer 槽数 8**（kPhysPerBufSlots）反解，非逻辑峰值 7（kPoolSlots）。
    //   TBuf 静态常驻不分时复用 → 实占 = cacheBuf(16384) + 8×perBuf；NET/8 → cap=7424，总占 ≤ UB。
    int64_t perBufBytesCap = (netBytes / (kPhysPerBufSlots <= 0 ? 1 : kPhysPerBufSlots)) & ~int64_t(31);
    int64_t perBufElemsCap = perBufBytesCap / kSizeofFp32;   // (NET/8)&~31 / 4 = 7424（物理槽口径，防 UB 越界）
    int64_t aAlign = res.aUbFactorAlign < 1 ? 1 : res.aUbFactorAlign;
    int64_t rUbAlignCap = perBufElemsCap / aAlign;          // 每 R 行（含 A 行数）的 elem 上界
    rUbAlignCap = FloorAlign(rUbAlignCap, kAlign);          // 落到 64 元素边界（向下）
    if (rUbAlignCap < kAlign) rUbAlignCap = kAlign;         // 至少 1 个 VF repeat 宽（64）
    if (riMax > rUbAlignCap) riMax = rUbAlignCap;           // 槽预算上界 ∩ 字节预算上界

    int64_t rUb = riMax;
    if (rUb > totalR) rUb = totalR;               // 全量装入
    res.rLoopCnt = CeilDiv(totalR, rUb);
    bool singleChunk = (res.rLoopCnt <= 1);
    // 纯 R 的 r.i → FloorAlign（向下，F2）；但 tailR + 单 chunk 时 skip（避免 FloorAlign(8,16)=0 退化）。
    //   ⚠ 当 per_buf cap 触发多 chunk（!singleChunk）时绝不 skip——必须 FloorAlign 收 rUb，
    //   否则 rUbFactorAlign=CeilAlign 会回弹超 cap，重新溢出。
    res.skipFloorAlign = (isTailR && singleChunk);
    if (!res.skipFloorAlign) {
        int64_t f = FloorAlign(rUb, kAlign);
        if (f >= 1) rUb = f;                      // 守卫：floor 后 ≥1 才采用
    }
    if (rUb < 1) rUb = 1;
    res.rUbFactor = rUb;
    res.rUbFactorAlign = CeilAlign(rUb, kAlign);
    res.rLoopCnt = CeilDiv(totalR, rUb);
    return res;
}

// Step3（R 满载回扩 A）：R 单 chunk 全装入后用剩余预算回扩 A，用 FloorAlign / FloorDiv（绝不 CeilAlign）。
//   守卫：仅当 R 已全装入（rUbFactor >= totalR，即单 chunk）才回扩；否则 skip（grep rUbFactor < axisShape[rSplit] 守卫语义）。
inline void UbSplitStep3ExpandA(UbSplitResult& res, int64_t totalA, int64_t totalR,
                                GemmaDtype dt, int64_t netBytes) {
    bool rFullyLoaded = (res.rUbFactor >= totalR);   // R 已全装入（单 chunk）
    if (!rFullyLoaded) return;                       // R 未全装入 → 不回扩 A（skip）
    int64_t dtb = DtypeBytes(dt);
    int64_t bytesPerRElem = (2 * 1 + 1) * dtb + 2 * kSizeofFp32;
    // 给定 rUb，反解 A 上界：A × rUb × bytesPerRElem + outBytes ≤ NET
    //   outBytes ≈ N_out × A × dtb，并入分母
    int64_t denom = res.rUbFactor * bytesPerRElem + kNumOut * dtb;
    int64_t aMax = denom <= 0 ? totalA : netBytes / denom;
    if (aMax > totalA) aMax = totalA;
    int64_t aExp = FloorAlign(aMax, kAlign);         // 扩 A → FloorAlign 向下（F2）
    if (aExp < res.aUbFactor) return;                // 回扩不应缩小已定 A
    if (aExp < 1) aExp = res.aUbFactor;
    res.aUbFactor = aExp;
    res.aUbFactorAlign = CeilAlign(aExp, kAlign);    // align 字段仍 CeilAlign
}

// ============================================================ Step4（joint perBuf cap，修 507035 A 维越界）
// per_buf 物理实占 = aUbFactorAlign × rUbFactorAlign × 4B；8 物理槽常驻 → 必须 slot ≤ NET/8/4 = perBufElemsCap。
//   Step2 仅按「给定 aUbFA 收 rUb」做 cap，且 rUb 有 64 元素下限 escape；Step1/Step3 的 aUbFactor
//   （atmp=8192/dtb 可达 2048；Step3 回扩 A）**不受 perBuf cap 约束** → 大 A（aTotal≥128 / 回扩）时
//   slot=aUbFA×rUbFA 远超 cap → B5/B6/B7 基址越 UB 顶 → VF 256B 块读越界 341 → 507035。
//   本步强制 joint 不变式 slot ≤ perBufElemsCap：rUbFA 已最小化（≥64）时优先收 aUbFactor（多切 A chunk，
//   kernel A-chunk 外循环天然支持），R 不再深切（避免 cache tree 16KB 触顶）。收 A 后 rLoop 不变。
inline void UbSplitStep4JointCap(UbSplitResult& res, int64_t totalA, int64_t totalR, int64_t netBytes) {
    int64_t perBufBytesCap = (netBytes / (kPhysPerBufSlots <= 0 ? 1 : kPhysPerBufSlots)) & ~int64_t(31);
    int64_t perBufElemsCap = perBufBytesCap / kSizeofFp32;     // NET/8/4 = 7424（物理槽口径）
    if (perBufElemsCap < kAlign) perBufElemsCap = kAlign;      // 守卫：至少 1 VF repeat
    int64_t rUbFA = res.rUbFactorAlign < kAlign ? kAlign : res.rUbFactorAlign;
    int64_t slot = res.aUbFactorAlign * rUbFA;
    if (slot <= perBufElemsCap) return;                        // 已满足不变式

    // 收 aUbFactor：aUbFactorAlign 上界 = FloorAlign(perBufElemsCap / rUbFA, kAlign)。
    int64_t aAlignCap = FloorAlign(perBufElemsCap / rUbFA, kAlign);
    if (aAlignCap < kAlign) aAlignCap = kAlign;                // 至少 64（rUbFA 已 ≤ cap，故 aAlignCap≥64 恒成立）
    if (res.aUbFactorAlign > aAlignCap) {
        // aUbFactor 落到 ≤ aAlignCap：取 min(原 aUbFactor, aAlignCap)，再 FloorAlign 不破坏装入容量。
        int64_t newAUb = res.aUbFactor;
        if (newAUb > aAlignCap) newAUb = aAlignCap;            // aAlignCap 已是 64 倍数，可直接作 aUbFactor
        if (newAUb < 1) newAUb = 1;
        res.aUbFactor = newAUb;
        res.aUbFactorAlign = CeilAlign(newAUb, kAlign);
        // A 收窄后 perBuf 预算释放：若 R 此前被大 aUbFA 挤成多 chunk 而实际 rTotal 可单 chunk 全装入，
        //   则在新 aUbFA 下重解 rUb 让 R 尽量满载（rUb ≤ perBufElemsCap/aUbFA），消除不必要的 R 切分 /
        //   过深 cache tree。仅放大 rUb（不缩小），且严格守 slot ≤ cap。
        int64_t rCapNow = FloorAlign(perBufElemsCap / res.aUbFactorAlign, kAlign);
        if (rCapNow < kAlign) rCapNow = kAlign;
        int64_t rWant = totalR;
        if (rWant > rCapNow) rWant = rCapNow;
        rWant = FloorAlign(rWant, kAlign);
        if (rWant < kAlign) rWant = kAlign;
        if (rWant > res.rUbFactor) {                          // 仅放大（R 满载方向）
            res.rUbFactor = rWant;
            res.rUbFactorAlign = CeilAlign(rWant, kAlign);
            res.rLoopCnt = CeilDiv(totalR, res.rUbFactor);
        }
    }
    // 收 A 后若仍越界（极端：rUbFA 单独 > cap，rTotal≤cap 时不会发生），兜底再收 rUb。
    slot = res.aUbFactorAlign * res.rUbFactorAlign;
    if (slot > perBufElemsCap) {
        int64_t aA = res.aUbFactorAlign < 1 ? 1 : res.aUbFactorAlign;
        int64_t rCap = FloorAlign(perBufElemsCap / aA, kAlign);
        if (rCap < kAlign) rCap = kAlign;
        if (res.rUbFactor > rCap) {
            res.rUbFactor = rCap;
            res.rUbFactorAlign = CeilAlign(rCap, kAlign);
            res.rLoopCnt = CeilDiv(totalR, res.rUbFactor < 1 ? 1 : res.rUbFactor);
        }
    }
}

// ============================================================ 3b. reduce 多核切分（fused-A 线性分核）
// ComputeALoopCntTotal：所有外层 A 轴（步长 2 越过 R 轴 = 不切 R 的结构保证）累乘 × aSplitChunkCnt。
struct CoreBalance {
    int64_t aLoopCntTotal;
    int64_t aSmallCoreLoopCnt;
    int64_t aBigCoreCnt;
    int64_t aBigCoreLoopCnt;
};

inline int64_t ComputeALoopCntTotal(const int64_t axisShape[], const int axisType[],
                                    int64_t axisNum, int64_t aSplitChunkCnt) {
    int64_t outerAProd = 1;
    // 步长 2 越过 R 轴：归一后 Pattern=AR，A 在偶数位（idx 0,2,...）；只数 A 轴。
    for (int64_t k = 0; k < axisNum; k += 2) {
        if (axisType[k] == AX_A) outerAProd *= axisShape[k];
    }
    return outerAProd * (aSplitChunkCnt <= 0 ? 1 : aSplitChunkCnt);
}

// ComputeCoreBalance：大小核均衡
inline CoreBalance ComputeCoreBalance(int64_t aLoopCntTotal, int64_t coreNum) {
    CoreBalance cb{};
    if (coreNum <= 0) coreNum = 1;
    cb.aLoopCntTotal     = aLoopCntTotal;
    cb.aSmallCoreLoopCnt = aLoopCntTotal / coreNum;
    cb.aBigCoreCnt       = aLoopCntTotal % coreNum;
    cb.aBigCoreLoopCnt   = cb.aSmallCoreLoopCnt + (cb.aBigCoreCnt > 0 ? 1 : 0);
    return cb;
}

// MultiCoreSplit：多核切分（Normal 模板，只切 A 轴；R 不跨核）。
//   返回大小核均衡 + 实际使用核数（idle 核早退守卫由 kernel 处理）。
//   设计 = 单一 Normal 路径，无跨核归约分流：所有切分都落在 A 轴。
struct MultiCoreSplitResult {
    int64_t splitAxisIsA;       // 恒 1：只切 A 轴（AXIS-SET={A}）
    int64_t usedCoreNum;        // 实际使用核数（= min(coreNum, aLoopCntTotal)）
    CoreBalance balance;        // 大小核均衡
};

inline MultiCoreSplitResult MultiCoreSplit(int64_t aLoopCntTotal, int64_t coreNum) {
    MultiCoreSplitResult r{};
    int64_t cn = (coreNum <= 0) ? 1 : coreNum;
    r.splitAxisIsA = 1;                            // Normal：只切 A
    r.usedCoreNum  = (aLoopCntTotal < cn) ? (aLoopCntTotal < 1 ? 1 : aLoopCntTotal) : cn;
    r.balance = ComputeCoreBalance(aLoopCntTotal, r.usedCoreNum);
    return r;
}

// ============================================================ cache tree（needs_bisection=true）
struct CacheTree {
    int64_t bisectionPos;
    int64_t bisectionTail;
    int64_t cacheCount;
    bool    fail;               // cacheCount×aUbFactorAlign×innerAProdAlign×4 > 16384 → TILING_FAIL（需缩 tile 重切）
};

inline CacheTree ComputeCacheTree(int64_t rLoopCntTotal, int64_t aUbFactorAlign,
                                  int64_t innerAProdAlign) {
    CacheTree ct{};
    int64_t rl = rLoopCntTotal < 1 ? 1 : rLoopCntTotal;
    ct.bisectionPos  = FindNearestPower2(rl);
    ct.bisectionTail = rl - ct.bisectionPos;
    ct.cacheCount    = CalLog2(ct.bisectionPos) + 1;   // 禁 ⌈log2⌉+1
    int64_t need = ct.cacheCount * aUbFactorAlign * (innerAProdAlign < 1 ? 1 : innerAProdAlign) * kSizeofFp32;
    ct.fail = (need > kCacheBufUbBytes);
    return ct;
}

// ============================================================ TilingKey 编码
// encoded = ((rank==8?1:0) * 3 + dtype) * 3 + rstate
//   维度：RANK{4,8}(2) × DTYPE{fp32,fp16,bf16}(3) × RSTATE{n,t,e}(3) = 18，empty 坍缩 isTailR。
inline int EncodeTilingKey(int64_t rank, GemmaDtype dt, RState rs) {
    int rankIdx = (rank == 8) ? 1 : 0;
    int dtIdx   = static_cast<int>(dt);
    int rsIdx   = static_cast<int>(rs);
    return (rankIdx * 3 + dtIdx) * 3 + rsIdx;
}

// 选 RState：空 Tensor → kEmpty（坍缩，isTailR 不读）；否则按 isTailR 选 n/t。
inline RState PickRState(bool isEmptyTensor, bool isTailR) {
    if (isEmptyTensor) return RState::kEmpty;
    return isTailR ? RState::kTailR : RState::kNormal;
}

// RANK 模板分档选择：rank ≤ 4 → 档 4；否则档 8（broadcast §6 模板分档）。
inline int64_t PickRankBucket(int64_t rank) { return (rank <= 4) ? 4 : 8; }

// ============================================================ per-input strides 预计算（broadcast §5）
// 沿坐标系 F 逐轴算行主序 stride；广播轴 stride=0。
//   gamma：前缀维[0,m) stride=0，norm 维[m,D) 实 stride。
//   rstd ：前缀维[0,m) 实 stride，norm 维[m,D) stride=0。
inline void PrecomputeStrides(const int64_t shapeF[], int64_t rank, int64_t m,
                              int64_t xStride[], int64_t gammaStride[],
                              int64_t rstdStride[], int64_t yStride[]) {
    // x / y 满存行主序 stride
    int64_t acc = 1;
    for (int64_t i = rank - 1; i >= 0; --i) {
        xStride[i] = acc;
        yStride[i] = acc;
        acc *= shapeF[i];
    }
    // gamma：仅 norm 维 [m,D) 满存，前缀维 stride=0
    int64_t gacc = 1;
    for (int64_t i = rank - 1; i >= 0; --i) {
        if (i >= m) { gammaStride[i] = gacc; gacc *= shapeF[i]; }
        else        { gammaStride[i] = 0; }
    }
    // rstd：仅前缀维 [0,m) 满存，norm 维 stride=0
    int64_t racc = 1;
    for (int64_t i = rank - 1; i >= 0; --i) {
        if (i < m) { rstdStride[i] = racc; racc *= shapeF[i]; }
        else       { rstdStride[i] = 0; }
    }
}

// ============================================================ broadcast 标准 Tiling 自由函数（B5 / H1）
// 这 5 个函数是 broadcast 范式 Tiling 三件套必备（PadAndSqueeze / CheckBroadcastShape /
//   FindSplitAxis / MultiCoreSplit / PrecomputeInputStrides）。本算子在 reduce 4 步归一化之上叠加
//   broadcast 半边：gamma 沿前缀维广播、rstd 沿 norm 维广播，两输入 stride 预计算入 TilingData。

// PadAndSqueeze：压缩 size-1 轴（删除 shape==1 的轴），原地写回并返回压缩后轴数。
//   广播兼容预处理：size-1 轴对 stride/广播判定无贡献，去除以降坐标系 rank、削 NDDMA 维数冗余。
inline int64_t PadAndSqueeze(int64_t shape[], int64_t rank) {
    int64_t w = 0;
    for (int64_t i = 0; i < rank; ++i) {
        if (shape[i] != 1) {
            shape[w] = shape[i];
            ++w;
        }
    }
    if (w == 0) {            // 全 size-1（标量退化）→ 保留单轴 [1]，避免 0 轴
        shape[0] = 1;
        w = 1;
    }
    return w;
}

// CheckBroadcastShape：gamma vs x 广播兼容校验（trap-031）。
//   规则：gamma 是 x 的「尾部对齐」子形状（gamma 覆盖 x 的末 gammaRank 维 = norm 维），
//   每个对齐维要么相等、要么 gamma 维 = 1（可广播）。前缀维（A 维）gamma 不存在 → 沿 A 广播。
//   返回 true = 兼容；false = 非法形状（host 应 return TILING_FAIL）。
inline bool CheckBroadcastShape(const int64_t xShape[], int64_t xRank,
                                const int64_t gammaShape[], int64_t gammaRank) {
    if (gammaRank > xRank) {
        return false;                                // gamma 维数不得超过 x（尾部对齐前提）
    }
    int64_t m = xRank - gammaRank;                   // 前缀维数（A）
    for (int64_t g = 0; g < gammaRank; ++g) {
        int64_t xi = m + g;                          // x 中与 gamma[g] 尾部对齐的轴
        int64_t xd = (xShape[xi] < 1) ? 1 : xShape[xi];
        int64_t gd = (gammaShape[g] < 1) ? 1 : gammaShape[g];
        if (gd != xd && gd != 1) {
            return false;                            // 既不相等也不可广播 → 非法
        }
    }
    return true;
}

// FindSplitAxis：在「只切 A」约束下选多核切轴，并用对齐安全上限 perBufElemsSafe 反解单 tile 上界。
//   ⚠ 第二参必须用对齐后的 perBufElemsSafe（= FloorAlign(per_buf_elems, 64)），禁用未对齐的
//     per_buf_elems(_dyn|_raw)（trap-021：fp32 VF LoadAlign 末段 256B 块读越界 → errcode 341）。
//   返回选中的切轴下标（本算子 AXIS-SET={A}，恒选首个 A 轴；找不到 A 轴返回 -1）。
struct SplitAxisResult {
    int64_t axis;            // 选中的切轴下标（A 轴）
    int64_t maxTileElems;    // 单 tile 元素上界（受 perBufElemsSafe 约束）
};
inline SplitAxisResult FindSplitAxis(const int axisType[], int64_t axisNum,
                                     int64_t perBufElemsSafe) {
    SplitAxisResult r{ -1, perBufElemsSafe };
    for (int64_t i = 0; i < axisNum; ++i) {
        if (axisType[i] == AX_A) {                   // 只切 A 轴（AXIS-SET={A}）
            r.axis = i;
            break;
        }
    }
    // 单 tile 元素上界直接取 256B 安全对齐口径（绝不用未对齐 per_buf_elems）。
    r.maxTileElems = (perBufElemsSafe < kVfOneRepeatElems) ? kVfOneRepeatElems : perBufElemsSafe;
    return r;
}

// PrecomputeInputStrides：逐输入 stride 预计算填 input_strides / output_strides（broadcast §5 / H4 / B6）。
//   input_strides[0]=x（满存）/ input_strides[1]=gamma（前缀维=0，norm 维实 stride）；
//   output_strides[0]=y（满存）/ output_strides[1]=rstd（前缀维实 stride，norm 维=0）。
//   kernel 主循环直读，禁重算。inStride/outStride 为 [slot][axis] 二维（行主序 stride）。
inline void PrecomputeInputStrides(const int64_t shapeF[], int64_t rank, int64_t m,
                                   int64_t inStride[][8], int64_t outStride[][8]) {
    int64_t xS[8] = {0}, gammaS[8] = {0}, rstdS[8] = {0}, yS[8] = {0};
    PrecomputeStrides(shapeF, rank, m, xS, gammaS, rstdS, yS);
    for (int64_t a = 0; a < rank; ++a) {
        inStride[0][a]  = xS[a];        // x
        inStride[1][a]  = gammaS[a];    // gamma
        outStride[0][a] = yS[a];        // y
        outStride[1][a] = rstdS[a];     // rstd
    }
}

// ============================================================ 地址计算函数（broadcast §4）
// FlatToEffectiveCoord：扁平索引 → 坐标系 F 的逐轴坐标。
inline void FlatToEffectiveCoord(int64_t flat, const int64_t shapeF[], int64_t rank,
                                 int64_t coordOut[]) {
    for (int64_t i = rank - 1; i >= 0; --i) {
        int64_t d = shapeF[i] <= 0 ? 1 : shapeF[i];
        coordOut[i] = flat % d;
        flat /= d;
    }
}
// CalcInputOffset：坐标 · stride（广播轴 stride=0 自动折叠）。
inline int64_t CalcInputOffset(const int64_t coord[], const int64_t stride[], int64_t rank) {
    int64_t off = 0;
    for (int64_t i = 0; i < rank; ++i) off += coord[i] * stride[i];
    return off;
}
// CalcTransfer：单 tile 搬运的 src/dst 偏移对（基于 flat tile 起点）。
struct TransferOffset { int64_t srcOff; int64_t dstOff; };
inline TransferOffset CalcTransfer(int64_t tileFlatStart, const int64_t shapeF[], int64_t rank,
                                   const int64_t srcStride[], const int64_t dstStride[]) {
    int64_t coord[kMaxRank];
    FlatToEffectiveCoord(tileFlatStart, shapeF, rank, coord);
    TransferOffset t{};
    t.srcOff = CalcInputOffset(coord, srcStride, rank);
    t.dstOff = CalcInputOffset(coord, dstStride, rank);
    return t;
}

// ============================================================ per_buf cap（broadcast §3.4 + cache cap）
// broadcast per_buf cap：(NET / P_pool) & ~31，再 / sizeof(fp32) → 元素 cap，FloorAlign 到 64（向下）。
inline int64_t PerBufElemsCap(int64_t netBytes, int64_t poolSlots) {
    int64_t perBufBytes = (netBytes / (poolSlots <= 0 ? 1 : poolSlots)) & ~int64_t(31);
    int64_t elems = perBufBytes / kSizeofFp32;
    int64_t capped = CapFloorAlign(elems, kAlign);   // 64 元素 floor（向下）
    return capped < kAlign ? elems : capped;          // 极小时退化保留原值（不强制 64）
}

// cache cap（aUb 上界）：cap = cap_bytes / (cacheCount × dtypeB × innerAProdAlign)。
inline int64_t CacheCapAUb(int64_t capBytes, int64_t cacheCount, int64_t dtypeB,
                           int64_t innerAProdAlign) {
    int64_t denom = (cacheCount < 1 ? 1 : cacheCount) * (dtypeB < 1 ? 1 : dtypeB)
                  * (innerAProdAlign < 1 ? 1 : innerAProdAlign);
    return denom <= 0 ? capBytes : capBytes / denom;
}

// ============================================================ 顶层 tiling 入口（被 op_host 复用）
// 输入：x_shape（rank 个），gamma_rank（→ m = rank - gamma_rank），dtype，eps，env。
// 输出：填好的 RANK 模板 POD（按 PickRankBucket 选 <4>/<8>）+ TilingKey encoded。
// 返回 tilingFail=true = TILING_FAIL（cache tree 超阈，需缩 tile 重切；设计无 group 兜底）。
struct TilingComputeOut {
    int     encodedKey;
    int64_t rankBucket;
    int     schMode;            // 0 TPL_SCH_MODE_0(RANK≤4) / 1 TPL_SCH_MODE_2(RANK≥5)
    RState  rState;
    // 关键数值（供 UT 断言 / op_host 写 POD）
    int64_t aTotal, rTotal, mPrefix;
    int64_t aUbFactor, aUbFactorAlign, rUbFactor, rUbFactorAlign, rLoopCnt;
    int64_t innerAProdAlign;
    CacheTree cache;
    CoreBalance balance;
    bool    isEmptyTensor;
    bool    isTailR;
    bool    tilingFail;
};

inline TilingComputeOut ComputeTiling(const int64_t xShape[], int64_t rank, int64_t gammaRank,
                                      GemmaDtype dt, float eps, const GemmaTilingEnv& env) {
    TilingComputeOut out{};
    out.mPrefix   = rank - gammaRank;             // m = x.dims() - gamma.dims()（ASSUMPTION-1: m≥1）
    out.rankBucket = PickRankBucket(rank);
    out.schMode    = (out.rankBucket >= 8) ? kSchModeRank8 : kSchModeRank4;

    // 空 Tensor 判定（任一维=0）
    int64_t totalElems = 1;
    bool empty = false;
    for (int64_t i = 0; i < rank; ++i) {
        if (xShape[i] == 0) empty = true;
        totalElems *= (xShape[i] <= 0 ? 0 : xShape[i]);
    }
    out.isEmptyTensor = empty || (totalElems == 0);

    // aTotal / rTotal
    int64_t aTotal = 1, rTotal = 1;
    for (int64_t i = 0; i < out.mPrefix; ++i)  aTotal *= (xShape[i] < 1 ? 1 : xShape[i]);
    for (int64_t i = out.mPrefix; i < rank; ++i) rTotal *= (xShape[i] < 1 ? 1 : xShape[i]);
    out.aTotal = aTotal;
    out.rTotal = rTotal;

    // 4 步归一化（构造 [A=aTotal, R=rTotal]，验证 Pattern=AR）
    int64_t axisShape[kMaxRank + 2];
    int     axisType[kMaxRank + 2];
    int64_t N = 0;
    for (int64_t i = 0; i < rank; ++i) {
        axisShape[N] = (xShape[i] < 1 ? 1 : xShape[i]);
        axisType[N]  = (i < out.mPrefix) ? AX_A : AX_R;
        ++N;
    }
    int64_t axisNum = NormalizeAxes(axisShape, axisType, N);
    out.isTailR = ComputeIsTailR(axisNum);

    // 空 Tensor 短路：rState=kEmpty（isTailR 坍缩不读），UB split 跳过
    if (out.isEmptyTensor) {
        out.rState = RState::kEmpty;
        out.encodedKey = EncodeTilingKey(out.rankBucket, dt, out.rState);
        return out;                               // 短路返回，kernel 不计算
    }

    int64_t netBytes = env.ubTotalBytes - kCacheBufUbBytes;   // NET

    // UB split 3-step + Step4 joint perBuf cap（修 507035：强制 slot=aUbFA×rUbFA ≤ NET/8/4）
    UbSplitResult ub = UbSplitStep2R(aTotal, rTotal, env.coreNum, dt, netBytes);
    UbSplitStep3ExpandA(ub, aTotal, rTotal, dt, netBytes);
    UbSplitStep4JointCap(ub, aTotal, rTotal, netBytes);   // A 维/回扩后 joint cap，防 UB 越界 341
    out.aUbFactor = ub.aUbFactor;
    out.aUbFactorAlign = ub.aUbFactorAlign;
    out.rUbFactor = ub.rUbFactor;
    out.rUbFactorAlign = ub.rUbFactorAlign;
    out.rLoopCnt = ub.rLoopCnt;
    out.innerAProdAlign = 1;                       // 单 A bundle 归一后 innerAProdAlign=1

    // cache tree
    int64_t rLoopCntTotal = ub.rLoopCnt;
    out.cache = ComputeCacheTree(rLoopCntTotal, out.aUbFactorAlign, out.innerAProdAlign);
    out.tilingFail = out.cache.fail;

    // 多核切分（fused-A 线性分核，Normal 模板只切 A；R 不跨核）
    int64_t aSplitChunkCnt = CeilDiv(aTotal, ub.aUbFactor < 1 ? 1 : ub.aUbFactor);
    int64_t aLoopCntTotal = ComputeALoopCntTotal(axisShape, axisType, axisNum, aSplitChunkCnt);
    MultiCoreSplitResult mc = MultiCoreSplit(aLoopCntTotal, env.coreNum);
    out.balance = mc.balance;

    // RState + TilingKey
    out.rState = PickRState(false, out.isTailR);
    out.encodedKey = EncodeTilingKey(out.rankBucket, dt, out.rState);
    return out;
}

}  // namespace gemma_tiling

#endif  // GEMMA_RMS_NORM_CUST_TILING_FUNC_H
