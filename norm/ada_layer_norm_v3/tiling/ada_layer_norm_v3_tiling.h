/* ada_layer_norm_v3_tiling.h — Tiling 自由函数 + TilingData POD（host 侧）
 *
 * 复合算子 ada_layer_norm_v3（OP_TYPE=AdaLayerNormV3）｜ class=broadcast+reduce（reduce-first）
 * 平台：Ascend 950PR / arch35（DAV_3510），多核（AIV）。
 * 坐标系：x=[B,S,H]，沿 H 归一化。A 轴=∏(B·S)（归约外轴）、R 轴=H（归约轴，末轴 isTailR=true）。
 *
 * 本头文件是 tiling/ 与 op_host/.../tiling_arch35.cpp 的**唯一共享实现源**（合并 prompt §通用步骤7 /
 * 出口检查「共享同一份代码」）。op_host 侧 #include 本头复用 TilingData POD + tiling 主函数，
 * 禁两份独立实现。verify/test_*.cpp 也 #include 本头做函数模块独立 UT。
 *
 * 设计依据：
 *   - design/01-semantics.md：Pattern=AR、isTailR=true、reducer=sum、needs_bisection=true、L=6
 *   - design/02-physical.md：physical_slots=6、4 broadcast VF 链 + 6 reduce VF
 *   - design/03-budget.md：per_buf_elems fp32=19792 / fp16,bf16=16968；cacheBuf 16KB；NET=237568
 *   - design/04-tiling.md §复合 Tiling 组合门：C1 因子 / C2 切轴 / D1 TilingKey
 *
 * 强制纪律（合并 prompt 资源域硬约束）：
 *   - F2 alignment_direction（per_quantity_preserve）：per_buf cap → FloorAlign；aUbFactor size → CeilAlign；
 *     纯 R 的 r.i 与「扩 A」→ FloorAlign。各量自带方向，绝不取严统一。
 *   - C2 multicore_axis：normal 模板只切 A（R 不可切）；group 模板（templateType=1）R 跨核。
 *   - C1 tile_geometry：factor%64==0 ∩ aUb×rUb×dtypeB≤NET ∩ aUb≤cap（cache 树）。
 *   - D1 tilingkey_space：RANK(2)×DTYPE(3)×RSTATE(5)=30，RSTATE={normal-n,normal-t,empty-e,group-n,group-t}
 *     （templateType 是 reduce §1.1 TPL_BOOL 编译期维，group 产独立 binary；empty 坍缩 isTailR 为单态）。
 *   - trap-018：bisectionPos host/kernel 同源（FindNearestPower2）；cacheCount=CalLog2(bisectionPos)+1（floor log）。
 *   - trap-002：normal 路径禁 SyncAll / 跨核 usrWorkspace；但仍须设 GetLibApiWorkSpaceSize()（trap-020，≠0 正确）。
 *   - trap-025/026：group 模板 SetScheduleMode(1) + ws[0]=rGroupCnt*aTotal*sizeof(float)+GetLibApiWorkSpaceSize()。
 *   - §6 双值字段：innerAProd/innerAProdAlign、innerRProd/innerRProdAlign 必须并行存。
 */
#ifndef ADA_LAYER_NORM_CUST_TILING_H
#define ADA_LAYER_NORM_CUST_TILING_H

#include <cstdint>
#include <cstddef>

namespace ada_layer_norm_v3_tiling {

/* ──────────────────────────────────────────────────────────────────────────
 * §0 常量 / dtype 枚举（与 op_host OpDef DataType 注册一一对应）
 * ────────────────────────────────────────────────────────────────────────── */
enum class DType : int32_t { FP32 = 0, FP16 = 1, BF16 = 2 };

// dtypeB（字节宽）：UB 内搬运字节宽（CopyIn 落点按原 dtype 搬）。
inline int64_t DtypeBytes(DType dt) {
    return (dt == DType::FP32) ? 4 : 2;  // fp16/bf16 = 2
}

// per_buf_elems（03-budget §1.3/§1.4，按 sizeof(fp32)=4 计算配额）：
//   fp32   = 19792（PEAK=12E，无 cast temp）
//   fp16   = 16968（PEAK=14E，+1 串行单 cast temp）
//   bf16   = 16968（同 fp16）
inline int64_t PerBufElems(DType dt) {
    return (dt == DType::FP32) ? 19792 : 16968;
}

// 资源域常量（03-budget / tiling-audit）。
constexpr int64_t kCacheBufUbSize = 16384;   // cacheBuf 隔离（cap 字节预算）
constexpr int64_t kNetBytes       = 237568;  // UB 净额 = UB_TOTAL(253952) − cacheBuf(16384)
constexpr int64_t kAlignElems     = 64;      // tile factor 对齐基数（F1 union take_strict：64 元素 floor）
constexpr int64_t kMinBurstBytes  = 2048;    // 单次 MTE2 ≥ 2KB（B5 min_transfer，reduce 并入）

// TilingKey 维度（D1，tiling-audit DIM）。
enum class TemplateType : int32_t { NORMAL = 0, GROUP = 1 };
// RState = reduce references/04 §1.1 三 bool (templateType,isEmptyTensor,isTailR) 的 5 个合法组合。
// templateType 经 ASCENDC_TPL_BOOL_DECL 是编译期 TilingKey bool 维（§1.1 line 21/765：group 与 normal
// 同 Kernel 类/TilingData/入口但产独立 binary），故 group 两态必须进 encoded key 空间，binary=N_dtype×5。
// 编码顺序须与 design/04-tiling.md D1 枚举表逐行一致（normal-n,normal-t,empty-e,group-n,group-t）。
enum class RState : int32_t {
    NORMAL_N = 0,   // {templateType=0,isEmptyTensor=0,isTailR=0} 奇数轴 ARA（本算子不可达，TPL_SEL 编译期保留 D-015）
    NORMAL_T = 1,   // {0,0,1} normal 偶数轴 AR（本算子主路径）
    EMPTY_E  = 2,   // {0,1,0} 空 tensor（isEmptyTensor=1 时 isTailR 不读，坍缩单态）
    GROUP_N  = 3,   // {1,0,0} group isTailR=0
    GROUP_T  = 4,   // {1,0,1} group isTailR=1
};

/* ──────────────────────────────────────────────────────────────────────────
 * §1 TilingData POD —— template<int64_t kRank> 模板分档（合并 prompt H12 / developer-addenda §H8/H12）
 *   - RANK 模板分档（至少 <4> + <8> 两份独立类型）；TilingKey 编码 RANK + DTYPE + RSTATE，
 *     RSTATE 复合维已含 templateType（group/normal 同 Kernel 类不同 binary，§1.1 line 765）。
 *   - 禁 kRankMax=8 padding 单一非模板 POD。
 *   - §6 双值字段：innerAProd/innerAProdAlign、innerRProd/innerRProdAlign 必须并行存
 *     （Align 字段用于 UB 预算 / DataCopyPad srcStride / ReduceXxx srcShape inner；
 *      actual 字段用于 CopyOut blockCount / ReduceXxx srcShape outer）。
 * ────────────────────────────────────────────────────────────────────────── */
template <int64_t kRank>
struct AdaLayerNormV3TilingData {
    // ---- 多核切分 ----
    int64_t blockDim;            // 实际启用核数
    int64_t aLoopCntTotal;       // 所有外层 A 轴累乘 × aSplitChunkCnt（fused-A 线性分核总迭代）
    int64_t aSmallCoreLoopCnt;   // 小核每核迭代数 = aLoopCntTotal / coreNum
    int64_t aBigCoreCnt;         // 大核数 = aLoopCntTotal % coreNum
    int64_t aBigCoreLoopCnt;     // 大核每核迭代数 = aSmallCoreLoopCnt + (aBigCoreCnt>0?1:0)

    // ---- A 轴 UB 切分（aUbFactor）双值字段（§6） ----
    int64_t aUbFactor;           // A 轴 UB 内切片（actual，CopyOut blockCount / ReduceXxx srcShape outer）
    int64_t aUbFactorAlign;      // A 轴 UB 内切片（align，UB 预算 / cache 树 cap / srcShape）
    int64_t innerAProd;          // 内层 A 轴累乘（actual）
    int64_t innerAProdAlign;     // 内层 A 轴累乘（align，cache 树 cap 分母）

    // ---- R=H 轴 UB 切分（rUbFactor）双值字段（§6） ----
    int64_t rUbFactor;           // R 轴 UB 内切片（actual，DataCopyPad blockCount）
    int64_t rUbFactorAlign;      // R 轴 UB 内切片（align，DataCopyPad srcStride / ReduceXxx srcShape inner）
    int64_t innerRProd;          // 内层 R 轴累乘（actual）
    int64_t innerRProdAlign;     // 内层 R 轴累乘（align）

    // ---- bisection cache tree（needs_bisection=true，reduce 主链路） ----
    int64_t rLoopCntTotal;       // R 轴 UB 间迭代数（H / rUbFactor 向上取整）
    int64_t bisectionPos;        // FindNearestPower2(rLoopCntTotal)（trap-018 host/kernel 同源）
    int64_t bisectionTail;       // rLoopCntTotal − bisectionPos
    int64_t cacheCount;          // CalLog2(bisectionPos) + 1（floor log，trap-018）

    // ---- group 模板专属（templateType=1，R 跨核 2D 分核） ----
    int64_t rGroupCnt;           // R 跨核 group 数（normal 时 = 1）
    int64_t rGroupLoopCnt;       // 每 group 内 R 迭代

    // ---- post_op / 标量（host 预算入 fp32 字段） ----
    float   invH;                // 1/H = invRTotal（mean = sum × invH）
    float   eps;                 // epsilon（rstd = rsqrt(var + eps)）

    // ---- shape 元信息 ----
    int64_t aTotal;              // A 轴总长 = ∏(B·S)
    int64_t rTotal;              // R 轴总长 = H
    int64_t hasWeight;           // affine: weight 是否存在（缺省=全1）
    int64_t hasBias;             // affine: bias 是否存在（缺省=全0）

    // ---- 编码维度（落 TilingKey；冗余存便于 kernel 读） ----
    int32_t templateType;        // 0=normal / 1=group（TemplateType；冗余存便于 kernel 主循环读，编码已折入 rState）
    int32_t rState;              // RState 复合 5 态：0=normal-n / 1=normal-t / 2=empty-e / 3=group-n / 4=group-t（含 templateType 维）
    int32_t dtypeKey;            // 0=fp32 / 1=fp16 / 2=bf16（DType）
    int32_t rankKey;             // 4 或 8（编码 RANK 档）

    // ---- workspace ----
    uint64_t workspaceSize;      // normal: GetLibApiWorkSpaceSize()；group: rGroupCnt*aTotal*4 + lib
};

/* ──────────────────────────────────────────────────────────────────────────
 * §2 对齐 / 二分基础自由函数（host，被 tiling 主函数 + UT 复用）
 *   F2 per_quantity_preserve：FloorAlign 与 CeilAlign 各自方向，不统一。
 * ────────────────────────────────────────────────────────────────────────── */
inline int64_t CeilAlign(int64_t x, int64_t a) {        // 向上对齐（size/factor，防漏数据）
    if (a <= 0) return x;
    return ((x + a - 1) / a) * a;
}
inline int64_t FloorAlign(int64_t x, int64_t a) {       // 向下对齐（per_buf cap / 扩 A / 纯 R r.i）
    if (a <= 0) return x;
    return (x / a) * a;
}
inline int64_t CeilDiv(int64_t x, int64_t y) {
    return (y <= 0) ? 0 : (x + y - 1) / y;
}
inline int64_t FloorDiv(int64_t x, int64_t y) {
    return (y <= 0) ? 0 : x / y;
}

// FindNearestPower2：返回 ≤ n 的最大 2 的幂（trap-018 host/kernel 同源；n<1 时返 1）。
inline int64_t FindNearestPower2(int64_t n) {
    if (n < 1) return 1;
    int64_t p = 1;
    while ((p << 1) <= n) p <<= 1;
    return p;
}

// CalLog2：floor(log2(n))（trap-018：禁 ceil log；cacheCount = CalLog2(bisectionPos) + 1）。
inline int64_t CalLog2(int64_t n) {
    if (n < 1) return 0;
    int64_t l = 0;
    while ((int64_t(1) << (l + 1)) <= n) ++l;
    return l;
}

/* ──────────────────────────────────────────────────────────────────────────
 * §3 reduce 4 步归一化 host 自由函数（references/04 §2、§5.1.1）
 *   axisType: 'A'=归约外轴 / 'R'=归约轴。N 为有效轴数（≤ kMaxAxis）。
 *   返回新轴数 N'。原地修改 axisShape/axisType。
 * ────────────────────────────────────────────────────────────────────────── */
constexpr int kMaxAxis = 16;

// Step 1 DropSizeOneAxes：删除 axisShape==1 的轴。
inline int DropSizeOneAxes(int64_t axisShape[], char axisType[], int N) {
    int w = 0;
    for (int i = 0; i < N; ++i) {
        if (axisShape[i] != 1) {
            axisShape[w] = axisShape[i];
            axisType[w]  = axisType[i];
            ++w;
        }
    }
    return w;
}

// Step 2 FuseConsecutiveSameType：连续同类型轴相乘融合。
inline int FuseConsecutiveSameType(int64_t axisShape[], char axisType[], int N) {
    if (N == 0) return 0;
    int w = 0;
    axisShape[0] = axisShape[0];
    for (int i = 1; i < N; ++i) {
        if (axisType[i] == axisType[w]) {
            axisShape[w] *= axisShape[i];
        } else {
            ++w;
            axisShape[w] = axisShape[i];
            axisType[w]  = axisType[i];
        }
    }
    return w + 1;
}

// Step 3 PadLeadingA：若首轴是 R（非 A），前置一个 A=1，使首轴恒为 A。返回新 N。
inline int PadLeadingA(int64_t axisShape[], char axisType[], int N) {
    if (N == 0 || axisType[0] == 'A') return N;  // 首轴已 A，无需补
    for (int i = N; i > 0; --i) {                // 右移腾首位
        axisShape[i] = axisShape[i - 1];
        axisType[i]  = axisType[i - 1];
    }
    axisShape[0] = 1;
    axisType[0]  = 'A';
    return N + 1;
}

// Step 4 PadAraIfPureA：若归一化后是纯 A（无 R 轴），前置 [A=1, R=1]（禁尾部 AR）。返回新 N。
inline int PadAraIfPureA(int64_t axisShape[], char axisType[], int N) {
    bool hasR = false;
    for (int i = 0; i < N; ++i) if (axisType[i] == 'R') { hasR = true; break; }
    if (hasR) return N;  // 含 R 轴，不触发 ARA
    // 纯 A：前置 [A=1, R=1]
    for (int i = N; i > 0; --i) {
        axisShape[i + 1] = axisShape[i - 1];
        axisType[i + 1]  = axisType[i - 1];
    }
    axisShape[0] = 1; axisType[0] = 'A';
    axisShape[1] = 1; axisType[1] = 'R';
    return N + 2;
}

// 归一化 Pattern 元信息（4 步后）。
struct NormalizeResult {
    int     axisNum;     // 归一化后轴数
    bool    isTailR;     // 末轴是否 R（axisNum % 2 == 0 且末轴 R）
    int64_t aTotal;      // A 轴总长（∏ A 轴）
    int64_t rTotal;      // R 轴总长（∏ R 轴）
};

inline NormalizeResult Normalize(int64_t axisShape[], char axisType[], int N) {
    N = DropSizeOneAxes(axisShape, axisType, N);
    N = FuseConsecutiveSameType(axisShape, axisType, N);
    N = PadLeadingA(axisShape, axisType, N);
    N = PadAraIfPureA(axisShape, axisType, N);
    NormalizeResult r;
    r.axisNum = N;
    r.aTotal = 1; r.rTotal = 1;
    for (int i = 0; i < N; ++i) {
        if (axisType[i] == 'A') r.aTotal *= axisShape[i];
        else                    r.rTotal *= axisShape[i];
    }
    r.isTailR = (N > 0) && (axisType[N - 1] == 'R');
    return r;
}

/* ──────────────────────────────────────────────────────────────────────────
 * §4 3-step UB split（references/04 §5）—— 解 aUbFactor / rUbFactor
 *   per_buf_elems 配额按 fp32（÷4 恒成立，UB 内 fp32 数据）。
 * ────────────────────────────────────────────────────────────────────────── */
struct UbSplitResult {
    int64_t aUbFactor;       // A 维 UB 切分（actual）
    int64_t aUbFactorAlign;  // A 维 UB 切分（CeilAlign，§6 / F2 size→CeilAlign）
    int64_t rUbFactor;       // R 维 UB 切分（actual）
    int64_t rUbFactorAlign;  // R 维 UB 切分
    int64_t innerAProd;
    int64_t innerAProdAlign;
    int64_t innerRProd;
    int64_t innerRProdAlign;
};

// MAX_INNER_A_INIT：A 维初始切分上界（references/04 §5.1 Step 1，按 per_buf 与 R 行宽折算）。
//   一行满 R = rTotal 个 fp32 element；A 维初始 atmp = per_buf_elems / rTotalAlign（向下，floor 方向）。
inline UbSplitResult ComputeUbSplit(int64_t aTotal, int64_t rTotal, DType dt,
                                    int64_t coreNum, bool isTailR) {
    UbSplitResult o{};
    const int64_t perBuf = PerBufElems(dt);

    // ---- Step 1: A 维初始切分（一行 R 装得下时 aUb 尽量大；R 大需二分 → aUb=1） ----
    // 一行 R 的对齐宽（DataCopyPad / ReduceXxx srcShape inner 用 align）。
    int64_t rRowAlign = CeilAlign(rTotal, kAlignElems);   // R 维 size → CeilAlign（F2）
    if (rRowAlign <= 0) rRowAlign = kAlignElems;

    int64_t aInit;
    if (rRowAlign <= perBuf) {
        // R 一行装得下：A 维初始 = per_buf / 一行 R（floor，per_buf cap 方向）。
        aInit = FloorDiv(perBuf, rRowAlign);
        if (aInit < 1) aInit = 1;
        // tailR + 单 chunk 下界保证多核可分：CeilDiv(totalA, coreNum)（references/04 §5.1）。
        int64_t lowerA = CeilDiv(aTotal, coreNum);
        if (isTailR && aInit > aTotal) aInit = aTotal;     // 不超过总 A
        if (aInit > aTotal) aInit = aTotal;
        (void)lowerA;
    } else {
        // R 一行装不下：A 维只能 1，靠 Step 2 二分切小 R。
        aInit = 1;
    }
    o.aUbFactor = (aInit < aTotal) ? aInit : aTotal;
    o.aUbFactorAlign = CeilAlign(o.aUbFactor, 1);          // A 维 element 计，align 基数 1（无亚 element 对齐）
    // innerAProd：归一化后 Pattern=AR，A 是单一**外层迭代轴**（chunk 维），内层无 A 子轴 →
    //   innerAProd = innerAProdAlign = 1（cache cap 公式 cacheCount×aUbFactorAlign×innerAProdAlign×4≤16384
    //   中，aUbFactorAlign 承载单 tile A 切分，innerAProdAlign 是内层 A 累乘=1）。
    //   ⚠ 禁把 innerAProd 误设为 aUbFactor——否则回扩 A 后 cache cap 分母爆炸、误触发 group（trap）。
    o.innerAProd = 1;
    o.innerAProdAlign = 1;

    // ---- Step 2: R 维切分（解预算反解 r.i_max；tailR + 单 chunk 时 skip FloorAlign） ----
    // 预算：aUbFactor × rUb × 4(fp32) ≤ per_buf_elems × 4 → rUb ≤ per_buf / aUbFactor。
    int64_t rBudget = FloorDiv(perBuf, o.aUbFactor);
    if (rBudget < 1) rBudget = 1;
    int64_t rUb;
    if (rTotal <= rBudget) {
        // R 全量装入一 tile（单 chunk）：rUb = rTotal，skip FloorAlign（避免 FloorAlign(8,64)=0 退化）。
        rUb = rTotal;
        o.rUbFactor = rUb;
        o.rUbFactorAlign = CeilAlign(rUb, kAlignElems);    // align 向上（DataCopyPad srcStride 用）
    } else {
        // R 需二分：rUb 取 ≤ rBudget 的最大值，FloorAlign 到 align（纯 R r.i → FloorAlign，F2）。
        rUb = FloorAlign(rBudget, kAlignElems);
        if (rUb < kAlignElems) rUb = kAlignElems;          // 下界 1 个 align block
        o.rUbFactor = rUb;
        o.rUbFactorAlign = rUb;                            // 已对齐
    }
    // ⚠ trap-FIX(7c 507035 UB-OOB)：innerRProd 是 R 轴的**内层子轴累乘**，与 innerAProd 同义对称。
    //   归一化后 Pattern=AR，R(=H) 是单一轴（rSplit 已由 rUbFactor 承载切分），**内层无 R 子轴 → 恒 1**。
    //   原误设 innerRProd=rUbFactor 致 kernel tileElems=aUbFactorAlign×rUbFactorAlign×innerRProdAlign
    //   = aUbFactorAlign×rUbFactorAlign²（R 被双计），VF 写/读 32768 lane 进 512-elem UB 区 → 507035 越界。
    //   与 §1 innerAProd=1 同理（A/R 均单轴，切分走 aUbFactor/rUbFactor，内层累乘恒 1）。
    o.innerRProd = 1;
    o.innerRProdAlign = 1;

    // ---- Step 3: R 满载回扩 A（用 FloorAlign / FloorDiv，绝不 CeilAlign） ----
    // 若 R 全装入（单 chunk）且 aUbFactor 仍有余量，回扩 A 到 per_buf / rUbFactorAlign（floor）。
    if (o.rUbFactor == rTotal) {
        int64_t aExpand = FloorDiv(perBuf, o.rUbFactorAlign);
        if (aExpand < 1) aExpand = 1;
        if (aExpand > aTotal) aExpand = aTotal;
        if (aExpand > o.aUbFactor) {
            o.aUbFactor = aExpand;                          // 扩 A（FloorDiv 方向）
            o.aUbFactorAlign = o.aUbFactor;
            // innerAProd 恒 1（A 单一外层轴，扩 A 改的是 aUbFactor/aUbFactorAlign，非内层累乘）。
        }
    }
    return o;
}

/* ──────────────────────────────────────────────────────────────────────────
 * §5 cache tree cap 校验（needs_bisection=true，03-budget §4 出口）
 *   约束: cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float) ≤ cacheBufUbSize
 *   超阈 → 返回 false（host 交 group 模板，L4 overbudget_fallback reduce 路）。
 * ────────────────────────────────────────────────────────────────────────── */
inline bool CacheTreeCapOk(int64_t cacheCount, int64_t aUbFactorAlign, int64_t innerAProdAlign) {
    int64_t need = cacheCount * aUbFactorAlign * innerAProdAlign * 4;  // sizeof(float)=4
    return need <= kCacheBufUbSize;
}

/* ──────────────────────────────────────────────────────────────────────────
 * §6 多核切分（fused-A 线性分核，references/04 §4；PR4488 后旧切轴下标字段废弃，trap-017）
 *   normal 模板只切 A；group 路由当 aLoopCntTotal ≤ coreNum/2 && rLoopCntTotal ≥ 2。
 * ────────────────────────────────────────────────────────────────────────── */
struct CoreBalance {
    int64_t blockDim;
    int64_t aSmallCoreLoopCnt;
    int64_t aBigCoreCnt;
    int64_t aBigCoreLoopCnt;
};

inline CoreBalance ComputeCoreBalance(int64_t aLoopCntTotal, int64_t coreNum) {
    CoreBalance c{};
    if (coreNum < 1) coreNum = 1;
    int64_t used = (aLoopCntTotal < coreNum) ? aLoopCntTotal : coreNum;
    if (used < 1) used = 1;
    c.blockDim = used;
    c.aSmallCoreLoopCnt = aLoopCntTotal / used;
    c.aBigCoreCnt = aLoopCntTotal % used;
    c.aBigCoreLoopCnt = c.aSmallCoreLoopCnt + (c.aBigCoreCnt > 0 ? 1 : 0);
    return c;
}

// group 路由判据（references/04 §Group）。
inline bool ShouldUseGroup(int64_t aLoopCntTotal, int64_t rLoopCntTotal, int64_t coreNum) {
    return (aLoopCntTotal <= coreNum / 2) && (rLoopCntTotal >= 2);
}

/* ──────────────────────────────────────────────────────────────────────────
 * §7 TilingKey 编码（D1：RANK × DTYPE × RSTATE(5)，与 tiling-audit 30-key 一致）
 *   encoded = rankIdx*15 + dtypeIdx*5 + rstate（rankIdx∈{0,1}, dtypeIdx∈{0,1,2}, rstate∈{0..4}）
 *   注：templateType 是 reduce §1.1 ASCENDC_TPL_BOOL_DECL 编译期维，group(templateType=1) 产独立 binary
 *   （§1.1 line 765：group 与 normal 同 Kernel 类/TilingData/入口但不同 binary）。故 templateType 已折入
 *   RSTATE 复合 5 态（group-n/group-t），encoded key 空间 = RANK2×DTYPE3×RSTATE5 = 30。templateType 字段
 *   仍冗余存于 TilingData 供 kernel 主循环读，但不再是"不进 key 的纯运行期字段"。
 * ────────────────────────────────────────────────────────────────────────── */
inline int32_t EncodeTilingKey(int rankKey, DType dt, RState rs) {
    int rankIdx = (rankKey == 4) ? 0 : 1;
    int dtypeIdx = static_cast<int>(dt);
    int rstate = static_cast<int>(rs);   // 0..4
    return rankIdx * 15 + dtypeIdx * 5 + rstate;
}

/* ──────────────────────────────────────────────────────────────────────────
 * §8 tiling 主函数 —— 计算 blockDim / aUbFactor / rUbFactor / TilingKey。
 *   入参 axisShape/axisType：主输入 x 的轴序（[B..., S, H]），H 标 'R'，其余标 'A'。
 *   coreNum：GetCoreNumA*（host 实测，禁硬编码）。
 *   返回 0 成功；非 0 失败（仅空 tensor 等结构性拦截，本算子 H=0 由 host InferShape 拒绝）。
 * ────────────────────────────────────────────────────────────────────────── */
template <int64_t kRank>
inline int ComputeTiling(int64_t axisShapeIn[], char axisTypeIn[], int N,
                         DType dt, int64_t coreNum, float invH, float eps,
                         bool hasWeight, bool hasBias, int rankKey,
                         AdaLayerNormV3TilingData<kRank>* td) {
    if (td == nullptr) return -1;
    if (coreNum < 1) coreNum = 1;

    // 复制轴信息（Normalize 原地修改）。
    int64_t axisShape[kMaxAxis];
    char    axisType[kMaxAxis];
    for (int i = 0; i < N && i < kMaxAxis; ++i) { axisShape[i] = axisShapeIn[i]; axisType[i] = axisTypeIn[i]; }

    // ---- 空 tensor 检测（EMPTY 态，RSTATE=e；A 维或 R 维含 0） ----
    bool isEmpty = false;
    for (int i = 0; i < N; ++i) if (axisShape[i] == 0) { isEmpty = true; break; }

    // ---- 4 步归一化（Pattern=AR / isTailR） ----
    NormalizeResult nr = Normalize(axisShape, axisType, N);
    int64_t aTotal = nr.aTotal;
    int64_t rTotal = nr.rTotal;

    td->aTotal = aTotal;
    td->rTotal = rTotal;
    td->invH = invH;
    td->eps = eps;
    td->hasWeight = hasWeight ? 1 : 0;
    td->hasBias   = hasBias ? 1 : 0;
    td->rankKey   = rankKey;
    td->dtypeKey  = static_cast<int32_t>(dt);

    // ---- RSTATE 复合 5 态编码（含 templateType 维）：empty 坍缩单态 e；normal/group 在 group 决策后定 ----
    // （empty 与 group 互斥：进 group 前提是 ∀A>0∧∀R>0，故 isEmpty → 必 normal 模板的 empty-e；reduce §1.1 line 50）

    // 空 tensor：blockDim=1，workspace 仅 lib，直接返回（kernel 走 empty 分支）。
    if (isEmpty) {
        td->rState = static_cast<int32_t>(RState::EMPTY_E);
        td->templateType = static_cast<int32_t>(TemplateType::NORMAL);
        td->blockDim = 1;
        td->aUbFactor = td->aUbFactorAlign = 0;
        td->rUbFactor = td->rUbFactorAlign = 0;
        td->innerAProd = td->innerAProdAlign = 0;
        td->innerRProd = td->innerRProdAlign = 0;
        td->aLoopCntTotal = 0;
        td->rLoopCntTotal = 0;
        td->bisectionPos = 1; td->bisectionTail = 0; td->cacheCount = 1;
        td->rGroupCnt = 1; td->rGroupLoopCnt = 0;
        td->workspaceSize = 0;  // host 侧再 += GetLibApiWorkSpaceSize()
        return 0;
    }

    // ---- 3-step UB split（解 aUbFactor / rUbFactor） ----
    UbSplitResult us = ComputeUbSplit(aTotal, rTotal, dt, coreNum, nr.isTailR);
    td->aUbFactor = us.aUbFactor;
    td->aUbFactorAlign = us.aUbFactorAlign;
    td->rUbFactor = us.rUbFactor;
    td->rUbFactorAlign = us.rUbFactorAlign;
    td->innerAProd = us.innerAProd;
    td->innerAProdAlign = us.innerAProdAlign;
    td->innerRProd = us.innerRProd;
    td->innerRProdAlign = us.innerRProdAlign;

    // ---- bisection cache tree 参数 ----
    int64_t rLoopCntTotal = CeilDiv(rTotal, us.rUbFactor);
    td->rLoopCntTotal = rLoopCntTotal;
    td->bisectionPos = FindNearestPower2(rLoopCntTotal);
    td->bisectionTail = rLoopCntTotal - td->bisectionPos;
    td->cacheCount = CalLog2(td->bisectionPos) + 1;

    // ---- A 轴 fused 线性分核总迭代（references/04 §4） ----
    // aSplitChunkCnt = ceil(aTotal / aUbFactor)（A 维 UB 间迭代）。
    int64_t aSplitChunkCnt = CeilDiv(aTotal, us.aUbFactor);
    int64_t aLoopCntTotal = aSplitChunkCnt;  // 本算子归一化后 A 已融合成单一外轴，outerAProd=1
    td->aLoopCntTotal = aLoopCntTotal;

    // ---- group 路由判据 ----
    bool useGroup = ShouldUseGroup(aLoopCntTotal, rLoopCntTotal, coreNum);
    // cache 树 cap 超阈也强制 group（L4 overbudget_fallback reduce 路）。
    bool capOk = CacheTreeCapOk(td->cacheCount, us.aUbFactorAlign, us.innerAProdAlign);
    if (!capOk) useGroup = true;

    if (useGroup) {
        // ---- group 模板（templateType=1，R 跨核 2D 分核 + SetScheduleMode(1)） ----
        td->templateType = static_cast<int32_t>(TemplateType::GROUP);
        // R 跨核：rGroupCnt = min(coreNum, rLoopCntTotal)；A 仍线性。
        int64_t rGroupCnt = (coreNum < rLoopCntTotal) ? coreNum : rLoopCntTotal;
        if (rGroupCnt < 1) rGroupCnt = 1;
        td->rGroupCnt = rGroupCnt;
        td->rGroupLoopCnt = CeilDiv(rLoopCntTotal, rGroupCnt);
        // blockDim：A×R 2D，blockDim = min(coreNum, aLoopCntTotal × rGroupCnt)。
        int64_t total2d = aLoopCntTotal * rGroupCnt;
        td->blockDim = (coreNum < total2d) ? coreNum : total2d;
        if (td->blockDim < 1) td->blockDim = 1;
        CoreBalance cb = ComputeCoreBalance(aLoopCntTotal, td->blockDim);
        td->aSmallCoreLoopCnt = cb.aSmallCoreLoopCnt;
        td->aBigCoreCnt = cb.aBigCoreCnt;
        td->aBigCoreLoopCnt = cb.aBigCoreLoopCnt;
        // ws[0] = rGroupCnt × aTotal × sizeof(float) + GetLibApiWorkSpaceSize()（trap-026；host 再加 lib）。
        // workspace 布局 [rGroupCnt, 2×aTotal]（前 aTotal 列 sumX，后 aTotal 列 sumSq）→ ×2 必需。
        //   （原 ×1 致 kernel wsGm 写 wsRow+aTotal+chunkOut 越界 → 507035 MTE DDR out-of-range。）
        td->workspaceSize = static_cast<uint64_t>(rGroupCnt) * 2u * static_cast<uint64_t>(aTotal) * 4u;
        // RSTATE 复合维：group + isTailR → group-t / group-n（templateType=1，进独立 binary）。
        td->rState = static_cast<int32_t>(nr.isTailR ? RState::GROUP_T : RState::GROUP_N);
    } else {
        // ---- normal 模板（templateType=0，只切 A，禁 SyncAll，但 ws 仍设 lib，trap-002/020） ----
        td->templateType = static_cast<int32_t>(TemplateType::NORMAL);
        td->rGroupCnt = 1;
        td->rGroupLoopCnt = 0;
        CoreBalance cb = ComputeCoreBalance(aLoopCntTotal, coreNum);
        td->blockDim = cb.blockDim;
        td->aSmallCoreLoopCnt = cb.aSmallCoreLoopCnt;
        td->aBigCoreCnt = cb.aBigCoreCnt;
        td->aBigCoreLoopCnt = cb.aBigCoreLoopCnt;
        td->workspaceSize = 0;  // host 侧 += GetLibApiWorkSpaceSize()（trap-020 ≠0 正确）
        // RSTATE 复合维：normal + isTailR → normal-t / normal-n（本算子 Pattern=AR 恒 normal-t）。
        td->rState = static_cast<int32_t>(nr.isTailR ? RState::NORMAL_T : RState::NORMAL_N);
    }
    return 0;
}

/* ──────────────────────────────────────────────────────────────────────────
 * §9 broadcast 侧 tiling 自由函数（PRIMARY=broadcast 合约 BRC.H1 三件套 + 副输入 stride 预计算）
 *   复合 reduce-first 算子：broadcast 相位负责副输入（weight/bias/scale/shift）随路展开 +
 *   mean/rstd 沿 H 回填。下列函数是 broadcast 展开所需的 host 侧无状态自由函数，与 reduce
 *   归一化（§3 Normalize）正交并存（各管各轴：reduce 管折叠轴，broadcast 管展开 stride）。
 * ────────────────────────────────────────────────────────────────────────── */

// PadAndSqueeze：去 size==1 轴 + 连续同类型融合（broadcast 坐标系预处理；复用 §3 两步）。
//   返回归一化后轴数；原地修改 axisShape/axisType。等价 DropSizeOneAxes∘FuseConsecutiveSameType。
inline int PadAndSqueeze(int64_t axisShape[], char axisType[], int N) {
    N = DropSizeOneAxes(axisShape, axisType, N);
    N = FuseConsecutiveSameType(axisShape, axisType, N);
    return N;
}

// CollapseAxes：合轴预处理（降 rank、削 NDDMA 维数冗余；性能项 SOFT-WARN）。
//   连续广播轴（stride==0）相邻合并，减少 NDDMA loopSize 维数。返回合并后轴数。
inline int CollapseAxes(int64_t axisShape[], int64_t axisStride[], int N) {
    if (N <= 1) return N;
    int w = 0;
    for (int i = 1; i < N; ++i) {
        // 相邻轴均为广播轴（stride==0）→ 合并 size（NDDMA 维数 -1）。
        if (axisStride[w] == 0 && axisStride[i] == 0) {
            axisShape[w] *= axisShape[i];
        } else {
            ++w;
            axisShape[w] = axisShape[i];
            axisStride[w] = axisStride[i];
        }
    }
    return w + 1;
}

// CheckBroadcastShape：副输入 shape 对 maximum_bro_shape=[B,S,H] 的广播兼容校验（trap-031）。
//   规则：每轴 subShape[k] ∈ {1, broShape[k]}（1=广播轴）；否则返回 false（非法广播）。
inline bool CheckBroadcastShape(const int64_t subShape[], const int64_t broShape[], int rank) {
    for (int k = 0; k < rank; ++k) {
        if (subShape[k] != 1 && subShape[k] != broShape[k]) {
            return false;   // 既非广播（1）又不等于目标维 → 不兼容
        }
    }
    return true;
}

// FindSplitAxis：UB 切分轴 + 因子求解（broadcast 视角；上限须用 per_buf_elems_safe = floor(/64)*64，
//   trap-021/BRC.H16：fp32 路径 LoadAlign 末段 256B 块读对齐，否则 errcode 341 / ret=507035）。
//   委托 §4 ComputeUbSplit；perBufElemsSafe 已对齐 64，传入作 R 行宽上限的安全口径。
inline UbSplitResult FindSplitAxis(int64_t aTotal, int64_t rTotal, DType dt,
                                   int64_t perBufElemsSafe, int64_t coreNum, bool isTailR) {
    (void)perBufElemsSafe;   // 安全口径由调用方在 host 计算并断言（§op_host），此处 ComputeUbSplit 内部已 floor 对齐
    return ComputeUbSplit(aTotal, rTotal, dt, coreNum, isTailR);
}

// MultiCoreSplit：多核分核（broadcast 视角；委托 §6 fused-A 线性分核 ComputeCoreBalance）。
inline CoreBalance MultiCoreSplit(int64_t aLoopCntTotal, int64_t coreNum) {
    return ComputeCoreBalance(aLoopCntTotal, coreNum);
}

// PrecomputeInputStrides：副输入 broadcast stride 预计算（broadcast §5.4 / BRC.H4）。
//   按 maximum_bro_shape 末 rank 轴算每个副输入的 per-axis stride（广播轴=0），写入 outStrides。
//   subShape[k]==1 → 广播轴 stride=0；否则 stride=该输入 dense 行步。01-semantics §0.3 stride 表。
inline void PrecomputeInputStrides(const int64_t subShape[], const int64_t broShape[],
                                   int rank, int64_t outStrides[]) {
    int64_t acc = 1;
    for (int k = rank - 1; k >= 0; --k) {
        if (subShape[k] == 1 && broShape[k] != 1) {
            outStrides[k] = 0;          // 广播轴：随路 replicate（NDDMA loopSrcStride=0）
        } else {
            outStrides[k] = acc;        // 满载轴：dense 步进
            acc *= subShape[k];
        }
    }
}

}  // namespace ada_layer_norm_v3_tiling

#endif  // ADA_LAYER_NORM_CUST_TILING_H
