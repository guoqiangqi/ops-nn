/* deep_norm_grad_regbase — Kernel 侧 TilingData POD 真值源（trap-020：POD 真值在 op_kernel/arch35/）
 *
 * 复合类 = broadcast + reduce（融合）| arch35 / DAV_3510 / Ascend950PR
 *
 * 本文件定义：
 *   1) 算子配置常量（H13 命名化：kMaxInputSlots / kMaxOutputSlots / kPhysNodes，禁魔数）
 *   2) RANK 模板分档 TilingData POD（H12：template<int64_t kRank>，<4>+<8> 两份独立类型）
 *   3) broadcast 几何字段（SplitResult / MultiCoreResult / max_bro_shape / input_strides / output_strides）
 *   4) reduce 双类正交归约字段（双值 innerAProd/Align、bisection、cacheCount、两类归约 A/R 维等）
 *
 * 字段口径与 op_host/arch35/deep_norm_grad_regbase_tiling_arch35.h 的自由函数产物一致（Phase 6 host tiling 填充本 POD）。
 * Kernel 主循环禁重算 stride（H4：input_strides 预计算入 TilingData）。
 */
#ifndef DEEP_NORM_GRAD_REGBASE_TILING_STRUCT_H
#define DEEP_NORM_GRAD_REGBASE_TILING_STRUCT_H

#include <cstdint>

// ─────────── 算子配置常量集中声明区（H13：禁内嵌魔数）───────────
// 新算子衍生时只改这三行即可适配；kernel/apt 内禁直接出现指代它们的字面整数。
constexpr int64_t kMaxInputSlots  = 6;   // OpDef Input 数：dy, x, gx, gamma, mean, rstd
constexpr int64_t kMaxOutputSlots = 4;   // OpDef Output 数：dx, dgx, dbeta, dgamma
constexpr int64_t kPhysNodes      = 13;  // 物理存活节点 P（fp32 档 physical_slots=13，02-physical §6）

// 输入槽位语义下标（与 OpDef Input 顺序锁定；NDDMA / CopyIn 用）
constexpr int64_t kInDy    = 0;  // dy   : F 全维一致
constexpr int64_t kInX     = 1;  // x    : F
constexpr int64_t kInGx    = 2;  // gx   : F
constexpr int64_t kInGamma = 3;  // gamma: 沿 P 广播（非 norm 维 stride=0）
constexpr int64_t kInMean  = 4;  // mean : 沿 M 广播（norm 维 stride=0），恒 fp32
constexpr int64_t kInRstd  = 5;  // rstd : 沿 M 广播，恒 fp32

// 输出槽位语义下标
constexpr int64_t kOutDx     = 0;  // dx = alpha*dgx
constexpr int64_t kOutDgx    = 1;  // dgx
constexpr int64_t kOutDbeta  = 2;  // dbeta  = sum_P(dy)         恒 fp32
constexpr int64_t kOutDgamma = 3;  // dgamma = sum_P(dy*rstd*tmptwo) 恒 fp32

// ─────────── broadcast 几何子结构（与 adam 范式同构）───────────
struct SplitResult {
    int64_t axis;        // UB 切分轴（-1=全量装入）
    int64_t a_i;         // 内切因子
    int64_t a_o;         // 外切段数
    int64_t a_i_tail;    // 末段长
};

struct MultiCoreResult {
    int64_t num_cores;   // 实际启用核数
    int64_t total_tiles; // 总 tile 数
    int64_t tiles_main;  // 每核基本 tile 数
    int64_t cores_tail;  // 前 cores_tail 个核多 1 tile
};

// ─────────── RANK 模板分档 TilingData POD（H12）───────────
// kRank ∈ {4, 8}；TilingKey 编码 RANK 选档 + isTailR；dtype 走 DTYPE_<INPUT0> 框架别名。
template <int64_t kRank>
struct DeepNormGradRegbaseTilingData {
    // ── broadcast 坐标系 ──
    SplitResult     split;
    MultiCoreResult multicore;
    int64_t         rank;                              // 实际 rank（2..8）
    int64_t         per_buf_bytes;                     // 单 TBuf 槽字节（UB/P 向下 32B 对齐）
    int64_t         max_bro_shape[kRank];              // maximum_bro_shape = x.shape
    int64_t         num_inputs;
    int64_t         num_outputs;
    int64_t         input_shapes  [kMaxInputSlots ][kRank];
    int64_t         input_strides [kMaxInputSlots ][kRank];   // 广播轴 stride=0（H4 预计算）
    int64_t         output_shapes [kMaxOutputSlots][kRank];
    int64_t         output_strides[kMaxOutputSlots][kRank];

    // ── 标量属性 / 派生常量 ──
    float           alpha;                             // alpha 标量属性（host 由 double 收窄）
    float           oneDiv;                            // -1/N（N=SizeOf(gamma)）
    int64_t         normN;                             // N = norm 维元素总数

    // ── REDUCE-A（沿 norm 轴 R=M；行内归约，Pattern=AR, isTailR）──
    int64_t         aTotalA;                           // REDUCE-A A 维总元素（= 非 norm 行数 P 乘积）
    int64_t         rTotalA;                           // REDUCE-A R 维总元素（= norm 维 M）
    int64_t         aUbFactorA;                        // A 维 tile（actual）
    int64_t         aUbFactorAlignA;                   // A 维 align（CeilAlign）
    int64_t         rUbFactorA;                        // R 维 tile（actual）
    int64_t         rUbFactorAlignA;                   // R 维 align
    int64_t         innerAProd;                        // A 内层乘积（actual）— CopyOut blockCount / Reduce srcShape outer
    int64_t         innerAProdAlign;                   // A 内层乘积（align）— UB 预算 / DataCopyPad srcStride / Reduce srcShape inner
    int64_t         innerRProd;                        // R 内层乘积（actual）
    int64_t         innerRProdAlign;                   // R 内层乘积（align）
    int64_t         rLoopCntTotalA;                    // REDUCE-A R 总循环
    int64_t         bisectionPos;                      // 最大 2 幂中点（host/kernel 同源 FindNearestPower2，trap-018）
    int64_t         cacheCountA;                       // = CalLog2(bisectionPos)+1

    // ── REDUCE-B（沿非 norm 维 R=P；跨行归约，Pattern=RA(ARA), isTailR=false）──
    int64_t         aTotalB;                           // REDUCE-B A 维总元素（= norm 维 M = gamma 元素数）
    int64_t         rTotalB;                           // REDUCE-B R 维总元素（= 非 norm 维 P）
    int64_t         rLoopCntTotalB;                    // REDUCE-B R 总循环
    int64_t         cacheCountB;                       // REDUCE-B cache 树层数

    // ── 多核 fused-A 线性分核（PR4488，trap-017；无旧 block-split 字段，仅 aLoopCntTotal 线性计数）──
    int64_t         usedCoreNum;
    int64_t         aLoopCntTotal;                     // = outerAProd × aSplitChunkCnt
    int64_t         aSplitChunkCnt;
    int64_t         aSmallCoreLoopCnt;
    int64_t         aBigCoreCnt;
    int64_t         aBigCoreLoopCnt;

    // ── 控制位 / workspace ──
    int32_t         isTailR;                           // REDUCE-A 是否 tail R（编译期模板 isTailR 的运行期镜像）
    int32_t         isEmptyTensor;                     // 空 tensor 态
    int32_t         templateType;                      // 0=normal / 1=group
    int32_t         dtypeKey;                          // 0=fp32 / 1=fp16 / 2=bf16
    int64_t         rGroupCnt;                         // group 模板：Phase1 R 分组数
    int64_t         usrWorkspaceBytes;                 // REDUCE-B 跨核 / group workspace
    int64_t         sysWorkspaceBytes;                 // GetLibApiWorkSpaceSize（≠0 正确，trap-020）

    // ── UB 五分类字节（Phase3 §2.2；kernel 反推 slot 容量用）──
    int64_t         preReduceUbSize;
    int64_t         postReduceUbSize;
    int64_t         tmpBufUbSize;                      // 单 tmpBuf slot 字节
    int64_t         cacheBufUbSize;                    // 单 cacheBuf 字节（16384）
};

// 显式两档（独立类型，sizeof 不同）。
using DeepNormGradRegbaseTilingData4 = DeepNormGradRegbaseTilingData<4>;   // RANK 档 <4>（rank ≤ 4）
using DeepNormGradRegbaseTilingData8 = DeepNormGradRegbaseTilingData<8>;   // RANK 档 <8>（rank 5..8）

// ───────────────────────────────────────────────────────────────────────────
// Kernel/Host 共用的 POD 访问辅助（host tiling 填表 / kernel 读表均用，单源一致口径）。
// 全部 inline 无状态；既是文档化的字段语义，也是 host↔kernel 口径校验的真实代码。
// ───────────────────────────────────────────────────────────────────────────

// 单 TBuf 槽元素数（fp32 口径，UB 内驻留全 fp32）。
template <int64_t kRank>
inline int64_t DngPerBufElems(const DeepNormGradRegbaseTilingData<kRank>* td) {
    return td->per_buf_bytes / static_cast<int64_t>(sizeof(float));
}

// 单 tmpBuf 槽元素数（bisection 主/尾两槽各此值）。
template <int64_t kRank>
inline int64_t DngTmpSlotElems(const DeepNormGradRegbaseTilingData<kRank>* td) {
    return td->tmpBufUbSize / static_cast<int64_t>(sizeof(float));
}

// 单 cacheBuf 元素数（needs_bisection=true 完全二叉树容量）。
template <int64_t kRank>
inline int64_t DngCacheBufElems(const DeepNormGradRegbaseTilingData<kRank>* td) {
    return td->cacheBufUbSize / static_cast<int64_t>(sizeof(float));
}

// REDUCE-A A bundle 元素数（aUbFactorAlignA × innerAProdAlign）= ReduceSum srcShape 外维 / cache laneN。
template <int64_t kRank>
inline int64_t DngABundleA(const DeepNormGradRegbaseTilingData<kRank>* td) {
    return td->aUbFactorAlignA * td->innerAProdAlign;
}

// REDUCE-A R bundle 元素数（rUbFactorAlignA × innerRProdAlign）= ReduceSum srcShape 内维（align，srcInnerPad）。
template <int64_t kRank>
inline int64_t DngRBundleA(const DeepNormGradRegbaseTilingData<kRank>* td) {
    return td->rUbFactorAlignA * td->innerRProdAlign;
}

// cache 树层步距（laneN CeilAlign 到 fp32 32B = 8 元素），≥8 保证 StoreAlign 起点 32B 对齐。
inline int64_t DngLevelStride(int64_t laneN) {
    constexpr int64_t kBlk = 32 / static_cast<int64_t>(sizeof(float));   // = 8
    return (laneN + kBlk - 1) / kBlk * kBlk;
}

// 树根层偏移（cacheCount-1 层）。
inline int64_t DngCacheRootOff(int64_t cacheCount, int64_t laneN) {
    return (cacheCount - 1) * DngLevelStride(laneN);
}

// 单核 A 循环区间（fused-A 线性分核解码；与 kernel GetCoreRange 同源）。
inline void DngCoreLoopRange(int64_t coreId, int64_t bigCoreCnt, int64_t bigLoop, int64_t smallLoop,
                             int64_t& start, int64_t& end) {
    if (coreId < bigCoreCnt) {
        start = coreId * bigLoop;
        end = start + bigLoop;
    } else {
        start = bigCoreCnt * bigLoop + (coreId - bigCoreCnt) * smallLoop;
        end = start + smallLoop;
    }
}

// dtype 字节宽（搬运用；UB 内驻留恒 fp32，本函数仅 CopyIn/CopyOut burst 计算用）。
inline int64_t DngDtypeBytes(int32_t dtypeKey) {
    return (dtypeKey == 0) ? 4 : 2;     // 0=fp32(4B) / 1=fp16(2B) / 2=bf16(2B)
}

// 是否需要 Cast 升精度（fp16/bf16 → 串行单 temp castBuf，physical_slots +1=14）。
inline bool DngNeedCast(int32_t dtypeKey) {
    return dtypeKey != 0;
}

// physical_slots 分档（fp32=kPhysNodes=13；fp16/bf16=+1 castBuf=14）。
inline int64_t DngPhysicalSlots(int32_t dtypeKey) {
    return DngNeedCast(dtypeKey) ? (kPhysNodes + 1) : kPhysNodes;
}

// 输出是否 fp32 直出（dbeta/dgamma 恒 fp32；dx/dgx 随主路 dtype）。
inline bool DngOutputIsFp32(int64_t outputIdx) {
    return outputIdx == kOutDbeta || outputIdx == kOutDgamma;
}

// 输入是否恒 fp32（mean/rstd 恒 fp32 入）。
inline bool DngInputIsFp32(int64_t inputIdx) {
    return inputIdx == kInMean || inputIdx == kInRstd;
}

// group 模板 workspace 字节（usrWorkspace = rGroupCnt × aTotalB × sizeof(float) + lib，trap-026）。
template <int64_t kRank>
inline int64_t DngGroupWorkspaceBytes(const DeepNormGradRegbaseTilingData<kRank>* td, int64_t libBytes) {
    return td->rGroupCnt * td->aTotalB * static_cast<int64_t>(sizeof(float)) + libBytes;
}

// 字段一致性自检（host 填表后调；返回 false 表示 POD 不自洽，应 TILING_FAIL）。
template <int64_t kRank>
inline bool DngValidateTiling(const DeepNormGradRegbaseTilingData<kRank>* td) {
    if (td->rank < 2 || td->rank > 8) {
        return false;
    }
    if (td->normN <= 0) {
        return false;
    }
    if (td->aUbFactorAlignA < td->aUbFactorA) {                 // align ≥ actual
        return false;
    }
    if (td->rUbFactorAlignA < td->rUbFactorA) {
        return false;
    }
    if (td->innerAProdAlign < td->innerAProd) {
        return false;
    }
    if (td->innerRProdAlign < td->innerRProd) {
        return false;
    }
    if (td->cacheCountA < 1) {
        return false;
    }
    if (td->usedCoreNum <= 0) {
        return false;
    }
    return true;
}

// REDUCE-B 保留维（norm 内层）元素数 = innerAProd（dbeta/dgamma 输出 lane 数）。
template <int64_t kRank>
inline int64_t DngLaneB(const DeepNormGradRegbaseTilingData<kRank>* td) {
    return td->innerAProd;
}

// REDUCE-B R bundle（非 norm 维 P，对齐口径，srcInnerPad）。
template <int64_t kRank>
inline int64_t DngRBundleB(const DeepNormGradRegbaseTilingData<kRank>* td) {
    return td->rUbFactorAlignA * td->innerRProdAlign;
}

// 内层连续元素数（split 轴之后维度乘积）= 单 tile burst 基数。
template <int64_t kRank>
inline int64_t DngInnerCount(const DeepNormGradRegbaseTilingData<kRank>* td) {
    int64_t inner = 1;
    for (int64_t d = td->split.axis + 1; d < td->rank; ++d) {
        inner *= td->max_bro_shape[d];
    }
    return inner;
}

// 单 tile 的 split 轴段长（末段 a_i_tail / 其余 a_i）。
inline int64_t DngSplitSeg(int64_t a_o_off, int64_t a_o, int64_t a_i, int64_t a_i_tail) {
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

// 输入 GM 偏移（按 per-input stride，广播轴 stride=0；元素单位）。
template <int64_t kRank>
inline int64_t DngInputOffset(const DeepNormGradRegbaseTilingData<kRank>* td,
                              const int64_t coord[], int64_t inputIdx) {
    int64_t off = 0;
    for (int64_t d = 0; d < td->rank; ++d) {
        off += coord[d] * td->input_strides[inputIdx][d];
    }
    return off;
}

// 输出 GM 偏移（按 per-output stride；元素单位）。
template <int64_t kRank>
inline int64_t DngOutputOffset(const DeepNormGradRegbaseTilingData<kRank>* td,
                               const int64_t coord[], int64_t outputIdx) {
    int64_t off = 0;
    for (int64_t d = 0; d < td->rank; ++d) {
        off += coord[d] * td->output_strides[outputIdx][d];
    }
    return off;
}

// 单次 CopyOut burst 元素数（split 轴广播退化为 1 行）。
template <int64_t kRank>
inline int64_t DngOutputTransfer(const DeepNormGradRegbaseTilingData<kRank>* td,
                                 int64_t outputIdx, int64_t a_i_seg) {
    int64_t splitElems = (td->output_shapes[outputIdx][td->split.axis] == 1) ? 1 : a_i_seg;
    return splitElems * DngInnerCount(td);
}

// REDUCE-A cacheBuf 预算校验（cacheCount × laneN × 4 ≤ cacheBufUbSize）。
template <int64_t kRank>
inline bool DngCacheBudgetOk(const DeepNormGradRegbaseTilingData<kRank>* td) {
    int64_t laneN = DngABundleA(td);
    int64_t need = td->cacheCountA * DngLevelStride(laneN) * static_cast<int64_t>(sizeof(float));
    return need <= td->cacheBufUbSize;
}

#endif // DEEP_NORM_GRAD_REGBASE_TILING_STRUCT_H
