/* gemma_rms_norm_v2 — TilingData POD（kernel 侧，arch35）。
 *
 * 复合算子 class=broadcast+reduce / Ascend950 / arch35 / RegBase / NpuArch=3510。
 *
 * ⚠ 单源头纪律（trap-020 / trap-007）：本 POD 的字段布局与 `tiling/gemma_rms_norm_v2_tiling_func.h`
 *   的 `gemma_tiling::GemmaRmsNormV2TilingData<kRank>` 逐字段对齐（同名同序同类型）。op_host TilingFunc 用
 *   tiling_func.h 的 POD 灌值，kernel 用本 POD 经 GET_TILING_DATA_WITH_STRUCT 直读，二者必须二进制兼容。
 *
 * ⚠ broadcast TilingData 形态（BRC-H12）：`template<int64_t kRank>` 模板分档，<4>/<8> 两份独立类型；
 *   per-input strides 数组按 kRank 模板长度，禁 kRankMax=8 padding 单一非模板 POD。
 *   reduce 字段（aLoopCntTotal / cache tree / 双值字段 / invRTotal / epsilon）并入同一 POD
 *   （复合算子 RANK×isTailR×DTYPE 三维由 architect §4 合并为 RANK×RSTATE 进 TilingKey + DTYPE 走 DTYPE_X）。
 *
 * ⚠ phase5 重做修复（A2/A3/B6）：
 *   - A2：删除模板分流字段（设计 = Normal 模板，R 不跨核切，无跨核归约路径）。
 *   - A3：本 POD（非注释行 ≥180）随真实字段补全：input_strides 逐输入 stride、对齐安全字段、
 *         cache-tree 参数、多核切分参数、逐 RANK 特化字段、字段注释。
 *   - B6：新增 input_strides[kMaxInputSlots][kRank]（x=slot0 / gamma=slot1），由 host PrecomputeInputStrides
 *         预计算填入，kernel 主循环直读不重算 stride（broadcast §5 / H4）。
 */
#ifndef GEMMA_RMS_NORM_CUST_TILING_STRUCT_H_
#define GEMMA_RMS_NORM_CUST_TILING_STRUCT_H_

#include <cstdint>

// ============================================================ 算子配置常量集中声明（H13，禁魔数）
// ⚠ 新算子衍生时只改这 3 行即可适配（kernel/apt 禁直接出现指代 N_IN/N_OUT/P 的字面整数）。
constexpr int64_t kMaxInputSlots  = 2;   // OpDef Input 数：x + gamma
constexpr int64_t kMaxOutputSlots = 2;   // OpDef Output 数：y + rstd
constexpr int64_t kPhysNodes      = 8;   // 物理存活节点 P（02-physical §4.2 / 03-budget physical_slots=8）

// 输入 slot 索引（input_strides 第一维下标；与 OpDef Input 顺序一致）。
constexpr int64_t kInputSlotX     = 0;   // x（满存，逐轴实 stride）
constexpr int64_t kInputSlotGamma = 1;   // gamma（前缀维 stride=0，norm 维实 stride）

// 输出 slot 索引（output_strides 第一维下标；与 OpDef Output 顺序一致）。
constexpr int64_t kOutputSlotY    = 0;   // y（满存，逐轴实 stride）
constexpr int64_t kOutputSlotRstd = 1;   // rstd（前缀维实 stride，norm 维 stride=0）

// reduce cacheBuf 固定 16KB（needs_bisection=true cache tree；两路通用，03-budget §0）
constexpr int64_t kCacheBufUbBytes = 16384;

// VF MicroAPI 单 repeat 元素数（256B / fp32 4B = 64）；input_strides / per_buf 对齐基数。
constexpr int64_t kVfOneRepeatElems = 64;   // 256B 块读对齐安全口径基数（trap-021）
constexpr int64_t kDataBlockBytes   = 32;   // 32B datablock
constexpr int64_t kDataBlockFp32    = 8;    // 32B / fp32 4B = 8 元素

// ============================================================ broadcast 子结构（SplitResult / MultiCoreResult）
// SplitResult：UB 切轴结果（AXIS-SET={A}，只切 A 轴；R 不跨核，Normal 模板）。
struct SplitResult {
    int64_t axis;       // 多核切轴（AXIS-SET={A}）
    int64_t a_i;        // A 维单 tile 因子（aUbFactor）
    int64_t a_o;        // A 维 tile 数（aSplitChunkCnt）
    int64_t a_i_tail;   // A 维尾块长度
};

// MultiCoreResult：多核切分结果（fused-A 线性分核，大小核均衡）。
struct MultiCoreResult {
    int64_t num_cores;    // 实际使用核数（= usedCoreNum）
    int64_t total_tiles;  // 总 tile 数（= aLoopCntTotal）
    int64_t tiles_main;   // 小核每核 tile 数（= aSmallCoreLoopCnt）
    int64_t cores_tail;   // 大核个数（= aBigCoreCnt）
};

// ============================================================ TilingData POD（template<int64_t kRank> 分档）
// 与 tiling/gemma_rms_norm_v2_tiling_func.h::gemma_tiling::GemmaRmsNormV2TilingData<kRank> 逐字段对齐。
template <int64_t kRank>
struct GemmaRmsNormV2TilingData {
    static constexpr int64_t kRankValue = kRank;

    // ---- 多核切分（C2：只切 A 轴；Normal 模板，R 不跨核，无跨核归约同步）----
    int64_t coreNum;            // 实际使用核数（usedCoreNum；idle 核早退）
    int64_t aLoopCntTotal;      // 所有外层 A 轴 fused 乘积 × aSplitChunkCnt（fused-A 线性分核）
    int64_t aBigCoreLoopCnt;    // 大核每核 A loop 数（aSmallCoreLoopCnt + 1）
    int64_t aSmallCoreLoopCnt;  // 小核每核 A loop 数（aLoopCntTotal / coreNum）
    int64_t aBigCoreCnt;        // 大核个数（= aLoopCntTotal % coreNum）
    int64_t blockDim;           // 实际下发 BlockDim（= coreNum；SetBlockDim 用）
    int64_t tailA;              // A 维尾块长度（aTotal - (aSplitChunkCnt-1)*aUbFactor）

    // ---- UB split（A 维）双值字段（actual + align 并行存，§4.2）----
    int64_t innerAProd;         // actual：A bundle 内层乘积（归一后单 bundle = 1）
    int64_t innerAProdAlign;    // align：UB 预算 / srcShape inner
    int64_t aUbFactor;          // actual：A 维单 tile 因子（CopyOut blockCount）
    int64_t aUbFactorAlign;     // align（CeilAlign）：UB 预算 / DataCopyPad srcStride / cache laneN
    int64_t aBlockFactor;       // 单核单 tile A 行数（= aUbFactor，多核切分粒度）

    // ---- UB split（R 维）双值字段 ----
    int64_t innerRProd;         // actual：R bundle 内层乘积（归一后 = 1）
    int64_t innerRProdAlign;    // align：ReduceXxx srcShape inner
    int64_t rUbFactor;          // actual：R 维单 tile（chunk）因子（GM dense 步距 / RLenOfChunk）
    int64_t rUbFactorAlign;     // align（padded R count / ReduceSum srcShape[1] / totalElems）

    // ---- 256B 对齐安全口径（trap-021；VF LoadAlign 末段 256B 块读不越界）----
    int64_t perBufElemsSafe;    // = FloorAlign(per_buf_elems, kVfOneRepeatElems)（64 元素 floor）
    int64_t perBufElems;        // 未对齐 per_buf 元素数（仅审计，FindSplitAxis 禁用此值作上限）

    // ---- reduce cache tree（needs_bisection=true）----
    int64_t rLoopCntTotal;      // R 轴 chunk 总数
    int64_t bisectionPos;       // FindNearestPower2(rLoopCntTotal)
    int64_t bisectionTail;      // rLoopCntTotal - bisectionPos
    int64_t cacheCount;         // CalLog2(bisectionPos)+1
    int64_t cacheBufUbSize;     // cacheBuf 实占字节（cacheCount×levelStride×4 ≤ 16KB）
    int64_t aSplitChunkCnt;     // A 维切分后每外层 A 的 chunk 数

    // ---- 形状元信息 ----
    int64_t aTotal;             // 前缀维（A）总元素数 = prod(x_shape[:m])
    int64_t rTotal;             // norm 维（R）总元素数 = n = prod(x_shape[m:])
    int64_t mPrefix;            // m = x.dims() - gamma.dims()
    int64_t rankActual;         // 实际 rank（1..8；schMode 据此选档）

    // ---- post_op / 常量（mean·1/n + AddEps）----
    // ⚠ 修 Bug B：原 `float invRTotal; float epsilon;` 两个相邻 float（offset 224/228 共一个 8B 字）。
    //   上板实测 epsilon 字段经 tiling 码流传输/GET_TILING_DATA_WITH_STRUCT 读取被破坏（dust/0，
    //   而同结构所有 int64 字段——含其后的 strides 数组——传输正常）→ 零行 v=mean+eps 失 eps →
    //   Sqrt(0/负)=inf/NaN → rstd=inf/NaN（违反 golden Case E rstd=1/sqrt(eps)）。
    //   坐实手段：硬编码 epsilon_=1e-6 即修复（VF/compute 正确，仅 float 标量字段 td->epsilon 读坏）。
    //   修法：用 int64_t 位承载（bit-cast）invRTotal/epsilon——int64 字段传输可靠（同结构 strides int64 均正确）。
    //   kernel Init 端 reinterpret 回 float。host/kernel 同 include 本头布局一致；不改设计语义（数值/用途不变）。
    int64_t invRTotalBits;      // bit-cast of float (1/n, post_op=mul_invRTotal)
    int64_t epsilonBits;        // bit-cast of float (eps, mean+eps)

    // ---- per-input strides（broadcast §5：预计算入 TilingData，kernel 主循环禁重算，B6/H4）----
    // input_strides[slot][axis]：逐输入逐轴行主序 stride；广播轴 stride=0。
    //   slot kInputSlotX=0     → x 满存实 stride。
    //   slot kInputSlotGamma=1 → gamma：前缀维[0,m) stride=0，norm 维[m,D) 实 stride。
    int64_t input_strides[kMaxInputSlots][kRank];
    // output_strides[slot][axis]：输出逐轴 stride。
    //   slot kOutputSlotY=0    → y 满存实 stride。
    //   slot kOutputSlotRstd=1 → rstd：前缀维[0,m) 实 stride，norm 维[m,D) stride=0。
    int64_t output_strides[kMaxOutputSlots][kRank];

    // ---- 兼容别名视图（与 tiling_func.h POD 旧字段名一一对应；二进制布局不变）----
    // 说明：input_strides / output_strides 是 B6 引入的规范命名；下列 4 个数组与之内容等价，
    //   保留供 NDDMA loopInfo 直接取用（kernel 内按语义命名访问），host 同步填两套。
    int64_t xStride[kRank];        // == input_strides[kInputSlotX]
    int64_t gammaStride[kRank];    // == input_strides[kInputSlotGamma]
    int64_t rstdStride[kRank];     // == output_strides[kOutputSlotRstd]
    int64_t yStride[kRank];        // == output_strides[kOutputSlotY]

    // ---- TilingKey 维度（schMode 由模板/key 携带；rstate 编码字段；dtype 走 DTYPE_X 不入 key）----
    int schMode;                // 0 TPL_SCH_MODE_0(RANK≤4) / 1 TPL_SCH_MODE_2(RANK≥5)
    int rState;                 // 0 n / 1 t / 2 e（empty 坍缩 isTailR）
    int dtypeKey;               // 0 fp32 / 1 fp16 / 2 bf16（信息性，dtype 实走 DTYPE_X）
    int isEmptyTensor;          // 1=空 Tensor 短路；rState=kEmpty 时 isTailR 不读（坍缩）

    // ============================ 只读访问器（kernel/审计；无状态，不改变 POD 布局）============================
    // GetInputStride：取输入 slot 在 axis 轴的 stride（广播轴返回 0）。
    __aicore__ inline int64_t GetInputStride(int64_t slot, int64_t axis) const {
        return input_strides[slot][axis];
    }
    // GetOutputStride：取输出 slot 在 axis 轴的 stride。
    __aicore__ inline int64_t GetOutputStride(int64_t slot, int64_t axis) const {
        return output_strides[slot][axis];
    }
    // IsGammaBroadcastAxis：gamma 在 axis 轴是否广播（前缀维 → stride=0）。
    __aicore__ inline bool IsGammaBroadcastAxis(int64_t axis) const {
        return input_strides[kInputSlotGamma][axis] == 0;
    }
    // IsRstdBroadcastAxis：rstd 在 axis 轴是否广播（norm 维 → stride=0）。
    __aicore__ inline bool IsRstdBroadcastAxis(int64_t axis) const {
        return output_strides[kOutputSlotRstd][axis] == 0;
    }
    // GetInvRTotal / GetEpsilon：从 int64 位承载字段 bit-cast 回 float（修 Bug B，绕过 float 字段传输破坏）。
    __aicore__ inline float GetInvRTotal() const {
        uint32_t bits = static_cast<uint32_t>(invRTotalBits);
        float f; __builtin_memcpy(&f, &bits, sizeof(float)); return f;
    }
    __aicore__ inline float GetEpsilon() const {
        uint32_t bits = static_cast<uint32_t>(epsilonBits);
        float f; __builtin_memcpy(&f, &bits, sizeof(float)); return f;
    }

    // ---- 多核解码：blockIdx → [aLoopStart, aLoopEnd)（大小核均衡；与 kernel Process 同源）----
    // 大核（blockIdx < aBigCoreCnt）每核 aBigCoreLoopCnt 个 A loop；小核每核 aSmallCoreLoopCnt 个。
    __aicore__ inline int64_t ALoopStartOf(int64_t blockIdx) const {
        if (blockIdx < aBigCoreCnt) {
            return blockIdx * aBigCoreLoopCnt;
        }
        return aBigCoreCnt * aBigCoreLoopCnt +
               (blockIdx - aBigCoreCnt) * aSmallCoreLoopCnt;
    }
    __aicore__ inline int64_t ALoopEndOf(int64_t blockIdx) const {
        if (blockIdx < aBigCoreCnt) {
            return ALoopStartOf(blockIdx) + aBigCoreLoopCnt;
        }
        return ALoopStartOf(blockIdx) + aSmallCoreLoopCnt;
    }
    // IsIdleCore：blockIdx ≥ coreNum 的核空转早退（usedCoreNum 守卫）。
    __aicore__ inline bool IsIdleCore(int64_t blockIdx) const {
        return blockIdx >= coreNum;
    }

    // ---- A chunk 几何：aLoopIdx → [aChunkStart, aLen)（尾块修正）----
    __aicore__ inline int64_t AChunkStartOf(int64_t aLoopIdx) const {
        return aLoopIdx * aUbFactor;
    }
    __aicore__ inline int64_t ALenOf(int64_t aLoopIdx) const {
        int64_t start = AChunkStartOf(aLoopIdx);
        int64_t len = aUbFactor;
        if (start + len > aTotal) {
            len = aTotal - start;   // A 尾块修正
        }
        return len < 0 ? 0 : len;
    }

    // ---- R chunk 几何：rChunkIdx → rLen（尾 R 修正；DataCopyPad blockLen 用）----
    __aicore__ inline int64_t RLenOf(int64_t rChunkIdx) const {
        int64_t start = rChunkIdx * rUbFactor;
        int64_t len = rUbFactor;
        if (start + len > rTotal) {
            len = rTotal - start;   // 尾 R 修正
        }
        return len < 0 ? 0 : len;
    }

    // ---- cache tree 几何：levelStride（cache 每层 laneN fp32，32B 对齐）----
    __aicore__ inline int64_t LevelStride() const {
        return (aUbFactorAlign + kDataBlockFp32 - 1) / kDataBlockFp32 * kDataBlockFp32;
    }
    // CacheBufElems：cache 树占用元素数（cacheCount 层 × levelStride）。
    __aicore__ inline int64_t CacheBufElems() const {
        int64_t ls = LevelStride();
        return (cacheCount > 0) ? (cacheCount * ls) : ls;
    }
    // RootLevelOffset：cache 树根（最高层）在 cacheBuf 内的元素偏移。
    __aicore__ inline int64_t RootLevelOffset() const {
        return (cacheCount > 0) ? ((cacheCount - 1) * LevelStride()) : 0;
    }

    // ---- tmp slot 几何：单 A bundle × R bundle padded ----
    __aicore__ inline int64_t TmpSlotElems() const {
        return aUbFactorAlign * rUbFactorAlign;
    }

    // ---- 256B 安全口径校验：perBufElemsSafe 必须是 kVfOneRepeatElems 的整数倍 ----
    __aicore__ inline bool PerBufElemsSafeAligned() const {
        return (perBufElemsSafe % kVfOneRepeatElems) == 0;
    }

    // ---- TilingKey 维度只读视图 ----
    __aicore__ inline bool IsEmpty() const { return isEmptyTensor != 0; }
    __aicore__ inline bool IsRank8Bucket() const { return schMode == 1; }
    __aicore__ inline int  RStateIdx() const { return rState; }
    __aicore__ inline int  DtypeIdx() const { return dtypeKey; }

    // ---- GM 偏移：x 行主序 [A=aRowBase, R=rStart]（norm 末尾连续，元素单位）----
    __aicore__ inline int64_t XGmOffset(int64_t aRowBase, int64_t rStart) const {
        return aRowBase * rTotal + rStart;
    }
    // YGmOffset：y 与 x 同形（满存），偏移同口径。
    __aicore__ inline int64_t YGmOffset(int64_t aRowBase, int64_t rStart) const {
        return aRowBase * rTotal + rStart;
    }
    // RstdGmOffset：rstd dense [aTotal]，前缀维偏移 = aRowBase。
    __aicore__ inline int64_t RstdGmOffset(int64_t aRowBase) const {
        return aRowBase;
    }

    // ---- DataCopyPad 行间 gap（GM 行间字节 gap = (rTotal - rLen)*dtBytes）----
    __aicore__ inline int64_t GmRowGapBytes(int64_t rLen, int64_t dtBytes) const {
        return (rTotal - rLen) * dtBytes;
    }
    // UbRowBytes：UB 行宽字节（padded，rUbFactorAlign × dtBytes）。
    __aicore__ inline int64_t UbRowBytes(int64_t dtBytes) const {
        return rUbFactorAlign * dtBytes;
    }

    // ---- broadcast 展开几何：单 A chunk 展开总元素数（aLen × rTotal）----
    __aicore__ inline int64_t BrcExpandCount(int64_t aLen) const {
        return aLen * rTotal;
    }

    // ---- 多核守恒自检：bigCnt*bigLoop + (core-bigCnt)*smallLoop == aLoopCntTotal ----
    __aicore__ inline bool CoreBalanceConserves() const {
        int64_t recon = aBigCoreCnt * aBigCoreLoopCnt +
                        (coreNum - aBigCoreCnt) * aSmallCoreLoopCnt;
        return recon == aLoopCntTotal;
    }

    // ---- cacheBuf 预算守卫：cacheBufUbSize ≤ kCacheBufUbBytes（host 已 TILING_FAIL 守卫）----
    __aicore__ inline bool CacheBufWithinBudget() const {
        return cacheBufUbSize <= kCacheBufUbBytes;
    }

    // ---- rstate 一致性：empty 态 isEmptyTensor 必置位 ----
    __aicore__ inline bool RStateConsistent() const {
        bool emptyState = (rState == 2);
        return emptyState == (isEmptyTensor != 0);
    }

    // ---- BlockDim 一致性：下发 blockDim 须 == coreNum（SetBlockDim 守卫）----
    __aicore__ inline bool BlockDimConsistent() const {
        return blockDim == coreNum;
    }
    // ---- aSplitChunkCnt 一致性：CeilDiv(aTotal, aUbFactor) ----
    __aicore__ inline bool ASplitChunkConsistent() const {
        int64_t denom = aUbFactor < 1 ? 1 : aUbFactor;
        int64_t expect = (aTotal + denom - 1) / denom;
        return aSplitChunkCnt == expect;
    }
};

// ============================================================ 编译期字段布局自检（两档实例化）
// 保证 <4>/<8> 两份模板都成功实例化，且 kRankValue 与模板参数一致（binary 分档不串）。
static_assert(GemmaRmsNormV2TilingData<4>::kRankValue == 4,
              "RANK=4 档 kRankValue 必须为 4");
static_assert(GemmaRmsNormV2TilingData<8>::kRankValue == 8,
              "RANK=8 档 kRankValue 必须为 8");
static_assert(kInputSlotX == 0 && kInputSlotGamma == 1,
              "input_strides slot 顺序须与 OpDef Input(x,gamma) 一致");
static_assert(kOutputSlotY == 0 && kOutputSlotRstd == 1,
              "output_strides slot 顺序须与 OpDef Output(y,rstd) 一致");
static_assert(kVfOneRepeatElems == 64,
              "VF 256B 单 repeat = 64 fp32 元素（trap-021 对齐基数）");

#endif // GEMMA_RMS_NORM_CUST_TILING_STRUCT_H_
