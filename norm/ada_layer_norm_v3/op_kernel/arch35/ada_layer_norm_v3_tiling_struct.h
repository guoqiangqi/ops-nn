/* ada_layer_norm_v3_tiling_struct.h — Kernel 侧 TilingData POD 定义（Phase 5 developer 产物）
 *
 * 复合算子 ada_layer_norm_v3（OP_TYPE=AdaLayerNormV3）｜ class=broadcast+reduce（reduce-first）
 * 平台：Ascend 950PR / arch35（DAV_3510）。
 *
 * 与 tiling/ada_layer_norm_v3_tiling.h 的 AdaLayerNormV3TilingData<kRank> 字段一一对应
 * （host 侧 ComputeTiling 填值，GET_TILING_DATA_WITH_STRUCT 在 kernel 侧反序列化）。
 *
 * ── 算子配置常量集中声明（BRC.H13 禁魔数；kernel/apt 引用 kMaxInputSlots/kMaxOutputSlots/kPhysNodes）──
 *   N_IN  = 5（x, weightOpt, biasOpt, scale, shift）；weight/bias 可选（缺省 1/0）。
 *   N_OUT = 1（out）。
 *   P     = 6（design/02-physical.md physical_slots=6 = NUM_F(5) + NUM_S(1)；fp16/bf16 +1 cast temp）。
 *
 * ── TilingData template<int64_t kRank>（BRC.H12 模板分档 <4>/<8> 两份独立类型，禁 kRankMax padding）──
 *   RANK 进 C++ 模板维（apt.cpp 入口实例化），dtype 走 DTYPE_X，RSTATE 三 bool 走 TilingKey。
 */
#ifndef ADA_LAYER_NORM_CUST_TILING_STRUCT_H_
#define ADA_LAYER_NORM_CUST_TILING_STRUCT_H_

#include <cstdint>

// ── 双重角色守卫（Phase5→6 衔接）：本头是 TilingData POD 唯一真值源，被 kernel（device）与
//    op_host tiling_arch35.cpp（host）共同 include。下方派生量辅助函数带 __aicore__（device 限定符），
//    host 编译器不识别该宏。host 场景（无 device 编译宏）下把 __aicore__ 退化为空，使辅助函数
//    成为普通 inline host 函数（POD 序列化只用结构体，辅助函数 host 侧不调用、退化无害）。──
#if !defined(__aicore__)
#define __aicore__
#endif

// ── 算子配置常量集中声明区（BRC.H13：禁内嵌魔数；新算子衍生时只改这 3 行）──
constexpr int64_t kMaxInputSlots  = 5;   // OpDef Input 数：x / weightOpt / biasOpt / scale / shift
constexpr int64_t kMaxOutputSlots = 1;   // OpDef Output 数：out
constexpr int64_t kPhysNodes      = 6;   // design/02-physical.md physical_slots（P_peak，fp32-only）

// 归一化后 pattern 最大轴数（去 1 / 合轴 / 补 R 后；x rank ≤ 8 → AR 最多含外层 A 轴）。
constexpr int32_t MAX_PATTERN_RANK = 9;

// dtype 编码（与 host tiling DType / OpDef DataType 注册一一对应）。
enum class AdaDtypeKey : int32_t { FP32 = 0, FP16 = 1, BF16 = 2 };

// RSTATE 复合 5 态（templateType / isEmptyTensor / isTailR 三 bool 的合法组合）。
enum class AdaRState : int32_t {
    NORMAL_N = 0,   // {templateType=0, isEmptyTensor=0, isTailR=0} 奇数轴 RA（本算子不可达，TPL_SEL 编译期保留）
    NORMAL_T = 1,   // {0,0,1} normal 偶数轴 AR（本算子 Pattern=AR 主路径）
    EMPTY_E  = 2,   // {0,1,0} 空 tensor（isTailR 坍缩单态）
    GROUP_N  = 3,   // {1,0,0} group isTailR=0
    GROUP_T  = 4,   // {1,0,1} group isTailR=1
};

template <int64_t kRank>
struct AdaLayerNormV3TilingData {
    // ─── pattern 描述（4 步归一化后；axisType[i] 由位置 i 奇偶决定：偶→A / 奇→R）───
    int32_t axisNum = 0;
    int64_t axisShape[MAX_PATTERN_RANK] = {0};    // 合轴后每根轴 size，未用位置填 1
    int64_t axisStride[MAX_PATTERN_RANK] = {0};   // 每根轴 GM stride（按 element）

    // ─── 多核切分（fused-A 线性分核；PR4488 后用 aLoopCntTotal 计数，旧切轴下标字段已废弃）───
    int64_t blockDim = 0;            // = usedCoreNum
    int64_t aLoopCntTotal = 0;       // ∏(outer A) × aSplitChunkCnt（fused-A 线性分核总迭代）
    int64_t aSplitChunkCnt = 0;      // CeilDiv(axisShape[aSplitAxisIdx], aUbFactor)
    int64_t aSmallCoreLoopCnt = 0;   // 小核每核迭代数
    int32_t aBigCoreCnt = 0;         // 大核数 = aLoopCntTotal % blockDim
    int64_t aBigCoreLoopCnt = 0;     // 大核每核迭代数
    int32_t usedCoreNum = 0;         // 实际启用核数

    // ─── UB 切分（双值字段 §6：actual + align 并行存）───
    int32_t aSplitAxisIdx = 0;
    int32_t rSplitAxisIdx = 0;
    int64_t aUbFactor = 0;
    int64_t aUbFactorAlign = 0;
    int64_t rUbFactor = 0;           // actual valid R count（CopyOut blockCount / DataCopyPad blockLen）
    int64_t rUbFactorAlign = 0;      // padded R count（UB 步距 / ReduceSum srcShape inner）
    int64_t innerAProd = 0;
    int64_t innerAProdAlign = 0;
    int64_t innerRProd = 0;
    int64_t innerRProdAlign = 0;

    // ─── bisection cache tree（needs_bisection=true）───
    int64_t rLoopCntTotal = 0;
    int64_t bisectionPos = 0;        // FindNearestPower2(rLoopCntTotal)（host/kernel 同源 trap-018）
    int64_t bisectionTail = 0;
    int64_t cacheCount = 0;          // CalLog2(bisectionPos)+1（floor log）

    // ─── group 模板专属（templateType=1，R 跨核 2D 分核）───
    int64_t rGroupCnt = 0;           // R 跨核 group 数（normal 时 = 1）
    int64_t rGroupLoopCnt = 0;

    // ─── post_op / 标量（host 预算入 fp32 字段）───
    float invH = 0.0f;               // 1/H = invRTotal（mean = sumX × invH，post_op=mul_invRTotal）
    float eps = 0.0f;                // epsilon（rstd = rsqrt(var + eps)）

    // ─── shape 元信息 ───
    int64_t aTotal = 0;              // A 轴总长 = ∏(B·S)
    int64_t rTotal = 0;              // R 轴总长 = H
    int64_t hasWeight = 0;           // affine: weight 是否存在（缺省=全1）
    int64_t hasBias = 0;             // affine: bias 是否存在（缺省=全0）

    // ─── UB buffer 字节数（host 预算下发，kernel 据此 InitBuffer）───
    int64_t preReduceUbSize = 0;     // preInBuf 单路（x 流式载入落点，DB=2 ping-pong 取单路字节）
    int64_t postReduceUbSize = 0;    // outBuf / 统计量小张量
    int64_t tmpBufUbSize = 0;        // tmpBuf 单半（主/尾各一半，kernel 内 ×2 双半）
    int64_t cacheBufUbSize = 0;      // cacheBuf 固定 16 KB（bisection 缓存树根）

    // ─── 仿射相位 H 分段（大 H 支持：仿射相位沿 H 分段，每段重载参数切片，mean/rstd 标量跨段复用）───
    //   affineSliceLen = hSlice（能装进 UB 的最大 64 对齐段长，小 H 时 = H → 分段数 1 退化回原行为）。
    //   affineSliceCnt = ceil(H / affineSliceLen)。仿射 subBuf/outBuf/preIn 段均按 hSlice 定尺寸。
    int64_t affineSliceLen = 0;      // hSlice：仿射相位单段 H 长度（64 对齐）
    int64_t affineSliceCnt = 0;      // ceil(rTotal / affineSliceLen)

    // ─── 副输入 broadcast stride 预计算（broadcast H4：Per-input strides 入 TilingData，kernel 主循环禁重算）───
    //   input_strides[i][k]：第 i 个输入沿 pattern 第 k 轴的 broadcast stride（广播轴 = 0）。
    //   坐标系 01-semantics §0.3：mean/rstd H 轴=0；weight/bias B,S 轴=0；scale/shift S 轴=0。
    int64_t input_strides[kMaxInputSlots][kRank] = {{0}};
    int64_t input_shapes[kMaxInputSlots][kRank]  = {{0}};

    // ─── 编码维度（落 TilingKey；冗余存便于 kernel 读）───
    int32_t templateType = 0;        // 0=normal / 1=group
    int32_t rState = 0;              // AdaRState 复合 5 态
    int32_t dtypeKey = 0;            // AdaDtypeKey
    int32_t rankKey = 0;             // 4 或 8

    // ─── workspace ───
    uint64_t workspaceSize = 0;      // normal: GetLibApiWorkSpaceSize()；group: rGroupCnt*aTotal*4 + lib
};

/* ──────────────────────────────────────────────────────────────────────────
 * 派生量 / 一致性辅助（kernel 侧复用，避免在 Process 主循环重复推导；非魔数化）。
 *   这些是 TilingData POD 的只读派生视图：把 design/03-budget §1 与 02-physical §9.4 的
 *   字节↔元素换算、双平面布局、bisection 步进等集中成命名表达式，kernel Init 一次性取用。
 * ────────────────────────────────────────────────────────────────────────── */

// per_buf 元素数（fp32 配额恒 ÷4，design/03-budget §1.2 strictest_dtype_perbuf）。
inline __aicore__ int64_t TilingPerBufElems(int64_t perBufBytes)
{
    return perBufBytes / static_cast<int64_t>(sizeof(float));
}

// tmpBuf 单半元素数（主/尾各一半，design §9.4 NUM_S 不变式：S 槽物理大小 == F 槽）。
inline __aicore__ int64_t TilingTmpSlotElems(int64_t tmpBufUbSize)
{
    return tmpBufUbSize / static_cast<int64_t>(sizeof(float));
}

// cacheBuf 元素数（bisection 缓存树根，16KB / 4 = 4096 fp32；sumX 树 + sumSq 树各占一半）。
inline __aicore__ int64_t TilingCacheElems(int64_t cacheBufUbSize)
{
    return cacheBufUbSize / static_cast<int64_t>(sizeof(float));
}

// A bundle lane 数（每层缓存树 / 统计量的 A 维元素数 = aUbFactorAlign × innerAProdAlign）。
template <int64_t kRank>
inline __aicore__ int64_t TilingLaneN(const AdaLayerNormV3TilingData<kRank>* td)
{
    return td->aUbFactorAlign * td->innerAProdAlign;
}

// 单 tile 全量 UB 元素数（aUbFactorAlign × innerAProdAlign × rUbFactorAlign × innerRProdAlign）。
template <int64_t kRank>
inline __aicore__ int64_t TilingTileElems(const AdaLayerNormV3TilingData<kRank>* td)
{
    return td->aUbFactorAlign * td->innerAProdAlign * td->rUbFactorAlign * td->innerRProdAlign;
}

// 32B 对齐（fp32 8-lane）的 levelStride（缓存树每层步距）。
inline __aicore__ int64_t TilingLevelStride(int64_t laneN)
{
    constexpr int64_t kBlkF32 = 32 / static_cast<int64_t>(sizeof(float));  // = 8
    return (laneN + kBlkF32 - 1) / kBlkF32 * kBlkF32;
}

// 是否 group 模板（templateType==1）。
template <int64_t kRank>
inline __aicore__ bool TilingIsGroup(const AdaLayerNormV3TilingData<kRank>* td)
{
    return td->templateType == 1;
}

// 是否空 tensor（rState==EMPTY_E）。
template <int64_t kRank>
inline __aicore__ bool TilingIsEmpty(const AdaLayerNormV3TilingData<kRank>* td)
{
    return td->rState == static_cast<int32_t>(AdaRState::EMPTY_E);
}

// 是否 tailR（Pattern=AR；rState ∈ {NORMAL_T, GROUP_T}）。
template <int64_t kRank>
inline __aicore__ bool TilingIsTailR(const AdaLayerNormV3TilingData<kRank>* td)
{
    return (td->rState == static_cast<int32_t>(AdaRState::NORMAL_T)) ||
           (td->rState == static_cast<int32_t>(AdaRState::GROUP_T));
}

// dtype 字节宽（搬运字节宽，CopyIn 落点按原 dtype；fp32=4 / fp16,bf16=2）。
template <int64_t kRank>
inline __aicore__ int64_t TilingDtypeBytes(const AdaLayerNormV3TilingData<kRank>* td)
{
    return (td->dtypeKey == static_cast<int32_t>(AdaDtypeKey::FP32)) ? 4 : 2;
}

/* ──────────────────────────────────────────────────────────────────────────
 * 静态布局校验（编译期 static_assert，防字段错位 / 维度档误用）。
 *   RANK 模板分档 <4>/<8> 两份独立类型；input_strides/input_shapes 按 kRank 维。
 * ────────────────────────────────────────────────────────────────────────── */
static_assert(kMaxInputSlots == 5, "OpDef Input 数应为 5（x/weight/bias/scale/shift）");
static_assert(kMaxOutputSlots == 1, "OpDef Output 数应为 1（out）");
static_assert(kPhysNodes == 6, "design/02-physical physical_slots 锚点应为 6（P_peak fp32-only）");
static_assert(MAX_PATTERN_RANK == 9, "归一化 pattern 最大轴数 9（x rank ≤ 8 + 补 R 增广）");

// RANK=4 档：input_strides[5][4] / input_shapes[5][4]，TilingData<4> ≈ 120 int64。
static_assert(sizeof(AdaLayerNormV3TilingData<4>) > 0, "TilingData<4> 必须可实例化");
// RANK=8 档：input_strides[5][8] / input_shapes[5][8]，TilingData<8> ≈ 228 int64。
static_assert(sizeof(AdaLayerNormV3TilingData<8>) > sizeof(AdaLayerNormV3TilingData<4>),
              "TilingData<8> 应大于 <4>（模板分档独立类型，禁 kRankMax padding 单类型）");

// dtype 枚举值与 host tiling DType 一一对应（fp32=0 / fp16=1 / bf16=2）。
static_assert(static_cast<int32_t>(AdaDtypeKey::FP32) == 0, "fp32 dtypeKey 应为 0");
static_assert(static_cast<int32_t>(AdaDtypeKey::FP16) == 1, "fp16 dtypeKey 应为 1");
static_assert(static_cast<int32_t>(AdaDtypeKey::BF16) == 2, "bf16 dtypeKey 应为 2");

// RSTATE 5 态编码（normal-n=0 / normal-t=1 / empty-e=2 / group-n=3 / group-t=4）。
static_assert(static_cast<int32_t>(AdaRState::NORMAL_N) == 0, "RSTATE normal-n 应为 0");
static_assert(static_cast<int32_t>(AdaRState::NORMAL_T) == 1, "RSTATE normal-t 应为 1");
static_assert(static_cast<int32_t>(AdaRState::EMPTY_E) == 2, "RSTATE empty-e 应为 2");
static_assert(static_cast<int32_t>(AdaRState::GROUP_N) == 3, "RSTATE group-n 应为 3");
static_assert(static_cast<int32_t>(AdaRState::GROUP_T) == 4, "RSTATE group-t 应为 4");

/* ──────────────────────────────────────────────────────────────────────────
 * 副输入语义索引（input_strides_ / input_shapes_ 的逻辑下标，集中命名，禁 kernel 内魔数下标）。
 *   坐标系 01-semantics §0.3：mean/rstd 是中间量（不在 input 槽），副输入仅 weight/bias/scale/shift。
 *   下标 0=x（主输入，无广播），1=weight，2=bias，3=scale，4=shift。
 * ────────────────────────────────────────────────────────────────────────── */
enum class AdaSubInputIdx : int32_t {
    X      = 0,   // 主输入 x（满载，无广播）
    WEIGHT = 1,   // weight [H]：B,S 前缀广播（input_strides B,S 轴 = 0）
    BIAS   = 2,   // bias   [H]：B,S 前缀广播
    SCALE  = 3,   // scale  [B,1,H]：S 轴广播（input_strides S 轴 = 0）
    SHIFT  = 4,   // shift  [B,1,H]：S 轴广播
};

// 取第 i 个输入沿 pattern 第 k 轴的 broadcast stride（广播轴 = 0）；kernel Init 镜像后只读。
template <int64_t kRank>
inline __aicore__ int64_t TilingInputStride(const AdaLayerNormV3TilingData<kRank>* td,
                                            AdaSubInputIdx which, int32_t axisK)
{
    const int32_t i = static_cast<int32_t>(which);
    if (i < 0 || i >= static_cast<int32_t>(kMaxInputSlots)) {
        return 0;
    }
    if (axisK < 0 || axisK >= static_cast<int32_t>(kRank)) {
        return 0;
    }
    return td->input_strides[i][axisK];
}

// 取第 i 个输入沿 pattern 第 k 轴的逻辑 shape（广播轴对齐后 = 1）。
template <int64_t kRank>
inline __aicore__ int64_t TilingInputShape(const AdaLayerNormV3TilingData<kRank>* td,
                                           AdaSubInputIdx which, int32_t axisK)
{
    const int32_t i = static_cast<int32_t>(which);
    if (i < 0 || i >= static_cast<int32_t>(kMaxInputSlots)) {
        return 1;
    }
    if (axisK < 0 || axisK >= static_cast<int32_t>(kRank)) {
        return 1;
    }
    return td->input_shapes[i][axisK];
}

// group Phase2 workspace 字节数（rGroupCnt × 2 × aTotal × sizeof(float)：sumX 区 + sumSq 区）。
template <int64_t kRank>
inline __aicore__ int64_t TilingGroupWsElems(const AdaLayerNormV3TilingData<kRank>* td)
{
    return td->rGroupCnt * 2 * td->aTotal;
}

// bisection 主段步进（Phase A 主块 i 与尾块 i+bisectionPos 配对）。
template <int64_t kRank>
inline __aicore__ int64_t TilingBisectionPairStep(const AdaLayerNormV3TilingData<kRank>* td)
{
    return td->bisectionPos;
}

// 归约相位单 R chunk 的 GM 步进（rSplit 轴 stride × rUbFactor）。
template <int64_t kRank>
inline __aicore__ int64_t TilingRChunkGmStep(const AdaLayerNormV3TilingData<kRank>* td)
{
    return td->axisStride[td->rSplitAxisIdx] * td->rUbFactor;
}

// 多核 [aLoopStart, aLoopEnd) 解码（大小核均衡；blockIdx < aBigCoreCnt 多 1 tile）。
template <int64_t kRank>
inline __aicore__ void TilingDecodeCoreRange(const AdaLayerNormV3TilingData<kRank>* td,
                                             int64_t blockIdx, int64_t* aStart, int64_t* aEnd)
{
    if (blockIdx < static_cast<int64_t>(td->aBigCoreCnt)) {
        *aStart = blockIdx * td->aBigCoreLoopCnt;
        *aEnd = *aStart + td->aBigCoreLoopCnt;
    } else {
        *aStart = static_cast<int64_t>(td->aBigCoreCnt) * td->aBigCoreLoopCnt +
                  (blockIdx - static_cast<int64_t>(td->aBigCoreCnt)) * td->aSmallCoreLoopCnt;
        *aEnd = *aStart + td->aSmallCoreLoopCnt;
    }
}

#endif  // ADA_LAYER_NORM_CUST_TILING_STRUCT_H_
