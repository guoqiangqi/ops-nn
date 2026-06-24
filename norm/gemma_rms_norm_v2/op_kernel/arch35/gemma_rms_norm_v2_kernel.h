/* gemma_rms_norm_v2 — Kernel 类（arch35 / RegBase / NpuArch=3510）。
 *
 * 复合算子 class=broadcast+reduce，节点序 reduce-first（A1 硬约束）：
 *   reduce 相位（S1 Square→S2 ReduceSum→S3 Mean·1/n→S4 AddEps→S5 Rsqrt）产出 rstd，
 *   再 broadcast 相位（S6 BroadcastMul→S7 Gamma+1→S8 AffineMul→S9 CastOut）展开得 y。
 *
 *   y_i  = (1/Rms(x)) · x_i · (1 + gamma_i)
 *   Rms(x) = sqrt( mean_{norm}(x_i²) + epsilon )
 *   rstd = 1/Rms(x)  （FP32 恒定输出）
 *
 * 真实参考模板（patterns.md 唯一指定，本文件据其翻译 API/算法，非凭记忆）：
 *   - reduce 链路（cache tree / needs_bisection=true / CastSquareVf / DoCachingVf / ReduceSum AR）：
 *     reduction 范式 euclidean_norm.h（mean-of-square 同族，identity=0.0f）。
 *   - broadcast 链路（NDDMA replicate srcStride=0 / GetCoreRange / FlatToEffectiveCoord / ScaleAffineVf）：
 *     broadcast 范式 adam_apply_one_assign_kernel.h。
 *
 * ⚠ 用户硬约束（错即 phase5 FAIL）：
 *   - 全 TBuf<TPosition::VECCALC> 单缓冲 + 手动 SetFlag/WaitFlag；禁队列式分配/入队/出队/缓冲翻倍机制。
 *     （reuse_slot xInBuf 为 2 块 TBuf 手开 ping-pong，DB=2；其余单缓冲。参考代码的队列模式已翻译为 TBuf。）
 *   - 禁 DAG 自动模板头；手写 arch35 kernel。
 *   - fill_value 绝不写死 0 —— 以 Reducer::identity 表达（mean identity = 0.0f，fill_value_semantics H1）。
 *   - Cast 落点 route_by_owner（cast_placement X2）：reduce 步 x Cast 入 VF（Reg::Cast+DIST_UNPACK_B16）；
 *     broadcast 步 gamma/y Cast 走 VF 链外 AscendC::Cast（bf16 CAST_RINT）。
 *
 * 8 物理槽（02-physical §4.2 / 03-budget physical_slots=8）：
 *   B0=cacheBuf_  B1=tmpBuf_[0]  B2=tmpBuf_[1]  B3a/B3b=xInBuf_[0/1](reuse_slot DB=2)
 *   B4=rstdOutBuf_  B5=rstdBrcBuf_(NUM_S)  B6=gammaInBuf_(NUM_S)  B7=yOutBuf_
 */
#ifndef GEMMA_RMS_NORM_CUST_KERNEL_H_
#define GEMMA_RMS_NORM_CUST_KERNEL_H_

#include "kernel_operator.h"
#include "gemma_rms_norm_v2_tiling_struct.h"
#include "gemma_rms_norm_v2_struct.h"

using namespace AscendC;   // H14：kernel.h 顶部声明（禁 AscendC::Reg:: 等显式前缀写法）

namespace NsGemmaRmsNormV2 {

// ════════════════════════════════════════════════════════════════════════════
// 常量
// ════════════════════════════════════════════════════════════════════════════
constexpr uint32_t kVlBytes   = 256;                      // VL = 256B
constexpr uint32_t kRepF32    = kVlBytes / sizeof(float); // = 64 元素/repeat（fp32）
constexpr uint16_t kRepF32U   = static_cast<uint16_t>(kRepF32);
constexpr uint32_t kBlockBytes = 32;                            // 32B datablock
constexpr uint32_t kBlockF32  = kBlockBytes / sizeof(float);    // = 8（fp32 block 对齐）

// b16→fp32 Cast trait（CAST_NONE 扩精度）。⚠ 必须 **namespace 作用域** constexpr：
//   Reg::Cast 的 `const CastTrait& trait` 非类型模板参数要求外部/静态链接，函数局部 constexpr 不可作模板实参。
constexpr AscendC::Reg::CastTrait kCastB16ToFp32{
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_NONE};

// ════════════════════════════════════════════════════════════════════════════
// VF 函数前向声明（asc_vf_call 目标；__simd_vf__ 内 Reg::* 寄存器版指令）
//   命名按本算子计算图实际链式形态（02-physical §5 VF 清单），非套通用 MulAddVF/SqrtAddVF。
// ════════════════════════════════════════════════════════════════════════════
template <typename T>
__simd_vf__ inline void SquareReduceVf(
    __ubuf__ float* dstAddr, __ubuf__ T* srcAddr, uint32_t count, uint16_t repeatTimes);

__simd_vf__ inline void ClearChunkExtensionVf(
    __ubuf__ float* dstAddr, uint32_t aBundle, uint32_t startInner,
    uint32_t paddedInner, uint16_t repPerRow);

__simd_vf__ inline void ClearPadVf(
    __ubuf__ float* dstAddr, uint32_t aBundle, uint32_t validInner,
    uint32_t paddedInner, uint16_t repPerRow);

__simd_vf__ inline void ClearCacheTreeVf(
    __ubuf__ float* dstAddr, uint32_t count, uint16_t repeatTimes);

__simd_vf__ inline void MergeTmpBufVf(
    __ubuf__ float* dstAddr, __ubuf__ float* srcAddr, uint32_t count, uint16_t repeatTimes);

__simd_vf__ inline void UpdateCacheVf(
    __ubuf__ float* cacheAddr, __ubuf__ float* srcAddr, uint16_t cacheID,
    uint32_t levelStride, uint32_t laneN, uint16_t repeatTimes);

__simd_vf__ inline void RmsRsqrtVf(
    __ubuf__ float* dstAddr, __ubuf__ float* rootAddr, float invRTotal,
    float epsilon, uint32_t laneN, uint16_t repeatTimes);

template <typename T>
__simd_vf__ inline void ScaleAffineVf(
    __ubuf__ float* dstAddr, __ubuf__ float* xAddr, __ubuf__ float* rstdBrcAddr,
    __ubuf__ float* gammaBrcAddr, uint32_t count, uint16_t repeatTimes);

// ════════════════════════════════════════════════════════════════════════════
// Kernel 类
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, int64_t RANK, bool isTailR>
class GemmaRmsNormV2Kernel {
public:
    using D_T = DType;
    using ComputeT = float;

    static constexpr bool kIsFp32 = std::is_same_v<D_T, float>;
    static constexpr bool kIsB16  = (sizeof(D_T) == 2);   // fp16 / bf16
    static constexpr bool kNeedCast = !kIsFp32;
    // NDDMA 展开维上界（adam 同口径）：RANK≤5 一次 DataCopy 覆盖，否则外层 host for 折叠
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;

    // 物理槽编号（02-pseudo buffer 编号 B0-B7；reuse_slot xInBuf 2 块 ping-pong）
    static constexpr int64_t P = kPhysNodes;              // = 8（H13 命名化）

    __aicore__ inline GemmaRmsNormV2Kernel() {}

    __aicore__ inline void Init(GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
                                const GemmaRmsNormV2TilingData<RANK>* td);
    __aicore__ inline void Process();

private:
    // ─── reduce 相位 helper ───
    __aicore__ inline void DoOneAChunk(int64_t aRowBase, int64_t aLen);
    __aicore__ inline void CopyInRChunk(int64_t aRowBase, int64_t aLen, int64_t rChunkIdx,
                                        int xinSlot, int64_t& rLenOut);
    __aicore__ inline void CastSquareToTmp(int xinSlot, uint32_t tmpSlot);
    // ─── broadcast 相位 helper ───
    __aicore__ inline void BroadcastExpandAndStore(const int64_t* coord, int64_t aLen, int64_t aRowBase);
    __aicore__ inline void CopyInBrc(const int64_t* coord, int inputIdx, int slotBufIdx, int64_t aLen,
                                     int64_t rStart, int64_t rChunkLen);
    // ─── cache tree 工具 ───
    __aicore__ inline uint16_t GetCacheID(int64_t idx) const;
    __aicore__ inline int64_t  FindNearestPower2(int64_t v) const;
    __aicore__ inline int64_t  CalLog2(int64_t v) const;
    __aicore__ inline int64_t  RLenOfChunk(int64_t rChunkIdx) const;

    // ─── tilingdata 镜像 ───
    int64_t coreNum_ = 0;
    int64_t aLoopCntTotal_ = 0;
    int64_t aBigCoreLoopCnt_ = 0;
    int64_t aSmallCoreLoopCnt_ = 0;
    int64_t aBigCoreCnt_ = 0;
    int64_t aSplitChunkCnt_ = 0;
    int64_t aUbFactor_ = 0;
    int64_t aUbFactorAlign_ = 0;
    int64_t rUbFactor_ = 0;
    int64_t rUbFactorAlign_ = 0;
    int64_t rLoopCntTotal_ = 0;
    int64_t bisectionPos_ = 0;
    int64_t bisectionTail_ = 0;
    int64_t cacheCount_ = 0;
    int64_t aTotal_ = 0;
    int64_t rTotal_ = 0;
    int64_t mPrefix_ = 0;
    float   invRTotal_ = 0.0f;
    float   epsilon_ = 0.0f;
    int     isEmptyTensor_ = 0;
    // per-input strides（broadcast §5：预计算入 TilingData，主循环禁重算）
    int64_t xStride_[RANK]     = {0};
    int64_t gammaStride_[RANK] = {0};
    int64_t rstdStride_[RANK]  = {0};
    int64_t yStride_[RANK]     = {0};

    // 每槽元素数（tmp slot / cache）
    int64_t tmpSlotElems_  = 0;
    int64_t cacheBufElems_ = 0;
    int64_t levelStride_   = 0;   // CeilAlign(aUbFactorAlign, 8)（cache 每层 32B 对齐）

    // EventID（E1：reduce style A 串行共享少量 ID + broadcast 反向同步；同硬件事件类型并发 ≤8/类）
    int32_t evMTE2_V_   = 0;
    int32_t evV_MTE3_   = 0;
    int32_t evV_MTE2_   = 0;
    int32_t evMTE3_MTE2_ = 0;        // 跨 A chunk 反向（上轮 y CopyOut → 下轮 x CopyIn 覆写前）
    int32_t evMTE3_MTE2Intra_ = 0;   // intra-chunk 反向（5R HIGH 修复：P16 rstd GM 写 → P18 rstd GM 读回）

    // ─── GM ───
    GlobalTensor<D_T> xGm_;       // inputs[0]
    GlobalTensor<D_T> gammaGm_;   // inputs[1]
    GlobalTensor<D_T> yGm_;       // outputs[0]
    GlobalTensor<float> rstdGm_;  // outputs[1]（FP32 恒定）

    // ─── UB（全 TBuf<VECCALC> 单缓冲；xInBuf_ 2 块 ping-pong = DB=2）───
    TPipe pipe_;
    TBuf<TPosition::VECCALC> cacheBuf_;     // B0
    TBuf<TPosition::VECCALC> tmpBuf_;        // B1+B2（2 slot 主+尾，单块开 2×tmpSlot 字节）
    TBuf<TPosition::VECCALC> xInBuf_[2];     // B3a/B3b reuse_slot DB=2 手开 ping-pong
    TBuf<TPosition::VECCALC> rstdOutBuf_;    // B4（reduce 根 / rstd，分叉 CopyOut + S6 src）
    TBuf<TPosition::VECCALC> rstdBrcBuf_;    // B5 NUM_S（rstd_bro NDDMA replicate 落点）
    TBuf<TPosition::VECCALC> gammaInBuf_;    // B6 NUM_S（gamma_f32 NDDMA replicate 落点）
    TBuf<TPosition::VECCALC> yOutBuf_;       // B7（t1/y_f32/y 汇合输出）

    // NDDMA 参数（broadcast：rstd 沿 norm 维 / gamma 沿前缀维，srcStride=0 replicate）。
    MultiCopyParams<float, ND> nddmaRstd_;
    MultiCopyParams<float, ND> nddmaGamma_;
};

// ════════════════════════════════════════════════════════════════════════════
// 工具函数
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline int64_t GemmaRmsNormV2Kernel<DType, RANK, isTailR>::FindNearestPower2(int64_t v) const
{
    if (v <= 1) {
        return 1;
    }
    int64_t p = 1;
    while ((p << 1) <= v) {
        p <<= 1;
    }
    return p;   // ≤ v 的最大 2 幂（host/kernel 同源 trap-018）
}

template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline int64_t GemmaRmsNormV2Kernel<DType, RANK, isTailR>::CalLog2(int64_t v) const
{
    int64_t r = 0;
    while (v > 1) {
        v >>= 1;
        ++r;
    }
    return r;   // ⌊log2 v⌋
}

template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline uint16_t GemmaRmsNormV2Kernel<DType, RANK, isTailR>::GetCacheID(int64_t idx) const
{
    const uint64_t v = static_cast<uint64_t>(idx);
    return static_cast<uint16_t>(AscendC::ScalarGetCountOfValue<1>(v ^ (v + 1)) - 1);
}

template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline int64_t GemmaRmsNormV2Kernel<DType, RANK, isTailR>::RLenOfChunk(int64_t rChunkIdx) const
{
    const int64_t start = rChunkIdx * rUbFactor_;
    return (start + rUbFactor_ > rTotal_) ? (rTotal_ - start) : rUbFactor_;
}

// ════════════════════════════════════════════════════════════════════════════
// Init
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline void GemmaRmsNormV2Kernel<DType, RANK, isTailR>::Init(
    GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
    const GemmaRmsNormV2TilingData<RANK>* td)
{
    coreNum_          = td->coreNum;
    aLoopCntTotal_    = td->aLoopCntTotal;
    aBigCoreLoopCnt_  = td->aBigCoreLoopCnt;
    aSmallCoreLoopCnt_= td->aSmallCoreLoopCnt;
    aBigCoreCnt_      = td->aBigCoreCnt;
    aSplitChunkCnt_   = td->aSplitChunkCnt;
    aUbFactor_        = td->aUbFactor;
    aUbFactorAlign_   = td->aUbFactorAlign;
    rUbFactor_        = td->rUbFactor;
    rUbFactorAlign_   = td->rUbFactorAlign;
    rLoopCntTotal_    = td->rLoopCntTotal;
    bisectionPos_     = td->bisectionPos;
    bisectionTail_    = td->bisectionTail;
    cacheCount_       = td->cacheCount;
    aTotal_           = td->aTotal;
    rTotal_           = td->rTotal;
    mPrefix_          = td->mPrefix;
    invRTotal_        = td->GetInvRTotal();   // 从 int64 位承载字段 bit-cast（修 Bug B float 字段传输破坏）
    epsilon_          = td->GetEpsilon();
    isEmptyTensor_    = td->isEmptyTensor;

    for (int64_t i = 0; i < RANK; ++i) {
        xStride_[i]     = td->xStride[i];
        gammaStride_[i] = td->gammaStride[i];
        rstdStride_[i]  = td->rstdStride[i];
        yStride_[i]     = td->yStride[i];
    }
    // 本算子 Pattern 恒 AR（单 A bundle = aTotal 行 / 单 R bundle = rTotal norm 元素，m≥1 保证不退化）：
    //   broadcast 展开为「aLen 行 × rTotal norm」二维块——gamma 沿 A 维 replicate（前缀维 stride=0）、
    //   rstd 沿 R 维 replicate（norm 维 stride=0）。无需还原完整 max_bro_shape，二维语义已足够（见 BroadcastExpandAndStore）。

    // bisection / cacheCount（host/kernel 同源 trap-018：FindNearestPower2 / CalLog2(pos)+1，禁 ⌈log2⌉+1）
    bisectionPos_  = FindNearestPower2(rLoopCntTotal_);
    bisectionTail_ = rLoopCntTotal_ - bisectionPos_;
    cacheCount_    = CalLog2(bisectionPos_) + 1;

    // levelStride：cache 每层 laneN(=aUbFactorAlign) 个 fp32，32B 对齐（AR 路径 CeilAlign 到 8）
    levelStride_ = (aUbFactorAlign_ + kBlockF32 - 1) / kBlockF32 * kBlockF32;

    // tmp slot 元素数 = 单 A bundle × R bundle padded（aUbFactorAlign × rUbFactorAlign，本算子 innerProd=1）
    tmpSlotElems_  = aUbFactorAlign_ * rUbFactorAlign_;
    // cache 占用 = cacheCount 层 × levelStride（≤ 16KB/4，host 已 TILING_FAIL 守卫）；ClearCacheTreeVf 据此清
    cacheBufElems_ = (cacheCount_ > 0) ? (cacheCount_ * levelStride_) : levelStride_;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(inputs[0]));
    gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(inputs[1]));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(outputs[0]));
    rstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outputs[1]));

    // ─── UB 全 TBuf 单缓冲分配（per_buf 永远按 fp32 4B；reuse_slot 2 块 ping-pong）───
    const int64_t perBufBytes = tmpSlotElems_ * static_cast<int64_t>(sizeof(float));
    pipe_.InitBuffer(cacheBuf_, kCacheBufUbBytes);              // B0 固定 16KB
    pipe_.InitBuffer(tmpBuf_, perBufBytes * 2);                  // B1+B2 主+尾（2 slot）
    pipe_.InitBuffer(xInBuf_[0], perBufBytes);                  // B3a reuse_slot DB=2
    pipe_.InitBuffer(xInBuf_[1], perBufBytes);                  // B3b reuse_slot DB=2
    pipe_.InitBuffer(rstdOutBuf_, perBufBytes);                 // B4
    pipe_.InitBuffer(rstdBrcBuf_, perBufBytes);                 // B5 NUM_S
    pipe_.InitBuffer(gammaInBuf_, perBufBytes);                 // B6 NUM_S
    pipe_.InitBuffer(yOutBuf_, perBufBytes);                    // B7

    // ─── EventID（reduce style A 串行共享 + broadcast 反向同步；4 类各 1 ID，合并并发 ≤8/类）───
    evMTE2_V_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    evV_MTE3_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    evV_MTE2_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    evMTE3_MTE2_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    // 第 2 个 MTE3_MTE2 ID（intra-chunk rstd GM 写→读回反向屏障，与跨 chunk ID 隔离防撞）；同类并发 2 ≤ 8 ✓
    evMTE3_MTE2Intra_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

    // ─── NDDMA replicate 参数预算（AR 二维：dst=[aLen, rTotal] 连续；NDDMA[0]=最内维 R）───
    // rstd（源 rstdGm_ dense [aTotal]）：沿 R(norm) 维 srcStride=0 广播——每行标量 rstd[a] 复制 rTotal 次。
    //   nd0=R: size=rTotal, srcStride=0(广播), dstStride=1 ; nd1=A: size=aLen(主循环填), srcStride=1, dstStride=rTotal
    // gamma（源 gammaGm_ [rTotal]）：沿 A(前缀) 维 srcStride=0 广播——gamma[rTotal] 复制到 aLen 行。
    //   nd0=R: size=rTotal, srcStride=1, dstStride=1 ; nd1=A: size=aLen(主循环填), srcStride=0(广播), dstStride=rTotal
    {
        // rstd
        nddmaRstd_.loopInfo.loopSize[0]      = rTotal_;     // 最内 R 维
        nddmaRstd_.loopInfo.loopSrcStride[0] = 0;           // 沿 norm 维广播（srcStride=0）
        nddmaRstd_.loopInfo.loopDstStride[0] = 1;
        nddmaRstd_.loopInfo.loopLpSize[0]    = 0;
        nddmaRstd_.loopInfo.loopRpSize[0]    = 0;
        nddmaRstd_.loopInfo.loopSize[1]      = 0;           // A 维 size 由 CopyInBrc 主循环填 aLen
        nddmaRstd_.loopInfo.loopSrcStride[1] = 1;           // rstdGm_ dense（前缀维实 stride=1）
        nddmaRstd_.loopInfo.loopDstStride[1] = rTotal_;
        nddmaRstd_.loopInfo.loopLpSize[1]    = 0;
        nddmaRstd_.loopInfo.loopRpSize[1]    = 0;
        for (int64_t nd = 2; nd < ND; ++nd) {
            nddmaRstd_.loopInfo.loopSize[nd]      = 1;
            nddmaRstd_.loopInfo.loopSrcStride[nd] = 0;
            nddmaRstd_.loopInfo.loopDstStride[nd] = aUbFactor_ * rTotal_;
            nddmaRstd_.loopInfo.loopLpSize[nd]    = 0;
            nddmaRstd_.loopInfo.loopRpSize[nd]    = 0;
        }
        // gamma
        nddmaGamma_.loopInfo.loopSize[0]      = rTotal_;    // 最内 R 维
        nddmaGamma_.loopInfo.loopSrcStride[0] = 1;          // gamma norm 维实 stride
        nddmaGamma_.loopInfo.loopDstStride[0] = 1;
        nddmaGamma_.loopInfo.loopLpSize[0]    = 0;
        nddmaGamma_.loopInfo.loopRpSize[0]    = 0;
        nddmaGamma_.loopInfo.loopSize[1]      = 0;          // A 维 size 由 CopyInBrc 主循环填 aLen
        nddmaGamma_.loopInfo.loopSrcStride[1] = 0;          // 沿前缀维广播（srcStride=0）
        nddmaGamma_.loopInfo.loopDstStride[1] = rTotal_;
        nddmaGamma_.loopInfo.loopLpSize[1]    = 0;
        nddmaGamma_.loopInfo.loopRpSize[1]    = 0;
        for (int64_t nd = 2; nd < ND; ++nd) {
            nddmaGamma_.loopInfo.loopSize[nd]      = 1;
            nddmaGamma_.loopInfo.loopSrcStride[nd] = 0;
            nddmaGamma_.loopInfo.loopDstStride[nd] = aUbFactor_ * rTotal_;
            nddmaGamma_.loopInfo.loopLpSize[nd]    = 0;
            nddmaGamma_.loopInfo.loopRpSize[nd]    = 0;
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Process: 多核解码（fused-A 线性分核，只切 A）+ 逐 A chunk reduce-first
//   reduce 相位（P1-P16）产出 rstd → broadcast 相位（P17-P22）展开得 y。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline void GemmaRmsNormV2Kernel<DType, RANK, isTailR>::Process()
{
    // 空 Tensor 短路（isEmptyTensor 态：kernel 不计算，rState=kEmpty 时 isTailR 不读）
    if (isEmptyTensor_ != 0) {
        return;
    }

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= coreNum_) {
        return;   // idle 核早退（usedCoreNum 守卫）
    }

    // ─── blockIdx → [aLoopStart, aLoopEnd)（大小核均衡，与 euclidean_norm/adam 同款）───
    int64_t aLoopStart;
    int64_t aLoopEnd;
    if (blockIdx < aBigCoreCnt_) {
        aLoopStart = blockIdx * aBigCoreLoopCnt_;
        aLoopEnd   = aLoopStart + aBigCoreLoopCnt_;
    } else {
        aLoopStart = aBigCoreCnt_ * aBigCoreLoopCnt_ +
                     (blockIdx - aBigCoreCnt_) * aSmallCoreLoopCnt_;
        aLoopEnd   = aLoopStart + aSmallCoreLoopCnt_;
    }

    for (int64_t aLoopIdx = aLoopStart; aLoopIdx < aLoopEnd; ++aLoopIdx) {
        // 本算子 Pattern=AR 单 A 单 R：aLoopIdx 即 A 维 chunk 号（aSplitChunkCnt 个）。
        const int64_t aChunkStart = aLoopIdx * aUbFactor_;
        if (aChunkStart >= aTotal_) {
            continue;
        }
        int64_t aLen = aUbFactor_;
        if (aChunkStart + aLen > aTotal_) {
            aLen = aTotal_ - aChunkStart;   // A 尾块
        }
        if (aLen <= 0) {
            continue;
        }

        // 跨外层迭代 MTE3→MTE2 栅栏（首迭代不 Wait）
        if (aLoopIdx != aLoopStart) {
            WaitFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2_);
        }

        // ═══ reduce 相位（P1-P16，产出 rstd）═══
        DoOneAChunk(aChunkStart, aLen);

        // ═══ broadcast 相位（P17-P22，消费 rstd，展开得 y）═══
        // 构造坐标系 F 起点坐标：前缀维末轴（A split）= aChunkStart，其余维 = 0（NDDMA 沿 norm/前缀维展开）。
        int64_t coord[RANK] = {0};
        if (mPrefix_ > 0) {
            coord[mPrefix_ - 1] = aChunkStart;
        }
        BroadcastExpandAndStore(coord, aLen, aChunkStart);

        // 跨外层迭代 MTE3→MTE2 栅栏（末迭代不 Set）
        if (aLoopIdx != aLoopEnd - 1) {
            SetFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2_);
        }
    }

    // body 结尾退出排空（强制收尾，缺失上板可能挂死/末轮未落盘）
    PipeBarrier<PIPE_ALL>();
}

// ────────────────────────────────────────────────────────────────────────────
// DoOneAChunk（reduce 相位 P1-P16）：清 cache 树 → Phase A 主尾配对 → Phase B 单块 → RmsRsqrt → CopyOut rstd
// ────────────────────────────────────────────────────────────────────────────
template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline void GemmaRmsNormV2Kernel<DType, RANK, isTailR>::DoOneAChunk(int64_t aRowBase, int64_t aLen)
{
    // P1: 清 cache 树（fill = Reducer::identity = 0.0f）
    {
        __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
        const uint32_t cnt = static_cast<uint32_t>(cacheBufElems_);
        const uint16_t rep = static_cast<uint16_t>((cnt + kRepF32U - 1) / kRepF32U);
        asc_vf_call<ClearCacheTreeVf>(cachePtr, cnt, rep);
    }

    __ubuf__ float* tmp0 = reinterpret_cast<__ubuf__ float*>(tmpBuf_.Get<float>().GetPhyAddr());
    __ubuf__ float* tmp1 = tmp0 + tmpSlotElems_;
    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
    __ubuf__ float* rstdPtr  = reinterpret_cast<__ubuf__ float*>(rstdOutBuf_.Get<float>().GetPhyAddr());

    const uint32_t totalElems = static_cast<uint32_t>(aUbFactorAlign_ * rUbFactorAlign_);
    const uint16_t repTotal   = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);
    const uint32_t laneN      = static_cast<uint32_t>(aUbFactorAlign_);
    const uint16_t repLane    = static_cast<uint16_t>((laneN + kRepF32U - 1) / kRepF32U);
    const uint32_t aBundle    = static_cast<uint32_t>(aUbFactorAlign_);

    // ─── Phase A：主-尾配对（i ∈ [0, bisectionTail)）───
    for (int64_t i = 0; i < bisectionTail_; ++i) {
        // 主块 → tmpBuf_[0]（ping slot 0）
        int64_t rLenMain = 0;
        CopyInRChunk(aRowBase, aLen, i, /*xinSlot=*/0, rLenMain);          // P3
        SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
        WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
        CastSquareToTmp(/*xinSlot=*/0, /*tmpSlot=*/0U);                     // P4 (Cast 入 VF + Square)
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_);                              // B3 读毕，下轮重载前等
        // P5: ClearChunkExtensionVf 主块每 A 行尾段填 identity=0（rLenMain < rUbFactor 时）
        if (rLenMain < rUbFactor_) {
            const uint32_t extStart = (static_cast<uint32_t>(rLenMain) + kBlockF32 - 1) / kBlockF32 * kBlockF32;
            const uint32_t paddedInner = static_cast<uint32_t>(rUbFactorAlign_);
            if (extStart < paddedInner) {
                const uint16_t repExt = static_cast<uint16_t>(((paddedInner - extStart) + kRepF32U - 1) / kRepF32U);
                asc_vf_call<ClearChunkExtensionVf>(tmp0, aBundle, extStart, paddedInner, repExt);
            }
        }

        // 尾块 → tmpBuf_[1]（pong slot 1）
        WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);                             // B3 重写前等主块读完
        int64_t rLenTail = 0;
        CopyInRChunk(aRowBase, aLen, i + bisectionPos_, /*xinSlot=*/1, rLenTail);  // P6
        SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
        WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
        CastSquareToTmp(/*xinSlot=*/1, /*tmpSlot=*/1U);                     // P7
        if (rLenTail < rUbFactor_) {
            const uint32_t extStart = (static_cast<uint32_t>(rLenTail) + kBlockF32 - 1) / kBlockF32 * kBlockF32;
            const uint32_t paddedInner = static_cast<uint32_t>(rUbFactorAlign_);
            if (extStart < paddedInner) {
                const uint16_t repExt = static_cast<uint16_t>(((paddedInner - extStart) + kRepF32U - 1) / kRepF32U);
                asc_vf_call<ClearChunkExtensionVf>(tmp1, aBundle, extStart, paddedInner, repExt);
            }
        }

        // P9: MergeTmpBufVf — tmpBuf_[0] += tmpBuf_[1]（combine = Reg::Add）
        asc_vf_call<MergeTmpBufVf>(tmp0, tmp1, totalElems, repTotal);
        // P10: ClearPadVf — 行尾 [validR_align) 填 identity=0（AR srcInnerPad 前置；validR=max=rLenMain 主块）
        if constexpr (isTailR) {
            const uint32_t validInner  = static_cast<uint32_t>(rLenMain > rLenTail ? rLenMain : rLenTail);
            const uint32_t paddedInner = static_cast<uint32_t>(rUbFactorAlign_);
            const uint32_t startAligned = (validInner + kBlockF32 - 1) / kBlockF32 * kBlockF32;
            if (startAligned < paddedInner) {
                const uint16_t repRow = static_cast<uint16_t>(((paddedInner - startAligned) + kRepF32U - 1) / kRepF32U);
                asc_vf_call<ClearPadVf>(tmp0, aBundle, startAligned, paddedInner, repRow);
            }
        }
        // P11: ReduceSum<float,AR,true> — src=tmp0, dst=tmp1（src/dst 物理隔离，禁 in-place RED-H14）
        {
            auto tmpAll = tmpBuf_.Get<float>();
            auto src = tmpAll;
            auto dst = tmpAll[static_cast<int32_t>(tmpSlotElems_)];
            uint32_t srcShape[2] = {static_cast<uint32_t>(aUbFactorAlign_),
                                    static_cast<uint32_t>(rUbFactorAlign_)};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
                dst, src, srcShape, /*srcInnerPad=*/true);   // H14：显式 AscendC:: 前缀（src≠dst 物理隔离）
        }
        // P12: UpdateCacheVf — DoCaching(cacheID=GetCacheID(i))，combine=Reg::Add
        asc_vf_call<UpdateCacheVf>(cachePtr, tmp1, GetCacheID(i),
                                   static_cast<uint32_t>(levelStride_), laneN, repLane);
    }

    // ─── Phase B：单块（i ∈ [bisectionTail, bisectionPos)）───
    for (int64_t i = bisectionTail_; i < bisectionPos_; ++i) {
        int64_t rLen = 0;
        CopyInRChunk(aRowBase, aLen, i, /*xinSlot=*/0, rLen);              // P13 CopyIn
        SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
        WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
        CastSquareToTmp(/*xinSlot=*/0, /*tmpSlot=*/0U);
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
        WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);
        if (rLen < rUbFactor_) {
            const uint32_t extStart = (static_cast<uint32_t>(rLen) + kBlockF32 - 1) / kBlockF32 * kBlockF32;
            const uint32_t paddedInner = static_cast<uint32_t>(rUbFactorAlign_);
            if (extStart < paddedInner) {
                const uint16_t repExt = static_cast<uint16_t>(((paddedInner - extStart) + kRepF32U - 1) / kRepF32U);
                asc_vf_call<ClearChunkExtensionVf>(tmp0, aBundle, extStart, paddedInner, repExt);
            }
        }
        if constexpr (isTailR) {
            const uint32_t validInner   = static_cast<uint32_t>(rLen);
            const uint32_t paddedInner  = static_cast<uint32_t>(rUbFactorAlign_);
            const uint32_t startAligned = (validInner + kBlockF32 - 1) / kBlockF32 * kBlockF32;
            if (startAligned < paddedInner) {
                const uint16_t repRow = static_cast<uint16_t>(((paddedInner - startAligned) + kRepF32U - 1) / kRepF32U);
                asc_vf_call<ClearPadVf>(tmp0, aBundle, startAligned, paddedInner, repRow);
            }
        }
        {
            auto tmpAll = tmpBuf_.Get<float>();
            auto src = tmpAll;
            auto dst = tmpAll[static_cast<int32_t>(tmpSlotElems_)];
            uint32_t srcShape[2] = {static_cast<uint32_t>(aUbFactorAlign_),
                                    static_cast<uint32_t>(rUbFactorAlign_)};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(dst, src, srcShape, true);   // H14：显式 AscendC:: 前缀
        }
        asc_vf_call<UpdateCacheVf>(cachePtr, tmp1, GetCacheID(i),
                                   static_cast<uint32_t>(levelStride_), laneN, repLane);
    }

    // ─── PostReduce（P15）：RmsRsqrtVf — rstd = Rsqrt(root·(1/n) + eps)，读 cache 树根 ───
    __ubuf__ float* rootPtr = cachePtr + (cacheCount_ - 1) * levelStride_;
    asc_vf_call<RmsRsqrtVf>(rstdPtr, rootPtr, invRTotal_, epsilon_, laneN, repLane);

    // ─── P16：CopyOut rstd（FP32 消减型，DataCopyPad）；B4 保留供 broadcast S6 ───
    SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
    WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
    {
        DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.blockLen   = static_cast<uint32_t>(aLen * static_cast<int64_t>(sizeof(float)));
        ext.srcStride  = 0;
        ext.dstStride  = 0;
        // rstd 输出 dense：行偏移 = aRowBase（前缀维 dense 排列）
        DataCopyPad(rstdGm_[aRowBase], rstdOutBuf_.Get<float>(), ext);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// CopyInRChunk（reduce 主链路 P3/P6/P13）：DataCopyPad 逐 R 块装入 xInBuf_[xinSlot]
//   x 参与平方和 → 走 reduce CopyIn（X1 sub_input_copyin：DataCopyPad 逐块）。
//   reuse_slot DB=2：主块 slot0 / 尾块 slot1 手开 ping-pong。
// ────────────────────────────────────────────────────────────────────────────
template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline void GemmaRmsNormV2Kernel<DType, RANK, isTailR>::CopyInRChunk(
    int64_t aRowBase, int64_t aLen, int64_t rChunkIdx, int xinSlot, int64_t& rLenOut)
{
    const int64_t rStart = rChunkIdx * rUbFactor_;
    int64_t rLen = rUbFactor_;
    if (rStart + rLen > rTotal_) {
        rLen = rTotal_ - rStart;
    }
    rLenOut = rLen;

    // GM 偏移：x 行主序 [A=aRowBase, R=rStart]，元素单位 = aRowBase*rTotal + rStart（norm 末尾连续）。
    const int64_t gmOff = aRowBase * rTotal_ + rStart;

    auto preIn = xInBuf_[xinSlot].Get<D_T>();
    const int64_t dtBytes = static_cast<int64_t>(sizeof(D_T));

    // DataCopyPad：每行搬 rLen 个 D_T（norm 段），blockCount=aLen 行（A 维），isPad=true 填 pad_value=D_T(0)。
    DataCopyExtParams ext;
    ext.blockCount = static_cast<uint16_t>(aLen);
    ext.blockLen   = static_cast<uint32_t>(rLen * dtBytes);
    ext.srcStride  = static_cast<uint32_t>((rTotal_ - rLen) * dtBytes);     // GM 行间 gap（减 blockLen）
    // UB 行宽 = rUbFactorAlign（padded），dstStride 跳过 pad 段（datablock 单位）
    const int64_t rowUbBytes  = rUbFactorAlign_ * static_cast<int64_t>(sizeof(D_T));
    const int64_t copyPadBytes = (static_cast<int64_t>(ext.blockLen) + kBlockBytes - 1) / kBlockBytes * kBlockBytes;
    ext.dstStride  = static_cast<uint32_t>((rowUbBytes - copyPadBytes) / static_cast<int64_t>(kBlockBytes));

    // rightPadding：blockLen 不 32B 对齐时补满（pad_value = D_T(0) = Reducer::pad_value）
    uint32_t misalign = ext.blockLen & (kBlockBytes - 1u);
    uint8_t rPad = 0;
    if (misalign != 0) {
        rPad = static_cast<uint8_t>((kBlockBytes - misalign) / static_cast<uint32_t>(dtBytes));
    }
    DataCopyPadExtParams<D_T> padParams{true, 0, rPad, static_cast<D_T>(0)};   // pad_value=D_T(0)=identity

    DataCopyPad(preIn, xGm_[gmOff], ext, padParams);
}

// ────────────────────────────────────────────────────────────────────────────
// CastSquareToTmp（reduce P4/P7/P13）：调 SquareReduceVf（Cast b16→fp32 入 VF + Square → tmpBuf_[slot]）
// ────────────────────────────────────────────────────────────────────────────
template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline void GemmaRmsNormV2Kernel<DType, RANK, isTailR>::CastSquareToTmp(int xinSlot, uint32_t tmpSlot)
{
    __ubuf__ D_T* srcPtr = reinterpret_cast<__ubuf__ D_T*>(xInBuf_[xinSlot].Get<D_T>().GetPhyAddr());
    __ubuf__ float* tmpAll = reinterpret_cast<__ubuf__ float*>(tmpBuf_.Get<float>().GetPhyAddr());
    __ubuf__ float* dstPtr = tmpAll + static_cast<int64_t>(tmpSlot) * tmpSlotElems_;

    const uint32_t totalElems = static_cast<uint32_t>(aUbFactorAlign_ * rUbFactorAlign_);
    const uint16_t rep = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);
    asc_vf_call<SquareReduceVf<D_T>>(dstPtr, srcPtr, totalElems, rep);
}

// ────────────────────────────────────────────────────────────────────────────
// BroadcastExpandAndStore（broadcast 相位 P17-P22）：
//   ⚠ 修 507035 / y 越界破坏（真机坐实）：原实现把整行 rTotal 一次性展开成 [aLen, rTotal] 写入
//   per_buf 槽（容量仅 aUbFactorAlign×rUbFactorAlign）。当 rTotal > rUbFactorAlign（多 R chunk，
//   即 reduce 已按 rUbFactor 切块的同款场景）时，aLen×rTotal 远超槽容量 → 写穿 B5/B6/B7 邻槽
//   （小幅越界 → y 数值被相邻槽污染；大幅越界 → 越 UB 顶 341 崩）。reduce 相位已按 rUbFactor 切 R chunk，
//   broadcast 相位必须 **同款按 R chunk 切**：每 chunk 仅展开 [aLen, rChunkLenAlign]（≤ 槽容量），
//   逐 chunk 重载 x / 广播 rstd·gamma / ScaleAffine / CopyOut y。槽布局 = UB 行宽 rUbFactorAlign（与
//   reduce CopyInRChunk 同口径），rstd 为每 A 行标量（各 chunk 相同），gamma 取 [rStart, rStart+rChunkLen)。
//   P17 重载 x → P18 rstd NDDMA replicate(+intra-chunk MTE3→MTE2 屏障) → P19 gamma NDDMA replicate(+Cast 链外)
//   → P20 ScaleAffineVf 汇合 → P21 CastOut(链外) → P22 CopyOut y
// ────────────────────────────────────────────────────────────────────────────
template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline void GemmaRmsNormV2Kernel<DType, RANK, isTailR>::BroadcastExpandAndStore(
    const int64_t* coord, int64_t aLen, int64_t aRowBase)
{
    const int64_t dtBytes   = static_cast<int64_t>(sizeof(D_T));
    const int64_t rowUbElems = rUbFactorAlign_;                 // UB 行宽（padded，与 reduce 同口径）

    __ubuf__ float* xPtr     = reinterpret_cast<__ubuf__ float*>(xInBuf_[0].Get<float>().GetPhyAddr());
    __ubuf__ float* rstdBrc  = reinterpret_cast<__ubuf__ float*>(rstdBrcBuf_.Get<float>().GetPhyAddr());
    __ubuf__ float* gammaBrc = reinterpret_cast<__ubuf__ float*>(gammaInBuf_.Get<float>().GetPhyAddr());
    __ubuf__ float* yPtr     = reinterpret_cast<__ubuf__ float*>(yOutBuf_.Get<float>().GetPhyAddr());

    // ─── 逐 R chunk 展开（chunk 数 = rLoopCntTotal_，与 reduce 同款；每 chunk ≤ 槽容量）───
    for (int64_t rChunkIdx = 0; rChunkIdx < rLoopCntTotal_; ++rChunkIdx) {
        const int64_t rStart = rChunkIdx * rUbFactor_;
        int64_t rChunkLen = rUbFactor_;
        if (rStart + rChunkLen > rTotal_) {
            rChunkLen = rTotal_ - rStart;                      // 尾 R chunk 修正
        }
        if (rChunkLen <= 0) {
            continue;
        }
        // 本 chunk 展开块（按 padded UB 行宽 rowUbElems 排布；ScaleAffineVf/CopyOut 仅用有效 [aLen, rChunkLen]）。
        const int64_t countAlign = aLen * rowUbElems;          // ≤ aUbFactorAlign×rUbFactorAlign = 槽容量
        const uint16_t rep = static_cast<uint16_t>((static_cast<uint32_t>(countAlign) + kRepF32U - 1) / kRepF32U);

        // P17: 重载本 chunk x（GM 行主序 [A=aRowBase, R=rStart]，每行搬 rChunkLen 个 D_T，blockCount=aLen 行）。
        {
            const int64_t gmOff = aRowBase * rTotal_ + rStart;
            DataCopyExtParams ext;
            ext.blockCount = static_cast<uint16_t>(aLen);
            ext.blockLen   = static_cast<uint32_t>(rChunkLen * dtBytes);
            ext.srcStride  = static_cast<uint32_t>((rTotal_ - rChunkLen) * dtBytes);   // GM 行间 gap
            const int64_t rowUbBytes   = rowUbElems * dtBytes;
            const int64_t copyPadBytes = (static_cast<int64_t>(ext.blockLen) + kBlockBytes - 1) / kBlockBytes * kBlockBytes;
            ext.dstStride  = static_cast<uint32_t>((rowUbBytes - copyPadBytes) / static_cast<int64_t>(kBlockBytes));
            uint32_t misalign = ext.blockLen & (kBlockBytes - 1u);
            uint8_t rPad = 0;
            if (misalign != 0) {
                rPad = static_cast<uint8_t>((kBlockBytes - misalign) / static_cast<uint32_t>(dtBytes));
            }
            if constexpr (kIsFp32) {
                auto xLocal = xInBuf_[0].Get<float>();
                DataCopyPadExtParams<float> padParams{true, 0, rPad, 0.0f};
                DataCopyPad(xLocal, xGm_[gmOff], ext, padParams);
                SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
                WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
            } else {
                // b16：搬原值到半精度视图（xInBuf_[1] 借作 b16 暂存），链外 Cast 升 fp32 入 xInBuf_[0]（X2）。
                auto xHalf = xInBuf_[1].Get<D_T>();
                DataCopyPadExtParams<D_T> padParams{true, 0, rPad, static_cast<D_T>(0)};
                DataCopyPad(xHalf, xGm_[gmOff], ext, padParams);
                SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
                WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
                AscendC::Cast(xInBuf_[0].Get<float>(), xHalf, RoundMode::CAST_NONE, static_cast<int32_t>(countAlign));
            }
        }

        // P18: rstd 沿 norm 维 NDDMA replicate（srcStride=0），源 = rstdGm_（P16 已落 GM）。
        //   rstd 为每 A 行标量，各 R chunk 复用同值，仅广播宽度改为 rChunkLen（写 UB 行宽 rowUbElems）。
        //   ⚠ 5R HIGH 修复（intra-chunk RAW 消除）：P16 GM 写 与本步 GM 读回 跨异步 DMA 队列 → MTE3→MTE2 反向屏障。
        //   首 chunk 必须 Wait（保证 rstd 落盘）；后续 chunk rstdGm_ 已稳定，无新写，可省屏障但保守每 chunk 仍补（开销极小）。
        SetFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2Intra_);
        WaitFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2Intra_);
        CopyInBrc(coord, /*inputIdx=*/2 /*rstd*/, /*slotBufIdx=*/5, aLen, rStart, rChunkLen);
        SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
        WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);

        // P19: gamma 沿前缀维 NDDMA replicate（srcStride=0），源 = gammaGm_[rStart]（本 chunk norm 段）。
        CopyInBrc(coord, /*inputIdx=*/1 /*gamma*/, /*slotBufIdx=*/6, aLen, rStart, rChunkLen);
        if constexpr (kIsFp32) {
            SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
            WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
        }

        // P20: ScaleAffineVf — y_f32 = (x_f32 · rstd_bro) · (1.0f + gamma_bro)（S6+S7+S8 汇合）。
        //   对 padded 区（[rChunkLen, rowUbElems)）也算，但 P22 CopyOut 仅取有效 rChunkLen → padding 不落 GM。
        asc_vf_call<ScaleAffineVf<D_T>>(yPtr, xPtr, rstdBrc, gammaBrc,
                                        static_cast<uint32_t>(countAlign), rep);

        // P21/P22: CastOut（链外，X2）+ CopyOut y（本 chunk，[aLen, rChunkLen] → GM 行主序 [aRowBase, rStart]）。
        SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
        WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
        {
            const int64_t outOff = aRowBase * rTotal_ + rStart;
            DataCopyExtParams ext;
            ext.blockCount = static_cast<uint16_t>(aLen);
            ext.blockLen   = static_cast<uint32_t>(rChunkLen * dtBytes);
            ext.dstStride  = static_cast<uint32_t>((rTotal_ - rChunkLen) * dtBytes);   // GM 行间 gap
            const int64_t rowUbBytes   = rowUbElems * dtBytes;
            const int64_t copyPadBytes = (static_cast<int64_t>(ext.blockLen) + kBlockBytes - 1) / kBlockBytes * kBlockBytes;
            ext.srcStride  = static_cast<uint32_t>((rowUbBytes - copyPadBytes) / static_cast<int64_t>(kBlockBytes));
            if constexpr (kIsFp32) {
                DataCopyPad(yGm_[outOff], yOutBuf_.Get<float>(), ext);
            } else {
                // 链外 Cast fp32→b16（CAST_RINT）；dst=B5(rstdBrcBuf_，P20 后空闲) b16 视图 ≠ src=B7 fp32（非 in-place）。
                auto yHalf = rstdBrcBuf_.Get<D_T>();
                AscendC::Cast(yHalf, yOutBuf_.Get<float>(), RoundMode::CAST_RINT, static_cast<int32_t>(countAlign));
                SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
                WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
                DataCopyPad(yGm_[outOff], yHalf, ext);
            }
        }
        // 下一 chunk 重写 xInBuf_[0]/yOutBuf_ 前等本 chunk CopyOut 读毕（MTE3→后续 MTE2/V 覆写）。
        if (rChunkIdx + 1 < rLoopCntTotal_) {
            SetFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2Intra_);
            WaitFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2Intra_);
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// CopyInBrc（broadcast NDDMA replicate，MultiCopyParams srcStride=0 随路广播；禁 GetValue+Muls 退化路径）：
//   ⚠ 修 507035：按 R chunk 切（rStart/rChunkLen），dst 行宽 = rUbFactorAlign（UB padded 行，与 reduce/
//   ScaleAffineVf 同口径），每 chunk dst ≤ 槽容量。原实现 dst 行宽 = rTotal_（整行）→ 大 rTotal 越槽。
//   inputIdx=2 → rstd（源 rstdGm_ dense [aTotal]，每 A 行标量，沿 norm 维 srcStride=0 复制 rChunkLen 次）；
//     ⚠ rstd 走 GM 往返：调用方须在 P16 GM 写 与本步 GM 读回 间补 MTE3→MTE2 intra-chunk 屏障（5R HIGH 修复）。
//   inputIdx=1 → gamma（源 gammaGm_[rStart]，沿前缀维 srcStride=0 复制到 aLen 行；b16 链外 Cast 升 fp32 同槽 X2）。
//   dst 布局 = [aLen, rUbFactorAlign]（仅前 rChunkLen 有效；padding 区由 ScaleAffine 计算但 CopyOut 不取）。
// ────────────────────────────────────────────────────────────────────────────
template <typename DType, int64_t RANK, bool isTailR>
__aicore__ inline void GemmaRmsNormV2Kernel<DType, RANK, isTailR>::CopyInBrc(
    const int64_t* coord, int inputIdx, int slotBufIdx, int64_t aLen,
    int64_t rStart, int64_t rChunkLen)
{
    static constexpr AscendC::NdDmaConfig cfg = { false, AscendC::NdDmaConfig::unsetPad,
                                                  AscendC::NdDmaConfig::unsetPad, false };
    const int64_t rowUb = rUbFactorAlign_;                  // dst UB 行宽（padded）

    if (inputIdx == 2) {
        // rstd：源 = rstdGm_（P16 已 CopyOut 落 GM，调用侧已补 intra-chunk MTE3→MTE2 屏障保证落盘）。
        //   nd0=R: size=rChunkLen, srcStride=0(沿 norm 广播), dstStride=1 ; nd1=A: size=aLen, srcStride=1(dense), dstStride=rowUb。
        int64_t off = (mPrefix_ > 0) ? coord[mPrefix_ - 1] : 0;
        auto params = nddmaRstd_;
        params.loopInfo.loopSize[0]      = rChunkLen;       // 本 chunk norm 宽度
        params.loopInfo.loopSrcStride[0] = 0;               // 沿 norm 维广播
        params.loopInfo.loopDstStride[0] = 1;
        params.loopInfo.loopSize[1]      = aLen;            // A 维 size
        params.loopInfo.loopSrcStride[1] = 1;               // rstdGm_ dense
        params.loopInfo.loopDstStride[1] = rowUb;           // UB 行宽（padded）
        auto dst = rstdBrcBuf_.Get<float>();
        AscendC::DataCopy<float, ND, cfg>(dst, rstdGm_[off], params);
        (void)slotBufIdx;
        return;
    }

    // gamma：源 = gammaGm_[rStart]（本 chunk norm 段，元素型 D_T），沿前缀维 srcStride=0 replicate。
    //   nd0=R: size=rChunkLen, srcStride=1(norm 实 stride), dstStride=1 ; nd1=A: size=aLen, srcStride=0(广播), dstStride=rowUb。
    AscendC::MultiCopyParams<D_T, ND> params;
    params.loopInfo = nddmaGamma_.loopInfo;
    params.loopInfo.loopSize[0]      = rChunkLen;
    params.loopInfo.loopSrcStride[0] = 1;
    params.loopInfo.loopDstStride[0] = 1;
    params.loopInfo.loopSize[1]      = aLen;                // A 维 size（srcStride=0 广播）
    params.loopInfo.loopSrcStride[1] = 0;
    params.loopInfo.loopDstStride[1] = rowUb;              // UB 行宽（padded）
    if constexpr (kIsFp32) {
        auto dst = gammaInBuf_.Get<D_T>();
        AscendC::DataCopy<D_T, ND, cfg>(dst, gammaGm_[rStart], params);
    } else {
        // b16 gamma：NDDMA 搬原值到 yOutBuf_（B7，P19 时空闲）半精度暂存视图，链外 Cast 升 fp32 到 gammaInBuf_。
        auto stageHalf = yOutBuf_.Get<D_T>();
        AscendC::DataCopy<D_T, ND, cfg>(stageHalf, gammaGm_[rStart], params);
        SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
        WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
        const int64_t count = aLen * rowUb;
        AscendC::Cast(gammaInBuf_.Get<float>(), stageHalf, RoundMode::CAST_NONE, static_cast<int32_t>(count));
    }
    (void)slotBufIdx;
}

// ════════════════════════════════════════════════════════════════════════════
// VF 函数实现（__simd_vf__；Reg::* 寄存器版指令；reduce 6 硬规则：0 起循环 / uint16_t / ≤4 层 /
//   无局部数组 / 无类成员访问 / 仅 if constexpr）
// ════════════════════════════════════════════════════════════════════════════

// SquareReduceVf：Load → (Cast b16→fp32 入 VF，DIST_UNPACK_B16) → Square → Store(tmpBuf)
template <typename T>
__simd_vf__ inline void SquareReduceVf(
    __ubuf__ float* dstAddr, __ubuf__ T* srcAddr, uint32_t count, uint16_t repeatTimes)
{
    constexpr bool kIsFp32V = std::is_same_v<T, float>;
    constexpr uint32_t kRep = 256u / sizeof(float);   // = 64
    AscendC::Reg::RegTensor<float> f32Reg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRep);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        if constexpr (kIsFp32V) {
            AscendC::Reg::LoadAlign(f32Reg, srcAddr + off);
        } else {
            AscendC::Reg::RegTensor<T> b16Reg;
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, srcAddr + off);
            AscendC::Reg::Cast<float, T, kCastB16ToFp32>(f32Reg, b16Reg, mask);
        }
        AscendC::Reg::Mul(f32Reg, f32Reg, f32Reg, mask);    // pre-elewise: x²
        AscendC::Reg::StoreAlign(dstAddr + off, f32Reg, mask);
    }
}

// ClearChunkExtensionVf：每 A 行尾 partial chunk 段 [startInner_align, paddedInner) 填 identity=0.0f
//   （MergeTmpBuf 之前；清 DataCopyPad dstStride 跳过的未初始化 pad 段，防 ReduceSum 误读垃圾）。
__simd_vf__ inline void ClearChunkExtensionVf(
    __ubuf__ float* dstAddr, uint32_t aBundle, uint32_t startInner,
    uint32_t paddedInner, uint16_t repPerRow)
{
    constexpr uint32_t kRep = 256u / sizeof(float);
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, 0.0f);               // fill = Reducer::identity = 0.0f（非写死 0）
    for (uint16_t a = 0; a < static_cast<uint16_t>(aBundle); ++a) {
        int32_t rowBase = static_cast<int32_t>(a) * static_cast<int32_t>(paddedInner);
        uint32_t remaining = paddedInner - startInner;
        for (uint16_t r = 0; r < repPerRow; ++r) {
            int32_t off = rowBase + static_cast<int32_t>(startInner) + static_cast<int32_t>(r) * static_cast<int32_t>(kRep);
            AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::StoreAlign(dstAddr + off, idReg, mask);
        }
    }
}

// ClearPadVf：每 A bundle 入口行尾 [validInner_align, paddedInner) 段填 identity=0.0f（srcInnerPad 前置）
__simd_vf__ inline void ClearPadVf(
    __ubuf__ float* dstAddr, uint32_t aBundle, uint32_t startInner,
    uint32_t paddedInner, uint16_t repPerRow)
{
    constexpr uint32_t kRep = 256u / sizeof(float);
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, 0.0f);               // fill = Reducer::identity = 0.0f
    for (uint16_t a = 0; a < static_cast<uint16_t>(aBundle); ++a) {
        int32_t rowBase = static_cast<int32_t>(a) * static_cast<int32_t>(paddedInner);
        uint32_t remaining = paddedInner - startInner;
        for (uint16_t r = 0; r < repPerRow; ++r) {
            int32_t off = rowBase + static_cast<int32_t>(startInner) + static_cast<int32_t>(r) * static_cast<int32_t>(kRep);
            AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::StoreAlign(dstAddr + off, idReg, mask);
        }
    }
}

// ClearCacheTreeVf：整 cacheBuf 清 identity=0.0f
__simd_vf__ inline void ClearCacheTreeVf(
    __ubuf__ float* dstAddr, uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t kRep = 256u / sizeof(float);
    AscendC::Reg::RegTensor<float> zReg;
    AscendC::Reg::Duplicate(zReg, 0.0f);                // fill = Reducer::identity = 0.0f
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRep);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::StoreAlign(dstAddr + off, zReg, mask);
    }
}

// MergeTmpBufVf：tmpBuf[0] += tmpBuf[1]（combine = Reg::Add）
__simd_vf__ inline void MergeTmpBufVf(
    __ubuf__ float* dstAddr, __ubuf__ float* srcAddr, uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t kRep = 256u / sizeof(float);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRep);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(aReg, dstAddr + off);
        AscendC::Reg::LoadAlign(bReg, srcAddr + off);
        AscendC::Reg::Add(aReg, aReg, bReg, mask);      // combine = Reg::Add
        AscendC::Reg::StoreAlign(dstAddr + off, aReg, mask);
    }
}

// UpdateCacheVf：DoCaching — 吸收低层 combine + 覆盖写本层 cacheID（combine = Reg::Add）
__simd_vf__ inline void UpdateCacheVf(
    __ubuf__ float* cacheAddr, __ubuf__ float* srcAddr, uint16_t cacheID,
    uint32_t levelStride, uint32_t laneN, uint16_t repeatTimes)
{
    constexpr uint32_t kRep = 256u / sizeof(float);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRep);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(aReg, srcAddr + off);
        for (uint16_t j = 0; j < cacheID; ++j) {        // 吸收低层 [0, cacheID)
            int32_t jOff = static_cast<int32_t>(j) * static_cast<int32_t>(levelStride) + off;
            AscendC::Reg::LoadAlign(bReg, cacheAddr + jOff);
            AscendC::Reg::Add(aReg, aReg, bReg, mask);
        }
        AscendC::Reg::StoreAlign(cacheAddr + levelOff + off, aReg, mask);
    }
}

// RmsRsqrtVf：rstd = Rsqrt(root·invRTotal + epsilon)（S3 Mean·1/n + S4 AddEps + S5 Rsqrt 合一；常量构造 [c]）
__simd_vf__ inline void RmsRsqrtVf(
    __ubuf__ float* dstAddr, __ubuf__ float* rootAddr, float invRTotal,
    float epsilon, uint32_t laneN, uint16_t repeatTimes)
{
    constexpr uint32_t kRep = 256u / sizeof(float);
    // rstd = 1/sqrt(v)：RegBase 无 Reg::Rsqrt（不在 reg-compute 白名单）→ Sqrt + Duplicate(1.0) + Div
    //   （与 add_rms_norm regbase 同款：Sqrt(v); Duplicate(dup,1.0); Div(rstd, dup, v)）。
    AscendC::Reg::RegTensor<float> vReg;
    AscendC::Reg::RegTensor<float> oneReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRep);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(vReg, rootAddr + off);
        AscendC::Reg::Muls(vReg, vReg, invRTotal, mask);   // mean = Σx² · (1/n)（post_op=mul_invRTotal）
        AscendC::Reg::Adds(vReg, vReg, epsilon, mask);      // v = mean + eps
        // eps 下限保护（修 Bug B 之二，对齐 golden Case E）：mean(x²) 数学恒 ≥ 0 → v=mean+eps 恒 ≥ eps > 0，
        //   但二分 cache tree 在全 identity(0) 行可能留 fp 舍入尘埃（含微负）→ Sqrt(负)=NaN。
        //   Max(v,eps) 钳到 ≥ eps：合法正值不受影响，仅修正伪负噪声，零行 rstd=1/sqrt(eps)（Case E 硬要求）。
        //   零行 NaN 真根因（phase7c debug 2 坐实）：L2 aclnn ABI 把 Float attr epsilon 形参误用 float
        //   （生成头实为 double）→ 调用方传 double、被调读 float → epsilon 读到 0xa0000000≈-1.08e-19 垃圾，
        //   零行 v=0+garbage<0 → Sqrt(负)=NaN。已在 op_api/L2 改 double 形参修复；此 floor 为纵深保护。
        AscendC::Reg::Maxs(vReg, vReg, epsilon, mask);      // v = max(v, eps)（eps floor）
        AscendC::Reg::Sqrt(vReg, vReg, mask);               // sqrt(v)
        AscendC::Reg::Duplicate(oneReg, 1.0f);              // 常量 1.0
        AscendC::Reg::Div(vReg, oneReg, vReg, mask);        // rstd = 1.0 / sqrt(v)
        AscendC::Reg::StoreAlign(dstAddr + off, vReg, mask);
    }
}

// ScaleAffineVf：y_f32 = (x_f32 · rstd_bro) · (1.0f + gamma_bro)（S6+S7+S8 仿射汇合）
//   全 fp32 入（Cast 已在链外/reduce VF 内完成，X2）；1.0f 常量构造 [c]；RegBase 白名单 Mul/Adds。
template <typename T>
__simd_vf__ inline void ScaleAffineVf(
    __ubuf__ float* dstAddr, __ubuf__ float* xAddr, __ubuf__ float* rstdBrcAddr,
    __ubuf__ float* gammaBrcAddr, uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t kRep = 256u / sizeof(float);
    AscendC::Reg::RegTensor<float> xReg, rReg, gReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRep);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(xReg, xAddr + off);
        AscendC::Reg::LoadAlign(rReg, rstdBrcAddr + off);
        AscendC::Reg::LoadAlign(gReg, gammaBrcAddr + off);
        AscendC::Reg::Mul(xReg, xReg, rReg, mask);          // S6: t1 = x · rstd_bro
        AscendC::Reg::Adds(gReg, gReg, 1.0f, mask);         // S7: g1 = 1.0f + gamma_bro（Gemma +1，常量构造）
        AscendC::Reg::Mul(xReg, xReg, gReg, mask);          // S8: y = t1 · g1（broadcast 汇合）
        AscendC::Reg::StoreAlign(dstAddr + off, xReg, mask);
    }
}

} // namespace NsGemmaRmsNormV2

#endif // GEMMA_RMS_NORM_CUST_KERNEL_H_
