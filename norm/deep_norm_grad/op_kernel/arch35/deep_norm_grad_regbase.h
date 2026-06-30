/* deep_norm_grad_regbase — Kernel 类完整体（DeepNormGradRegbaseKernel<DType, RANK, isTailR>）
 *
 * 复合类 = broadcast + reduce（双类正交 sum 归约融合）| arch35 / DAV_3510 / Ascend950PR
 * 范式参考模板（唯一）：
 *   - broadcast 侧 = adam（NDDMA CopyInBrc + RegBase VF 链 + 全 TBuf 单缓冲 + 手动 SetFlag/WaitFlag）
 *   - reduce   侧 = euclidean_norm（bisection 主-尾配对 + cacheBuf 完全二叉树 + ReduceSum<AR/RA>
 *                    + ClearChunkExtension/ClearPad/MergeTmpBuf VF；needs_bisection=true 路径）
 *
 * 数学（权威，design/01-semantics §1）：
 *   oneDiv = -1/N ;  tmpone = dy*gamma ;  tmptwo = alpha*x + gx - mean
 *   dvar  = oneDiv * sum_M( tmpone*tmptwo*rstd^3 )            [REDUCE-A 沿 norm 轴]
 *   dmean = oneDiv * sum_M( tmpone*rstd )                     [REDUCE-A]
 *   dgx   = tmpone*rstd + dvar*tmptwo + dmean
 *   dx    = alpha * dgx
 *   dbeta = sum_P( dy )                                       [REDUCE-B 沿非 norm 维]
 *   dgamma= sum_P( dy*rstd*tmptwo )                           [REDUCE-B]
 *
 * 精度策略冻结（design/01-semantics §1.1，不可协商）：
 *   fp16/bf16 全程 FP32 promotion（入 CAST_NONE 升 / dx,dgx 出 CAST_RINT 降，bf16 强制 RINT）；
 *   mean/rstd 恒 fp32 入；dbeta/dgamma 恒 fp32 出；累加器恒 fp32；VF 全 <float> 实例化。
 *
 * 槽位（physical_slots fp32=13；02-physical §6.3 槽×步矩阵 / 02-pseudo §7-a 编号）：
 *   buf_[9] 工作池：B0 dyf / B1 rstd_brc / B2 tmpone / B3 tmptwo / B4 t_dvar / B5 t_dmean(=a1)
 *                    / B9 dvar / B10 dmean / B11 dgx(dx 借槽 in-place)
 *   tmpBuf_[2]：B6 主块 / B7 尾块（REDUCE-A/B bisection 时分复用）
 *   cacheBuf_[2]：B8 cacheBufA(REDUCE-A 行标量树) / B12 cacheBufB(REDUCE-B gamma 行向量树)
 *   castBuf_（fp16/bf16 +1=14，if constexpr 引入，串行单 temp）
 *
 * Hold-Law 三态 / EventID 风格 A（串行共享 ID）+ V_MTE2 反向同步（详见 design/05-hold-law.md）。
 */
#ifndef DEEP_NORM_GRAD_REGBASE_KERNEL_H
#define DEEP_NORM_GRAD_REGBASE_KERNEL_H

#include "kernel_operator.h"
#include "deep_norm_grad_regbase_tiling_data.h"
#include "deep_norm_grad_regbase_tiling_key.h"

using namespace AscendC;

namespace NsDeepNormGradRegbase {

// ─────────────────────────── 常量 ───────────────────────────
constexpr uint32_t kVlBytes   = 256;                       // RegBase VL = 256B
constexpr uint32_t kRepF32    = kVlBytes / sizeof(float);  // = 64（fp32 单 repeat 元素数）
constexpr uint16_t kRepF32U   = static_cast<uint16_t>(kRepF32);
constexpr uint32_t kBlockBytes = 32;                       // 32B datablock
constexpr uint32_t kBlockF32  = kBlockBytes / sizeof(float); // = 8

// 工作池槽语义下标（buf_[kWorkSlots]）。
constexpr int32_t kSlotDyf    = 0;   // B0 dyf（升精度后 dy；REDUCE-B 复用）
constexpr int32_t kSlotRstd   = 1;   // B1 rstd_brc（rstd 沿 M 广播驻留 fork3）
constexpr int32_t kSlotTmpone = 2;   // B2 tmpone = dy*gamma（fork2）
constexpr int32_t kSlotTmptwo = 3;   // B3 tmptwo = alpha*x+gx-mean（fork3）
constexpr int32_t kSlotTdvar  = 4;   // B4 t_dvar pre-elewise（reuse，DB=1）
constexpr int32_t kSlotTdmean = 5;   // B5 t_dmean = a1（reuse，DB=1）
constexpr int32_t kSlotDvar   = 6;   // B9 dvar 行标量
constexpr int32_t kSlotDmean  = 7;   // B10 dmean 行标量
constexpr int32_t kSlotDgx    = 8;   // B11 dgx（dx 借槽 in-place）
constexpr int kWorkSlots      = 9;   // 工作池槽数（H17' 锚点：buf_[kWorkSlots]，9 ≤ physical_slots=13）

// ─────────────────────────── VF 前置声明（broadcast 相位 5 条 + reduce 相位辅助）───────────────────────────
template <typename T> __simd_vf__ inline void MulVF(
    __ubuf__ T* dst, __ubuf__ T* s0, __ubuf__ T* s1, uint32_t count, uint32_t oneRep, uint16_t rep);
template <typename T> __simd_vf__ inline void TmptwoVF(
    __ubuf__ T* dst, __ubuf__ T* xf, __ubuf__ T* gxf, __ubuf__ T* mean, float alpha,
    uint32_t count, uint32_t oneRep, uint16_t rep);
template <typename T> __simd_vf__ inline void TdvarPreVF(
    __ubuf__ T* dst, __ubuf__ T* tmpone, __ubuf__ T* tmptwo, __ubuf__ T* rstd,
    uint32_t count, uint32_t oneRep, uint16_t rep);
// DgxVF（HIGH-2 修法：方案 B，仅算 dgx，不算 dx）：dvar/dmean 是每 A 行 1 个标量（dvar[a]/dmean[a]，
//   compact laneN 长），需沿 norm 维 M 单元素 Reg replicate 后再与 [aBundle, rowStride] 布局
//   （与 REDUCE-A 源同物理布局）的 a1/tmptwo 逐元素运算。
//   签名「行外 × M 内」二层：aBundle=A 行数（=laneN，与 dvar/dmean 索引一致）、mValid=每行有效 norm 维元素数、
//   rowStride=行物理步距（=rStrideSrc，64 对齐保 LoadAlign 起点安全 trap-021）。
//   ⚠ dx 不在本 VF 内算（避免 dgx/dx 同槽即时覆盖，05R Round3 HIGH-2）；dx 由 S13 调用方在
//   「dgx 已 CopyOut 搬出后」对 kSlotDgx 原地 Muls(alpha) 算出（见 Process S13/S14）。
template <typename T> __simd_vf__ inline void DgxVF(
    __ubuf__ T* dgx, __ubuf__ T* a1, __ubuf__ T* dvar, __ubuf__ T* tmptwo,
    __ubuf__ T* dmean, uint32_t aBundle, uint32_t mValid, uint32_t rowStride, uint32_t oneRep);
template <typename T> __simd_vf__ inline void TdgPreVF(
    __ubuf__ T* dst, __ubuf__ T* dyf, __ubuf__ T* rstd, __ubuf__ T* tmptwo,
    uint32_t count, uint32_t oneRep, uint16_t rep);

// ════════════════════════════════════════════════════════════════════
// Kernel 类
// ════════════════════════════════════════════════════════════════════
template <typename DType, int RANK, bool isTailR>
class DeepNormGradRegbaseKernel {
public:
    using D_T = DType;
    static constexpr bool kIsFp32 = std::is_same_v<D_T, float>;
    static constexpr bool kIsB16  = (sizeof(D_T) == 2);     // fp16 / bf16
    static constexpr bool kNeedCast = !kIsFp32;
    static constexpr int64_t ND   = (RANK <= 5) ? RANK : 5; // NDDMA 维数上限
    static constexpr uint32_t VL  = kRepF32;                // fp32 VF lane 数（UB 内全 fp32）

    // Cast Trait：升精度 X→fp32（CAST_NONE）；缩精度 fp32→X（bf16/fp16 CAST_RINT）。
    static constexpr AscendC::Reg::CastTrait kCastToFp32{
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_NONE};
    static constexpr AscendC::Reg::CastTrait kCastFromFp32{
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

    __aicore__ inline DeepNormGradRegbaseKernel() {}

    __aicore__ inline void Init(GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
                                const DeepNormGradRegbaseTilingData<RANK>* td);
    __aicore__ inline void Process();

    // group 模板（public：供 apt 入口在 templateType==1 时调用）。
    __aicore__ inline void InitGroup(GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
                                     GM_ADDR workspace, const DeepNormGradRegbaseTilingData<RANK>* td);
    __aicore__ inline void ProcessGroup();

private:
    // ── 坐标 / 几何（broadcast）──
    __aicore__ inline void GetCoreRange(int64_t coreId, int64_t tilesMain, int64_t coresTail,
                                        int64_t& start, int64_t& end) const;
    __aicore__ inline void FlatToEffectiveCoord(int64_t flat, int64_t splitAxis,
                                                int64_t a_i, int64_t a_o, int64_t* coord) const;
    __aicore__ inline int64_t CalcInputOffset(const int64_t* coord, const int64_t* strides) const;
    __aicore__ inline int64_t CalcOutputOffset(const int64_t* coord, const int64_t* strides) const;

    // ── CopyIn / CopyOut ──
    __aicore__ inline void CopyInBrc(const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg);
    __aicore__ inline void CopyInCast(const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg);
    __aicore__ inline void CopyOutOne(const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg);

    // ── REDUCE-A bisection（needs_bisection=true）──
    __aicore__ inline void ClearCacheTreeVf(int cacheSlot);
    // 单 A 行 [rValid, rBundle) 清 identity，StoreAlign 起址恒 64(VL) 对齐、终点恒 rBundle（issue 03 bug B 对齐安全）。
    __aicore__ inline void ClearRowTailAlignedVf(__ubuf__ float* rowBase, uint32_t rBundle, uint32_t rValid);
    // 按 bundled [aBundle, rBundle] 布局，逐 A 行清行尾 [rValid, rBundle) 段填 identity。
    __aicore__ inline void ClearChunkExtensionVf(int tmpSlot, uint32_t aBundle, uint32_t rBundle, uint32_t rValid);
    __aicore__ inline void ClearPadVf(int tmpSlot, uint32_t aBundle, uint32_t rBundle, uint32_t rValid);
    __aicore__ inline void MergeTmpBufVf();
    __aicore__ inline void ReduceAlongR(int srcSlot, int dstSlot, uint32_t outerN, uint32_t innerN);
    __aicore__ inline void DoCachingVf(int cacheSlot, uint16_t cacheID, uint32_t laneN);
    // REDUCE-B 单遍（旧单 chunk 残留；流式下由 ProcessOneRChunkPass2 内联承载，保留供 group/审计）。
    __aicore__ inline void ReduceBOnePass(int srcSlot, int outFp32Idx, const int64_t* coord, int64_t a_i_seg);

    // ── 流式 2-pass（§0bis 重写：buf 只装 1 chunk；逐 M-chunk 流式遍历）──
    // 当前 chunk（沿 norm 轴 M）的有效元素数（满 chunk=rUbFactorA；末 chunk=余段）。
    __aicore__ inline uint32_t RLenOfChunkStream(int64_t chunk) const;
    // 单输入本 chunk 切片载入 buf_[slot]（fp32）：alongM=true 连续切片 / false 标量 Duplicate（mean/rstd）。
    __aicore__ inline void CopyInChunkRow(const int64_t* coord, int inputIdx, int slot,
                                          int64_t mOff, uint32_t rLen, bool alongM);
    // Pass1 流式单 chunk：CopyIn 6 路该 chunk → 算 tmpone/tmptwo → 按 kind 算 t_dvar 或 t_dmean →
    //   写 tmpBuf_[slot]（已 ClearChunkExtension）。kind=0 → t_dvar(tmpone·tmptwo·rstd³)；kind=1 → t_dmean(tmpone·rstd)。
    __aicore__ inline void ProcessOneRChunkPass1(const int64_t* coord, int64_t chunk, int slot, int kind);
    // Pass1 单条 REDUCE-A 流式 bisection sweep：沿 M 逐 chunk 折进 cacheBufA → 树根×oneDiv → dstSlot（buf_, lane0）。
    __aicore__ inline void ReduceAStreamSweep(const int64_t* coord, int dstSlot, int kind, uint32_t rBundle);
    // Pass2 流式单 chunk：重载 6 路 + 重算 tmpone/tmptwo/a1 → DgxVF → CopyOut dgx/dx；REDUCE-B AtomicAdd dbeta/dgamma。
    __aicore__ inline void ProcessOneRChunkPass2(const int64_t* coord, int64_t chunk, uint32_t rBundle);

    // ── reduce 同源工具（host/kernel 同源 FindNearestPower2 + CalLog2 + GetCacheID，trap-018）──
    __aicore__ inline uint64_t FindNearestPower2(uint64_t v) const;
    __aicore__ inline uint64_t CalLog2(uint64_t v) const;
    __aicore__ inline uint16_t GetCacheID(int64_t idx) const;

    // ── tilingdata 镜像 ──
    const DeepNormGradRegbaseTilingData<RANK>* td_ = nullptr;
    int64_t splitAxis_ = 0;
    int64_t per_buf_bytes_ = 0;
    float alpha_ = 0.0f;
    float oneDiv_ = 0.0f;
    int64_t cacheBufElems_ = 0;
    int64_t tmpSlotElems_ = 0;
    int64_t bisectionPos_ = 0;
    int64_t bisectionTail_ = 0;
    int64_t cacheCountA_ = 0;

    // ── GM ──
    AscendC::GlobalTensor<D_T>  gmIn_[kMaxInputSlots];
    AscendC::GlobalTensor<D_T>  gmOut_[kMaxOutputSlots];
    AscendC::GlobalTensor<float> gmInF_[kMaxInputSlots];   // mean/rstd 恒 fp32 / dbeta/dgamma fp32 出
    AscendC::GlobalTensor<float> gmOutF_[kMaxOutputSlots];
    AscendC::GlobalTensor<float> wsGm_;                    // group workspace

    // ── UB（全 TBuf 单缓冲，禁 TQue；手动 SetFlag/WaitFlag 三态同步）──
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[kWorkSlots];   // 工作池（H17' 单同质池锚点）
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf_[2];         // bisection 主+尾（reduce H4 双半）
    AscendC::TBuf<AscendC::TPosition::VECCALC> cacheBuf_[2];       // cacheBufA / cacheBufB（双类归约树）
    AscendC::TBuf<AscendC::TPosition::VECCALC> castBuf_;           // fp16/bf16 串行单 temp（if constexpr）

    // ── NDDMA broadcast 参数（类成员，非栈变量；trap-002）──
    AscendC::MultiCopyParams<D_T, ND> nddmaParams_[kMaxInputSlots];
    int64_t nddmaDims_ = 0;

    // ── EventID（风格 A：串行共享 ID）──
    int32_t evMTE2_V_ = 0;
    int32_t evV_MTE2_ = 0;
    int32_t evV_MTE3_ = 0;
    int32_t evMTE3_V_ = 0;     // S14 dgx 搬出(MTE3)→ dx 原地改写(V) 反向 WAR（HIGH-2 方案 B in-place 同步）
    int32_t evMTE3_MTE2_ = 0;
    int32_t evMTE2_S_ = 0;     // bug A 修复：mean/rstd 标量 DataCopyPad(MTE2) → scalar 读 base[0](S) 的 MTE2→S 同步
};

// ════════════════════════════════════════════════════════════════════
// reduce 同源工具
// ════════════════════════════════════════════════════════════════════
template <typename DType, int RANK, bool isTailR>
__aicore__ inline uint64_t DeepNormGradRegbaseKernel<DType, RANK, isTailR>::FindNearestPower2(uint64_t v) const
{
    if (v == 0) return 0;
    if (v <= 2) return 1;
    if (v <= 4) return 2;
    const uint64_t num = v - 1;
    const uint64_t pow = 63 - AscendC::ScalarCountLeadingZero(num);
    return static_cast<uint64_t>(1) << pow;
}

template <typename DType, int RANK, bool isTailR>
__aicore__ inline uint64_t DeepNormGradRegbaseKernel<DType, RANK, isTailR>::CalLog2(uint64_t v) const
{
    uint64_t res = 0;
    while (v > 1) { v >>= 1; ++res; }
    return res;
}

template <typename DType, int RANK, bool isTailR>
__aicore__ inline uint16_t DeepNormGradRegbaseKernel<DType, RANK, isTailR>::GetCacheID(int64_t idx) const
{
    const uint64_t v = static_cast<uint64_t>(idx);
    return static_cast<uint16_t>(AscendC::ScalarGetCountOfValue<1>(v ^ (v + 1)) - 1);
}

// ════════════════════════════════════════════════════════════════════
// 坐标 / 几何
// ════════════════════════════════════════════════════════════════════
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::GetCoreRange(
    int64_t coreId, int64_t tilesMain, int64_t coresTail, int64_t& start, int64_t& end) const
{
    if (coreId < coresTail) {
        start = coreId * (tilesMain + 1);
        end = start + tilesMain + 1;
    } else {
        start = coresTail * (tilesMain + 1) + (coreId - coresTail) * tilesMain;
        end = start + tilesMain;
    }
}

template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::FlatToEffectiveCoord(
    int64_t flat, int64_t splitAxis, int64_t a_i, int64_t a_o, int64_t* coord) const
{
    for (int64_t d = 0; d < RANK; ++d) coord[d] = 0;
    int64_t a_o_off = (a_o == 0) ? 0 : (flat % a_o);
    int64_t outer = (a_o == 0) ? 0 : (flat / a_o);
    for (int64_t d = splitAxis - 1; d >= 0; --d) {
        coord[d] = outer % td_->max_bro_shape[d];
        outer /= td_->max_bro_shape[d];
    }
    coord[splitAxis] = a_o_off * a_i;
}

template <typename DType, int RANK, bool isTailR>
__aicore__ inline int64_t DeepNormGradRegbaseKernel<DType, RANK, isTailR>::CalcInputOffset(
    const int64_t* coord, const int64_t* strides) const
{
    int64_t off = 0;
    for (int64_t d = 0; d < RANK; ++d) off += coord[d] * strides[d];   // 广播轴 stride=0；元素单位
    return off;
}

template <typename DType, int RANK, bool isTailR>
__aicore__ inline int64_t DeepNormGradRegbaseKernel<DType, RANK, isTailR>::CalcOutputOffset(
    const int64_t* coord, const int64_t* strides) const
{
    int64_t off = 0;
    for (int64_t d = 0; d < RANK; ++d) off += coord[d] * strides[d];
    return off;
}

// ════════════════════════════════════════════════════════════════════
// Init
// ════════════════════════════════════════════════════════════════════
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::Init(
    GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
    const DeepNormGradRegbaseTilingData<RANK>* td)
{
    td_ = td;
    splitAxis_ = td->split.axis;
    per_buf_bytes_ = td->per_buf_bytes;
    alpha_ = td->alpha;
    oneDiv_ = td->oneDiv;
    cacheBufElems_ = td->cacheBufUbSize / static_cast<int64_t>(sizeof(float));
    tmpSlotElems_  = td->tmpBufUbSize / static_cast<int64_t>(sizeof(float));
    bisectionPos_  = static_cast<int64_t>(FindNearestPower2(static_cast<uint64_t>(td->rLoopCntTotalA)));
    bisectionTail_ = td->rLoopCntTotalA - bisectionPos_;
    cacheCountA_   = static_cast<int64_t>(CalLog2(static_cast<uint64_t>(bisectionPos_))) + 1;

    // GM 绑定：主路 dy/x/gx/gamma + dx/dgx 按 D_T；mean/rstd + dbeta/dgamma 恒 fp32。
    for (int i = 0; i < kMaxInputSlots; ++i)
        gmIn_[i].SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(inputs[i]));
    gmInF_[kInMean].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs[kInMean]));
    gmInF_[kInRstd].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs[kInRstd]));
    for (int i = 0; i < kMaxOutputSlots; ++i)
        gmOut_[i].SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(outputs[i]));
    gmOutF_[kOutDbeta ].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outputs[kOutDbeta]));
    gmOutF_[kOutDgamma].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outputs[kOutDgamma]));

    // UB 申请：全 TBuf 单缓冲。InitBuffer 文本调用计数 ≤ physical_slots（reduce H17，循环 1 文本调用/数组）。
    for (int i = 0; i < kWorkSlots; ++i) pipe_.InitBuffer(buf_[i], per_buf_bytes_);
    for (int i = 0; i < 2; ++i)          pipe_.InitBuffer(tmpBuf_[i], td->tmpBufUbSize);
    for (int i = 0; i < 2; ++i)          pipe_.InitBuffer(cacheBuf_[i], td->cacheBufUbSize);
    if constexpr (kNeedCast) {           // fp16/bf16 串行单 temp castBuf（+1 槽 → physical_slots 14）
        pipe_.InitBuffer(castBuf_, per_buf_bytes_);
    }

    // NDDMA broadcast 参数预置（split 轴 loopSize 占位 0；nd = RANK-1-d，NDDMA[0]=最内维，trap-002）。
    const int64_t* dstShape = td_->max_bro_shape;
    int64_t k = splitAxis_;
    nddmaDims_ = (RANK - k <= ND) ? (RANK - k) : ND;
    for (int inp = 0; inp < kMaxInputSlots; ++inp) {
        int64_t inner = 1;
        int64_t nd = 0;
        for (int64_t d = RANK - 1; d >= k && nd < ND; --d) {       // nd = RANK-1-d 维度翻转
            nddmaParams_[inp].loopInfo.loopSize[nd]      = (d == k) ? 0 : dstShape[d];  // split 轴占位 0
            nddmaParams_[inp].loopInfo.loopSrcStride[nd] = td_->input_strides[inp][d];  // 元素单位（不乘 sizeof）
            nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
            nddmaParams_[inp].loopInfo.loopLpSize[nd]     = 0;
            nddmaParams_[inp].loopInfo.loopRpSize[nd]     = 0;
            inner *= (d == k) ? td_->split.a_i : dstShape[d];
            ++nd;
        }
        for (; nd < ND; ++nd) {
            nddmaParams_[inp].loopInfo.loopSize[nd]      = 1;
            nddmaParams_[inp].loopInfo.loopSrcStride[nd] = 0;
            nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
            nddmaParams_[inp].loopInfo.loopLpSize[nd]     = 0;
            nddmaParams_[inp].loopInfo.loopRpSize[nd]     = 0;
        }
    }
}

// ════════════════════════════════════════════════════════════════════
// CopyInBrc：NDDMA 随路广播载入（gamma 沿 P / mean,rstd 沿 M / dy,x,gx 全连续）
//   主路 D_T 入 buf_[slot]（fp32 路径直用；半精度路径见 CopyInCast）。
// ════════════════════════════════════════════════════════════════════
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::CopyInBrc(
    const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg)
{
    int64_t k = splitAxis_;
    int64_t off = CalcInputOffset(coord, td_->input_strides[inputIdx]);  // 元素单位
    auto params = nddmaParams_[inputIdx];
    int64_t k_nd = RANK - 1 - k;                                          // split 轴在 NDDMA 维序中的位置
    int64_t inner = 1;
    for (int64_t nd = 0; nd < ND; ++nd) {
        if (nd == k_nd) params.loopInfo.loopSize[nd] = a_i_seg;           // 回填 split 轴本 tile 长
        params.loopInfo.loopDstStride[nd] = inner;
        inner *= params.loopInfo.loopSize[nd];
    }
    static constexpr AscendC::NdDmaConfig cfg = { false, AscendC::NdDmaConfig::unsetPad,
                                                  AscendC::NdDmaConfig::unsetPad, false };
    // ⚠ 7c 实测修正：mean/rstd 恒 fp32（DngInputIsFp32），GM 是 fp32 字节。必须用 gmInF_（fp32 GlobalTensor）
    //   + DataCopy<float> 读入 buf_（fp32 槽），不可用 gmIn_[idx]（D_T）——否则 D_T=half/bf16 时把 fp32 字节
    //   误读为半精度 → rstd/mean UB 垃圾（fp32 路径 D_T=float 巧合正确，半精度路径全错：tmptwo/dgamma NaN）。
    //   NDDMA params 用元素单位 stride，dtype 无关，可直接复用。
    // mean / rstd 恒 fp32（设备侧内联判定，等价 DngInputIsFp32；该 host inline 不可从 __aicore__ 调用 →
    //   直接用设备可见的 kIn* 常量比较，避免 "host function from aicore" 编译错误，逻辑 bit-exact 等价）。
    const bool srcIsFp32 = (inputIdx == kInMean || inputIdx == kInRstd);   // mean / rstd
    // fp32 读路径需 MultiCopyParams<float,ND>：loopInfo 是元素单位 stride（dtype 无关），但 DataCopy<float>
    //   要求 params 元素类型 == float（MultiCopyParams<D_T> 与 <float> 不可隐式转换，7c 上板编译实测）。
    //   故从 D_T 版拷贝 loopInfo 构造 float 版（constantValue 走 unsetPad 未用，默认 0）。
    AscendC::MultiCopyParams<float, ND> paramsF;
    paramsF.loopInfo = params.loopInfo;
    if constexpr (RANK <= 5) {
        if (srcIsFp32) {
            AscendC::DataCopy<float, ND, cfg>(buf_[slot].template Get<float>(), gmInF_[inputIdx][off], paramsF);
        } else {
            AscendC::DataCopy<D_T, ND, cfg>(buf_[slot].template Get<D_T>(), gmIn_[inputIdx][off], params);
        }
    } else {
        // RANK>5：外层 for 折叠 NDDMA 覆盖不到的高维（split..RANK-nddmaDims-1）。
        int64_t outerIters = 1;
        for (int64_t d = k; d < RANK - nddmaDims_; ++d)
            outerIters *= (d == k) ? a_i_seg : td_->max_bro_shape[d];
        if (srcIsFp32) {
            AscendC::LocalTensor<float> dst = buf_[slot].template Get<float>();
            for (int64_t oi = 0; oi < outerIters; ++oi) {
                int64_t elemAdj = 0, tmp = oi;
                for (int64_t d = RANK - nddmaDims_ - 1; d >= k; --d) {
                    int64_t sz = (d == k) ? a_i_seg : td_->max_bro_shape[d];
                    elemAdj += (tmp % sz) * td_->input_strides[inputIdx][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<float, ND, cfg>(dst[oi * inner], gmInF_[inputIdx][off + elemAdj], paramsF);
            }
        } else {
            AscendC::LocalTensor<D_T> dst = buf_[slot].template Get<D_T>();
            for (int64_t oi = 0; oi < outerIters; ++oi) {
                int64_t elemAdj = 0, tmp = oi;
                for (int64_t d = RANK - nddmaDims_ - 1; d >= k; --d) {
                    int64_t sz = (d == k) ? a_i_seg : td_->max_bro_shape[d];
                    elemAdj += (tmp % sz) * td_->input_strides[inputIdx][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<D_T, ND, cfg>(dst[oi * inner], gmIn_[inputIdx][off + elemAdj], params);
            }
        }
    }
}

// CopyInCast：半精度 CopyIn(NDDMA) → castBuf → AscendC::Cast(CAST_NONE) 升 fp32 写 buf_[slot]（串行单 temp）。
//   跨 dtype Cast 禁入 VF（trap-022 / cast_placement X2 broadcast 展开步）→ 走外层 AscendC::Cast。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::CopyInCast(
    const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg)
{
    int64_t inner = 1;
    for (int64_t d = splitAxis_ + 1; d < RANK; ++d) inner *= td_->max_bro_shape[d];
    int64_t count = a_i_seg * inner;
    if constexpr (kNeedCast) {
        // 半精度数据先 NDDMA 落 castBuf（D_T），再 Cast 升 fp32 覆写 buf_[slot]。
        int64_t k = splitAxis_;
        int64_t off = CalcInputOffset(coord, td_->input_strides[inputIdx]);
        auto params = nddmaParams_[inputIdx];
        int64_t k_nd = RANK - 1 - k;
        int64_t inAcc = 1;
        for (int64_t nd = 0; nd < ND; ++nd) {
            if (nd == k_nd) params.loopInfo.loopSize[nd] = a_i_seg;
            params.loopInfo.loopDstStride[nd] = inAcc;
            inAcc *= params.loopInfo.loopSize[nd];
        }
        static constexpr AscendC::NdDmaConfig cfg = { false, AscendC::NdDmaConfig::unsetPad,
                                                      AscendC::NdDmaConfig::unsetPad, false };
        AscendC::DataCopy<D_T, ND, cfg>(castBuf_.template Get<D_T>(), gmIn_[inputIdx][off], params);
        // castBuf NDDMA(MTE2) → Cast(V) 正向 + castBuf 串行单 temp 复用：用 PipeBarrier<PIPE_ALL> 收口，
        //   避免与 Process 主循环共享 evMTE2_V_/evV_MTE2_ 的 serial-shared-ID 计数错位
        //   （7c 实测：fp16/bf16 路径 CopyInBrc(rstd/mean) 结果被这种错位污染成 UB 垃圾 → tmptwo/dgx NaN）。
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(buf_[slot].template Get<float>(), castBuf_.template Get<D_T>(),
                      AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(count));   // 升精度 CAST_NONE
        AscendC::PipeBarrier<PIPE_ALL>();                                            // Cast(V) 完成 → 后续可读/可覆写
    }
}

// ════════════════════════════════════════════════════════════════════
// CopyOutOne：tail-aware DataCopyPad 写回（copyout_writeback I1：统一 DataCopyPad）
//   dx/dgx 按 D_T（半精度先 Cast_RINT 降）；dbeta/dgamma 恒 fp32。
// ════════════════════════════════════════════════════════════════════
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::CopyOutOne(
    const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg)
{
    int64_t off = CalcOutputOffset(coord, td_->output_strides[outputIdx]);
    int64_t inner = 1;
    for (int64_t d = splitAxis_ + 1; d < RANK; ++d) inner *= td_->max_bro_shape[d];
    int64_t cnt = ((td_->output_shapes[outputIdx][splitAxis_] == 1) ? 1 : a_i_seg) * inner;
    AscendC::DataCopyExtParams ext;
    ext.blockCount = 1;
    ext.srcStride  = 0;
    ext.dstStride  = 0;
    if (outputIdx == kOutDx || outputIdx == kOutDgx) {
        if constexpr (kNeedCast) {
            // dx/dgx 半精度：fp32 原地 Cast 降精度（CAST_RINT，bf16 强制）→ castBuf → DataCopyPad。
            AscendC::Cast(castBuf_.template Get<D_T>(), buf_[slot].template Get<float>(),
                          AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(cnt));
            SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
            WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
            ext.blockLen = static_cast<uint32_t>(cnt * sizeof(D_T));
            AscendC::DataCopyPad(gmOut_[outputIdx][off], castBuf_.template Get<D_T>(), ext);
        } else {
            ext.blockLen = static_cast<uint32_t>(cnt * sizeof(D_T));
            AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[slot].template Get<D_T>(), ext);
        }
    }
}

// ════════════════════════════════════════════════════════════════════
// REDUCE bisection VF（needs_bisection=true 路径；reducer=sum → identity=0.0f）
// ════════════════════════════════════════════════════════════════════

// ClearCacheTreeVf：整个 cacheBuf 清 identity（sum → 0.0f）。每个 A 外层 chunk 进入前调。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::ClearCacheTreeVf(int cacheSlot)
{
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(cacheBuf_[cacheSlot].template Get<float>().GetPhyAddr());
    const uint32_t totalElems = static_cast<uint32_t>(cacheBufElems_);
    const uint16_t rep = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> zReg;
        AscendC::Reg::Duplicate(zReg, 0.0f);                 // reducer=sum → identity=0.0f
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = totalElems;
        for (uint16_t i = 0; i < rep; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);   // UpdateMask 内部递减 remaining，禁手动减
            AscendC::Reg::StoreAlign(base + off, zReg, mask);
        }
    }
}

// ClearRowTailAlignedVf：清单 A 行 [rValid, rBundle) 段填 identity（0.0f），**StoreAlign 起点恒 64(VL) 对齐、终点恒
//   rBundle（64 对齐）**，杜绝非对齐起址 / 末尾整寄存器写越界（issue 03 bug B 同族：rValid 非 64 对齐时旧实现
//   `StoreAlign(base+rValid)` 起址非对齐 + 末段 64-lane 整写溢出 tmpBuf → aivec 340 / errcode 95）。
//   做法（canonical ClearPadVf 三段 mask 范式，05 §6）：首窗 winStart=FloorAlign(rValid,VL) → 用 mask 仅清
//   [rValid, winStart+VL)（保留窗内 [winStart, rValid) 真实数据）；其余整窗全清，末窗止于 rBundle（已 64 对齐 → 不溢出）。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::ClearRowTailAlignedVf(
    __ubuf__ float* rowBase, uint32_t rBundle, uint32_t rValid)
{
    if (rValid >= rBundle) return;                           // full chunk / 无 pad：noop
    const uint32_t winStart = (rValid / kRepF32) * kRepF32;  // 首窗 64 对齐下取整（StoreAlign 起址恒对齐）
    const uint32_t headValid = rValid - winStart;            // 首窗内需保留的真实 lane 数 [0, headValid)
    const int32_t  winStartI = static_cast<int32_t>(winStart);
    const uint32_t fullWins = (rBundle - winStart) / kRepF32 - 1; // 首窗后剩余整窗数（rBundle、winStart 均 64 对齐 → 整数）
    const uint16_t fullU16 = static_cast<uint16_t>(fullWins);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> idReg;
        AscendC::Reg::Duplicate(idReg, 0.0f);                // identity=0.0f（sum）
        // 首窗 mask：保留 [0, headValid)（真实数据），清 [headValid, 64)。headValid==0 时退化为全清。
        uint32_t cntHead = headValid;
        AscendC::Reg::MaskReg keepHead = AscendC::Reg::UpdateMask<float>(cntHead);  // 低 headValid lane=1
        AscendC::Reg::MaskReg allMask  = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg headPad;
        AscendC::Reg::Not(headPad, keepHead, allMask);       // 清 [headValid, 64)
        AscendC::Reg::StoreAlign(rowBase + winStartI, idReg, headPad);              // 首窗：仅清 pad 区，保真实数据
        for (uint16_t w = 0; w < fullU16; ++w) {                                    // 其余整窗全清（起址、终点恒 64 对齐）
            int32_t off = winStartI + (static_cast<int32_t>(w) + 1) * static_cast<int32_t>(kRepF32);
            AscendC::Reg::StoreAlign(rowBase + off, idReg, allMask);
        }
    }
}

// ClearChunkExtensionVf：bundled [aBundle, rBundle] 布局，逐 A 行清行尾 [rValid, rBundle) 填 identity（0.0f）。
//   MergeTmpBuf 之前每侧各清（chunk 间 extension / 上轮 stale，trap-008）。full chunk（rValid>=rBundle）早返回。
//   ⚠ issue 03 bug B 修复：改走 ClearRowTailAlignedVf（StoreAlign 起址恒 64 对齐 + 末尾不溢出），逐 A 行调用。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::ClearChunkExtensionVf(
    int tmpSlot, uint32_t aBundle, uint32_t rBundle, uint32_t rValid)
{
    if (rValid >= rBundle) return;                           // full chunk：noop
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(tmpBuf_[tmpSlot].template Get<float>().GetPhyAddr());
    for (uint32_t a = 0; a < aBundle; ++a) {
        ClearRowTailAlignedVf(base + a * rBundle, rBundle, rValid);   // 行基址 = a*rBundle（rBundle 64 对齐 → 行基址对齐）
    }
}

// ClearPadVf：REDUCE-A tail R 逐 A 行清行尾 [rValid, rBundle) 填 identity（validR=max(main,tail)，trap-006）。MergeTmpBuf 之后。
//   语义与 ClearChunkExtensionVf 同（bundled 逐行），区别在调用时机（merge 后单块、validR=max）。
//   ⚠ issue 03 bug B 修复：同样改走 ClearRowTailAlignedVf（对齐安全）。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::ClearPadVf(
    int tmpSlot, uint32_t aBundle, uint32_t rBundle, uint32_t rValid)
{
    if (rValid >= rBundle) return;
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(tmpBuf_[tmpSlot].template Get<float>().GetPhyAddr());
    for (uint32_t a = 0; a < aBundle; ++a) {
        ClearRowTailAlignedVf(base + a * rBundle, rBundle, rValid);
    }
}

// MergeTmpBufVf：Phase A 主-尾配对 vadd —— tmpBuf_[0] += tmpBuf_[1]（op = Reducer::combine = Reg::Add）。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::MergeTmpBufVf()
{
    __ubuf__ float* p0 = reinterpret_cast<__ubuf__ float*>(tmpBuf_[0].template Get<float>().GetPhyAddr());
    __ubuf__ float* p1 = reinterpret_cast<__ubuf__ float*>(tmpBuf_[1].template Get<float>().GetPhyAddr());
    const uint32_t totalElems = static_cast<uint32_t>(tmpSlotElems_);
    const uint16_t rep = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = totalElems;
        for (uint16_t i = 0; i < rep; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::LoadAlign(aReg, p0 + off);
            AscendC::Reg::LoadAlign(bReg, p1 + off);
            AscendC::Reg::Add(aReg, aReg, bReg, mask);       // Reducer::combine
            AscendC::Reg::StoreAlign(p0 + off, aReg, mask);
        }
    }
}

// ReduceAlongR：AscendC::ReduceSum<fp32, AR/RA>；src=tmpBuf_[0]，dst=tmpBuf_[1]（src/dst 物理隔离，H14 禁 in-place）。
//   srcInnerPad=true（DAV_3510 tail 必须 true）；isReuseSource=true（复用 src 内存）。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::ReduceAlongR(
    int srcSlot, int dstSlot, uint32_t outerN, uint32_t innerN)
{
    auto src = tmpBuf_[srcSlot].template Get<float>();
    auto dst = tmpBuf_[dstSlot].template Get<float>();
    if constexpr (isTailR) {
        uint32_t srcShape[2] = {outerN, innerN};            // AR：外=A bundle，内=R bundle
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
            dst, src, srcShape, /*srcInnerPad=*/true);
    } else {
        uint32_t srcShape[2] = {outerN, innerN};            // RA：外=R bundle，内=A bundle
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
            dst, src, srcShape, /*srcInnerPad=*/true);
    }
}

// DoCachingVf：ReduceSum 结果（tmpBuf_[1] 前 laneN）→ cacheBuf 完全二叉树 level cacheID（先吸收低层后覆写本层）。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::DoCachingVf(
    int cacheSlot, uint16_t cacheID, uint32_t laneN)
{
    __ubuf__ float* srcPtr   = reinterpret_cast<__ubuf__ float*>(tmpBuf_[1].template Get<float>().GetPhyAddr());
    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_[cacheSlot].template Get<float>().GetPhyAddr());
    const uint32_t levelStride = (laneN + kBlockF32 - 1) / kBlockF32 * kBlockF32;   // 32B 对齐层步距（≥8）
    const int32_t  levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);
    const uint16_t rep = static_cast<uint16_t>((laneN + kRepF32U - 1) / kRepF32U);
    const uint16_t cacheLvlU16 = cacheID;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = laneN;
        for (uint16_t i = 0; i < rep; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::LoadAlign(aReg, srcPtr + off);
            for (uint16_t j = 0; j < cacheLvlU16; ++j) {            // 吸收低层
                int32_t jOff = static_cast<int32_t>(j) * static_cast<int32_t>(levelStride) + off;
                AscendC::Reg::LoadAlign(bReg, cachePtr + jOff);
                AscendC::Reg::Add(aReg, aReg, bReg, mask);
            }
            AscendC::Reg::StoreAlign(cachePtr + levelOff + off, aReg, mask);   // 覆写本层
        }
    }
}

// ════════════════════════════════════════════════════════════════════
// Process：normal 路径主循环（fused-A 线性分核；外层非 norm 行 chunk）
//   每行翻译自 02-pseudo §7-a；同步插入自 §7-c。
// ════════════════════════════════════════════════════════════════════
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::Process()
{
    evMTE2_V_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
    evV_MTE2_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
    evV_MTE3_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
    evMTE3_V_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V));
    evMTE3_MTE2_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    evMTE2_S_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S));   // bug A

    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    // 注：blockDim==usedCoreNum（host SetBlockDim），故所有被拉起的核 blockIdx<usedCoreNum，
    //   下方早退仅守极端越界；不可在 SyncAll 前对部分核早退（否则 SyncAll 死锁）。
    if (td_->usedCoreNum <= 0) return;

    // 内层连续元素数（split 轴之后的维度乘积）。
    int64_t innerCount = 1;
    for (int64_t d = splitAxis_ + 1; d < RANK; ++d) innerCount *= td_->max_bro_shape[d];

    // ── MED-1 跨核 AtomicAdd GM 预清零（7c 实测暴露：SetNeedAtomic(true) 在 aclnn 单算子路径不可靠地
    //    预清 output GM → 多核 dbeta/dgamma 漏贡献 max_abs_err≈10~30）。改为 kernel 内自清：
    //    usedCoreNum>1 时 core 0 把 dbeta/dgamma GM 段清 0 → V_MTE3 刷写 → SyncAll 全核屏障保证清零
    //    对所有核可见后再进 REDUCE-B AtomicAdd。单核（usedCoreNum==1）无跨核竞争，跳过（无 SyncAll 开销）。──
    const int64_t mElems = innerCount;                         // dbeta/dgamma = M 元素（gamma shape）
    // 单 chunk 零缓冲容量（buf_[kSlotDgx] = per_buf_bytes/4 ≤ cap）；大 M 分 chunk 清零，防越界（流式重写）。
    const int64_t zCap = td_->per_buf_bytes / static_cast<int64_t>(sizeof(float));
    if (td_->usedCoreNum > 1) {
        if (blockIdx == 0 && mElems > 0) {
            // buf_[kSlotDgx] 借作零缓冲（此刻未用）：先 Duplicate 0 填满一 chunk，再分段 DataCopyPad 写 dbeta/dgamma GM。
            __ubuf__ float* zbase = reinterpret_cast<__ubuf__ float*>(
                buf_[kSlotDgx].template Get<float>().GetPhyAddr());
            const uint32_t fillLen = static_cast<uint32_t>((mElems < zCap) ? mElems : zCap);
            const uint16_t zrep = static_cast<uint16_t>((fillLen + kRepF32U - 1) / kRepF32U);
            __VEC_SCOPE__ {
                AscendC::Reg::RegTensor<float> z; AscendC::Reg::Duplicate(z, 0.0f);
                AscendC::Reg::MaskReg mask; uint32_t remaining = fillLen;
                for (uint16_t i = 0; i < zrep; ++i) {
                    int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
                    mask = AscendC::Reg::UpdateMask<float>(remaining);
                    AscendC::Reg::StoreAlign(zbase + off, z, mask);
                }
            }
            SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
            WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
            // 分段写：每段 ≤ zCap 个 fp32（mElems 可能 > cap，须 chunk，§0bis 大 M 防越界）。
            for (int64_t z0 = 0; z0 < mElems; z0 += zCap) {
                const int64_t seg = ((mElems - z0) < zCap) ? (mElems - z0) : zCap;
                AscendC::DataCopyExtParams zext;
                zext.blockCount = 1;
                zext.blockLen = static_cast<uint32_t>(seg * static_cast<int64_t>(sizeof(float)));
                zext.srcStride = 0; zext.dstStride = 0;
                AscendC::DataCopyPad(gmOutF_[kOutDbeta][z0],  buf_[kSlotDgx].template Get<float>(), zext);
                AscendC::DataCopyPad(gmOutF_[kOutDgamma][z0], buf_[kSlotDgx].template Get<float>(), zext);
            }
            SetFlag<HardEvent::MTE3_V>(evMTE3_V_);            // 清零写出完成
            WaitFlag<HardEvent::MTE3_V>(evMTE3_V_);
        }
        AscendC::SyncAll();                                   // 全核屏障：清零对所有核可见后再 AtomicAdd
    }

    int64_t start = 0, end = 0;
    GetCoreRange(blockIdx, td_->multicore.tiles_main, td_->multicore.cores_tail, start, end);

    // 流式几何：rBundle = 单 chunk 对齐宽（rUbFactorAlignA ≤ cap → buf 永不越界，§0bis.4）。
    const uint32_t rBundle = static_cast<uint32_t>(td_->rUbFactorAlignA * td_->innerRProdAlign);

    int64_t coord[8] = {};
    for (int64_t flat = start; flat < end; ++flat) {
        FlatToEffectiveCoord(flat, splitAxis_, td_->split.a_i, td_->split.a_o, coord);

        if (flat != start) WaitFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2_); // 循环间反向

        // ══════════════ Pass 1：沿 M 流式分块 + REDUCE-A bisection 求 dvar/dmean ══════════════
        //   每 tile=1 个 P 行。两条独立流式 sweep（kind=0:t_dvar / kind=1:t_dmean）逐 M-chunk 折进 cacheBufA
        //   二分树 → 树根×oneDiv → dvar(lane0,kSlotDvar) / dmean(lane0,kSlotDmean)，跨 Pass 保留（a 量行标量）。
        //   小 M（rLoopCntTotalA=1）退化单 chunk（无 Phase A 配对，等价现 M≤2048 已 PASS 行为）。
        ReduceAStreamSweep(coord, kSlotDvar,  /*kind=*/0, rBundle);   // t_dvar = tmpone·tmptwo·rstd³
        ReduceAStreamSweep(coord, kSlotDmean, /*kind=*/1, rBundle);   // t_dmean = tmpone·rstd

        // ══════════════ Pass 2：沿 M 重扫回算 dgx/dx + REDUCE-B(dbeta/dgamma) ══════════════
        //   逐 M-chunk 重载 6 路 + 重算 tmpone/tmptwo/a1 → DgxVF → CopyOut dgx/dx（HIGH-2 同槽拆时序）；
        //   t_dg=dy·rstd·tmptwo 折 REDUCE-B → AtomicAdd dgamma_gm[chunk M 段]；dy → AtomicAdd dbeta_gm[chunk M 段]（MED-1）。
        for (int64_t j = 0; j < td_->rLoopCntTotalA; ++j) {
            ProcessOneRChunkPass2(coord, j, rBundle);
        }

        if (flat != end - 1) SetFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2_);   // 循环间反向
    }

    AscendC::PipeBarrier<PIPE_ALL>();   // 退出排空（强制收尾，否则末轮未落盘 / 上板挂死）
}


// ════════════════════════════════════════════════════════════════════
// 流式 2-pass 实现（§0bis / 02-pseudo §7-stream）：buf 只装 1 chunk（rLen≤cap），逐 M-chunk 流式遍历。
//   本算子 split 落 P 段最内、norm(M) 最内连续 → 每 tile=1 个 P 行。
// ════════════════════════════════════════════════════════════════════

// RLenOfChunkStream：第 `chunk` 个 M-chunk 的有效 norm 元素数（满 chunk=rUbFactorA；末 chunk=余段）。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline uint32_t DeepNormGradRegbaseKernel<DType, RANK, isTailR>::RLenOfChunkStream(int64_t chunk) const
{
    const int64_t rUb = td_->rUbFactorA;
    const int64_t startM = chunk * rUb;
    if (startM >= td_->normN) return 0;                       // 越界 chunk（守正确性）
    const int64_t rem = td_->normN - startM;
    return static_cast<uint32_t>((rem >= rUb) ? rUb : rem);   // 末 chunk 余段
}

// CopyInChunkRow：把单输入的本 chunk 切片载入 buf_[slot]（fp32）。
//   alongM=true（dy/x/gx/gamma 沿 M 变化）：连续 rLen 切片，GM 偏移 = 行基址 + mOff。
//   alongM=false（mean/rstd 沿 M 广播，恒 fp32）：本 P 行 1 标量 → DataCopyPad 读 1 → Reg::Duplicate 填 rLen。
//   半精度 alongM 输入：DataCopyPad 落 castBuf(D_T) → Cast(CAST_NONE) 升 fp32 写 buf_[slot]（串行单 temp）。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::CopyInChunkRow(
    const int64_t* coord, int inputIdx, int slot, int64_t mOff, uint32_t rLen, bool alongM)
{
    const int64_t baseOff = CalcInputOffset(coord, td_->input_strides[inputIdx]);   // 行基址（广播轴 stride=0）
    AscendC::DataCopyExtParams ext;
    ext.blockCount = 1;
    ext.srcStride = 0; ext.dstStride = 0;
    if (!alongM) {
        // mean/rstd 沿 M 广播（恒 fp32）：读本 P 行 1 个标量 → Duplicate 填 rLen。
        AscendC::DataCopyPadExtParams<float> padOne{false, 0, 0, 0.0f};
        ext.blockLen = static_cast<uint32_t>(sizeof(float));
        AscendC::DataCopyPad(buf_[slot].template Get<float>(), gmInF_[inputIdx][baseOff], ext, padOne);
        // ⚠ bug A 修复：scalar 单点读 base[0] 走 SU/标量通路，需 MTE2→S 同步保证 DataCopyPad(MTE2) 已完成。
        //   原仅发 MTE2_V（只对 Vector 引擎可见），scalar 读可能取到 DMA 未完成的旧/垃圾值 → mean/rstd 标量全错
        //   → dgamma/dx/dgx 错（dbeta=sum dy 不依赖 mean/rstd 故唯独正确）。改用 MTE2_S 配对。
        SetFlag<HardEvent::MTE2_S>(evMTE2_S_);
        WaitFlag<HardEvent::MTE2_S>(evMTE2_S_);
        __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(buf_[slot].template Get<float>().GetPhyAddr());
        const float sval = base[0];                                                  // 单标量（UB scalar 读，MTE2_S 后安全）
        const uint16_t rep = static_cast<uint16_t>((rLen + kRepF32U - 1) / kRepF32U);
        __VEC_SCOPE__ {
            AscendC::Reg::RegTensor<float> r; AscendC::Reg::Duplicate(r, sval);
            AscendC::Reg::MaskReg mask; uint32_t remaining = rLen;
            for (uint16_t i = 0; i < rep; ++i) {
                int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
                mask = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::StoreAlign(base + off, r, mask);
            }
        }
        return;
    }
    // dy/x/gx/gamma 沿 M 变化：连续 rLen 切片。
    if constexpr (kNeedCast) {
        // 半精度：DataCopyPad 落 castBuf(D_T) → Cast 升 fp32。
        AscendC::DataCopyPadExtParams<D_T> padH{false, 0, 0, static_cast<D_T>(0)};
        ext.blockLen = static_cast<uint32_t>(rLen * sizeof(D_T));
        AscendC::DataCopyPad(castBuf_.template Get<D_T>(), gmIn_[inputIdx][baseOff + mOff], ext, padH);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(buf_[slot].template Get<float>(), castBuf_.template Get<D_T>(),
                      AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(rLen));
        AscendC::PipeBarrier<PIPE_ALL>();
    } else {
        // fp32 主路输入（dy/gamma/x/gx，alongM=true 永不命中 mean/rstd）：必须用已初始化的 gmIn_[idx]
        //   （fp32 时 kNeedCast=false → 本 else 分支仅 D_T=float 实例化，gmIn_ 即 GlobalTensor<float>）。
        //   ⚠ issue 02 修复：原误用 gmInF_[inputIdx]，但 gmInF_ 仅对 kInMean/kInRstd SetGlobalBuffer，
        //   主路 slot 是未初始化野基址（0）→ DataCopyPad GM 越界 errcode 95 / 507035（所有 fp32 M 崩）。
        //   参照 line 364 srcIsFp32 范式：主路恒走 gmIn_(D_T)，仅 mean/rstd 走 gmInF_（本分支 alongM=false 已处理）。
        AscendC::DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
        ext.blockLen = static_cast<uint32_t>(rLen * sizeof(float));
        AscendC::DataCopyPad(buf_[slot].template Get<float>(), gmIn_[inputIdx][baseOff + mOff], ext, padF);
    }
}

// ProcessOneRChunkPass1：CopyIn 6 路本 chunk + 算 tmpone/tmptwo + 按 kind 算 t_dvar 或 t_dmean → tmpBuf_[slot]。
//   kind=0 → t_dvar=tmpone·tmptwo·rstd³；kind=1 → t_dmean=tmpone·rstd。末尾 ClearChunkExtension（merge 前清扩展段）。
//   临时槽借用（无跨 Pass 冲突）：gamma→kSlotTmpone（被 tmpone 覆写）、gx→kSlotTdvar、mean→kSlotDmean（本 sweep 内消耗，
//   dvar sweep 先于 dmean sweep，kSlotDmean 在 dmean sweep 才存最终 dmean，Pass1 sweep 内借用安全）。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::ProcessOneRChunkPass1(
    const int64_t* coord, int64_t chunk, int slot, int kind)
{
    const uint32_t rLen = RLenOfChunkStream(chunk);
    const int64_t  mOff = chunk * td_->rUbFactorA;
    // ── chunk 边界全流水屏障（保守同步）：保证上一 chunk/上一 sweep 对 buf_/tmpBuf 的 V/MTE3 读写全部完成，
    //    再让本 chunk 的 CopyIn(MTE2) 覆写 buf_（消跨 chunk WAR/RAW；流式重写正确性优先，性能可后续优化）。──
    AscendC::PipeBarrier<PIPE_ALL>();
    // CopyIn 6 路本 chunk（fp32 槽内）。
    CopyInChunkRow(coord, kInDy,    kSlotDyf,    mOff, rLen, /*alongM=*/true);
    CopyInChunkRow(coord, kInRstd,  kSlotRstd,   mOff, rLen, /*alongM=*/false);
    CopyInChunkRow(coord, kInGamma, kSlotTmpone, mOff, rLen, /*alongM=*/true);   // gamma → 临时 kSlotTmpone
    CopyInChunkRow(coord, kInX,     kSlotTmptwo, mOff, rLen, /*alongM=*/true);
    CopyInChunkRow(coord, kInGx,    kSlotTdvar,  mOff, rLen, /*alongM=*/true);   // gx → 临时 kSlotTdvar
    CopyInChunkRow(coord, kInMean,  kSlotDmean,  mOff, rLen, /*alongM=*/false);  // mean → 临时 kSlotDmean
    SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);

    const uint32_t count = rLen;
    const uint16_t rep   = AscendC::CeilDivision(count, VL);
    // tmpone = dy·gamma（kSlotTmpone 原地覆写 gamma）。
    asc_vf_call<MulVF<float>>((__ubuf__ float*)buf_[kSlotTmpone].template Get<float>().GetPhyAddr(),
                              (__ubuf__ float*)buf_[kSlotDyf].template Get<float>().GetPhyAddr(),
                              (__ubuf__ float*)buf_[kSlotTmpone].template Get<float>().GetPhyAddr(),
                              count, VL, rep);
    // tmptwo = (alpha·x + gx) − mean（kSlotTmptwo 原地）。
    asc_vf_call<TmptwoVF<float>>((__ubuf__ float*)buf_[kSlotTmptwo].template Get<float>().GetPhyAddr(),
                                 (__ubuf__ float*)buf_[kSlotTmptwo].template Get<float>().GetPhyAddr(),
                                 (__ubuf__ float*)buf_[kSlotTdvar].template Get<float>().GetPhyAddr(),
                                 (__ubuf__ float*)buf_[kSlotDmean].template Get<float>().GetPhyAddr(),
                                 alpha_, count, VL, rep);
    __ubuf__ float* tmpDst = reinterpret_cast<__ubuf__ float*>(tmpBuf_[slot].template Get<float>().GetPhyAddr());
    if (kind == 0) {
        asc_vf_call<TdvarPreVF<float>>(tmpDst,
                                       (__ubuf__ float*)buf_[kSlotTmpone].template Get<float>().GetPhyAddr(),
                                       (__ubuf__ float*)buf_[kSlotTmptwo].template Get<float>().GetPhyAddr(),
                                       (__ubuf__ float*)buf_[kSlotRstd].template Get<float>().GetPhyAddr(),
                                       count, VL, rep);
    } else {
        asc_vf_call<MulVF<float>>(tmpDst,
                                  (__ubuf__ float*)buf_[kSlotTmpone].template Get<float>().GetPhyAddr(),
                                  (__ubuf__ float*)buf_[kSlotRstd].template Get<float>().GetPhyAddr(),
                                  count, VL, rep);
    }
    // ClearChunkExtension：partial chunk 清 [rLen, rBundle) 扩展段填 identity（merge 前每侧各清，trap-008）。
    const uint32_t rBundle = static_cast<uint32_t>(td_->rUbFactorAlignA * td_->innerRProdAlign);
    ClearChunkExtensionVf(slot, /*aBundle=*/1, rBundle, rLen);
}

// ReduceAStreamSweep：单条 REDUCE-A 流式 bisection sweep（kind=0:t_dvar / 1:t_dmean）。
//   沿 M 逐 chunk 折进 cacheBufA（cacheSlot=0）完全二叉树 → 树根×oneDiv → dstSlot（buf_ lane0，跨 Pass 保留）。
//   照搬 references/05 §4/§5 Phase A 主-尾配对 + Phase B 独立。小 M（rLoopCntTotalA=1）退化 Phase B 单 chunk。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::ReduceAStreamSweep(
    const int64_t* coord, int dstSlot, int kind, uint32_t rBundle)
{
    constexpr uint32_t aBundle = 1;                          // 单 P 行 bundle
    const uint32_t laneN = 1;                                // 本 P 行归约输出 1 lane（cache levelStride≥8 保 32B 对齐）
    ClearCacheTreeVf(0);

    // 注：buf_/tmpBuf 跨 chunk WAR/RAW 由 ProcessOneRChunkPass1 起始的 PipeBarrier<PIPE_ALL> 收口；
    //     Merge/ClearPad/Reduce/Caching 全为 V 流水线内顺序操作（tmpBuf/cacheBuf），无需额外 V_MTE2 配对。
    for (int64_t i = 0; i < bisectionTail_; ++i) {          // Phase A：主-尾配对（rLoopCntTotalA≥2 才进）
        const uint32_t rLenMain = RLenOfChunkStream(i);
        const uint32_t rLenTail = RLenOfChunkStream(i + bisectionPos_);
        ProcessOneRChunkPass1(coord, i,                 /*slot=*/0, kind);   // 主块 → tmpBuf_[0]
        ProcessOneRChunkPass1(coord, i + bisectionPos_, /*slot=*/1, kind);   // 尾块 → tmpBuf_[1]
        MergeTmpBufVf();
        if constexpr (isTailR) {
            uint32_t validR = (rLenMain >= rLenTail) ? rLenMain : rLenTail;   // trap-006：max 不用 min
            ClearPadVf(0, aBundle, rBundle, validR);
        }
        ReduceAlongR(0, 1, aBundle, rBundle);
        DoCachingVf(0, GetCacheID(i), laneN);
    }
    for (int64_t i = bisectionTail_; i < bisectionPos_; ++i) {   // Phase B：独立单 chunk
        const uint32_t rLen = RLenOfChunkStream(i);
        ProcessOneRChunkPass1(coord, i, /*slot=*/0, kind);
        if constexpr (isTailR) {
            ClearPadVf(0, aBundle, rBundle, rLen);
        }
        ReduceAlongR(0, 1, aBundle, rBundle);
        DoCachingVf(0, GetCacheID(i), laneN);
    }
    // 树根（cacheCountA_-1 层）lane0 → dstSlot ×oneDiv（PostElewise）。
    {
        __ubuf__ float* cacheBase = reinterpret_cast<__ubuf__ float*>(cacheBuf_[0].template Get<float>().GetPhyAddr());
        const uint32_t levelStride = (laneN + kBlockF32 - 1) / kBlockF32 * kBlockF32;
        const int32_t rootOff = static_cast<int32_t>(cacheCountA_ - 1) * static_cast<int32_t>(levelStride);
        __ubuf__ float* dstBase = reinterpret_cast<__ubuf__ float*>(buf_[dstSlot].template Get<float>().GetPhyAddr());
        __VEC_SCOPE__ {
            AscendC::Reg::RegTensor<float> rReg; AscendC::Reg::MaskReg mask; uint32_t remaining = laneN;
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::LoadAlign(rReg, cacheBase + rootOff);
            AscendC::Reg::StoreAlign(dstBase, rReg, mask);
        }
    }
    AscendC::Muls(buf_[dstSlot].template Get<float>(), buf_[dstSlot].template Get<float>(),
                  oneDiv_, static_cast<int32_t>(laneN));       // dvar/dmean = oneDiv × sum
}

// ProcessOneRChunkPass2：重载 6 路本 chunk + 重算 tmpone/tmptwo/a1 → DgxVF → CopyOut dgx/dx（HIGH-2 同槽拆时序）；
//   REDUCE-B：t_dg=dy·rstd·tmptwo → AtomicAdd dgamma_gm[chunk M 段]；dy → AtomicAdd dbeta_gm[chunk M 段]（MED-1）。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::ProcessOneRChunkPass2(
    const int64_t* coord, int64_t chunk, uint32_t rBundle)
{
    (void)rBundle;
    const uint32_t rLen = RLenOfChunkStream(chunk);
    if (rLen == 0) return;
    const int64_t  mOff = chunk * td_->rUbFactorA;
    // chunk 边界全流水屏障（保守同步）：保证上一 chunk 对 buf_ 的 V 读 + MTE3 输出/原子写全部完成，
    //   再让本 chunk CopyIn(MTE2) 覆写 buf_（消跨 chunk WAR）。
    AscendC::PipeBarrier<PIPE_ALL>();
    // ── 重载 6 路本 chunk + 重算 tmpone/tmptwo/a1（不常驻，§0bis.5）──
    CopyInChunkRow(coord, kInDy,    kSlotDyf,    mOff, rLen, /*alongM=*/true);
    CopyInChunkRow(coord, kInRstd,  kSlotRstd,   mOff, rLen, /*alongM=*/false);
    CopyInChunkRow(coord, kInGamma, kSlotTmpone, mOff, rLen, /*alongM=*/true);   // gamma → 临时 kSlotTmpone
    CopyInChunkRow(coord, kInX,     kSlotTmptwo, mOff, rLen, /*alongM=*/true);
    CopyInChunkRow(coord, kInGx,    kSlotTdvar,  mOff, rLen, /*alongM=*/true);   // gx → 临时 kSlotTdvar
    CopyInChunkRow(coord, kInMean,  kSlotTdmean, mOff, rLen, /*alongM=*/false);  // mean → 临时 kSlotTdmean
    SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);

    const uint32_t count = rLen;
    const uint16_t rep   = AscendC::CeilDivision(count, VL);
    asc_vf_call<MulVF<float>>((__ubuf__ float*)buf_[kSlotTmpone].template Get<float>().GetPhyAddr(),    // tmpone=dy·gamma
                              (__ubuf__ float*)buf_[kSlotDyf].template Get<float>().GetPhyAddr(),
                              (__ubuf__ float*)buf_[kSlotTmpone].template Get<float>().GetPhyAddr(),
                              count, VL, rep);
    asc_vf_call<TmptwoVF<float>>((__ubuf__ float*)buf_[kSlotTmptwo].template Get<float>().GetPhyAddr(),  // tmptwo
                                 (__ubuf__ float*)buf_[kSlotTmptwo].template Get<float>().GetPhyAddr(),
                                 (__ubuf__ float*)buf_[kSlotTdvar].template Get<float>().GetPhyAddr(),
                                 (__ubuf__ float*)buf_[kSlotTdmean].template Get<float>().GetPhyAddr(),
                                 alpha_, count, VL, rep);
    asc_vf_call<MulVF<float>>((__ubuf__ float*)buf_[kSlotTdmean].template Get<float>().GetPhyAddr(),     // a1=tmpone·rstd
                              (__ubuf__ float*)buf_[kSlotTmpone].template Get<float>().GetPhyAddr(),
                              (__ubuf__ float*)buf_[kSlotRstd].template Get<float>().GetPhyAddr(),
                              count, VL, rep);
    // ── 回算 dgx = a1 + dvar·tmptwo + dmean（dvar/dmean 沿 M Reg::Duplicate 广播，HIGH-1'）──
    //   单 P 行：aBundle=1，mValid=rLen，rowStride=rLen；dvar/dmean 取 lane0 标量。
    asc_vf_call<DgxVF<float>>((__ubuf__ float*)buf_[kSlotDgx].template Get<float>().GetPhyAddr(),
                              (__ubuf__ float*)buf_[kSlotTdmean].template Get<float>().GetPhyAddr(),    // a1
                              (__ubuf__ float*)buf_[kSlotDvar].template Get<float>().GetPhyAddr(),      // dvar lane0
                              (__ubuf__ float*)buf_[kSlotTmptwo].template Get<float>().GetPhyAddr(),    // tmptwo
                              (__ubuf__ float*)buf_[kSlotDmean].template Get<float>().GetPhyAddr(),     // dmean lane0
                              /*aBundle=*/1, /*mValid=*/count, /*rowStride=*/count, VL);
    // ── HIGH-2 方案 B：dgx 先 CopyOut 搬出 → 原地 Muls(alpha) 算 dx → CopyOut dx（同槽拆时序）──
    AscendC::DataCopyExtParams extDg;
    extDg.blockCount = 1; extDg.srcStride = 0; extDg.dstStride = 0;
    const int64_t dgxOff = CalcOutputOffset(coord, td_->output_strides[kOutDgx]) + mOff;
    const int64_t dxOff  = CalcOutputOffset(coord, td_->output_strides[kOutDx])  + mOff;
    SetFlag<HardEvent::V_MTE3>(evV_MTE3_);                       // ① dgx(V) → dgx CopyOut(MTE3)
    WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
    if constexpr (kNeedCast) {
        AscendC::Cast(castBuf_.template Get<D_T>(), buf_[kSlotDgx].template Get<float>(),
                      AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(count));
        SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
        WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
        extDg.blockLen = static_cast<uint32_t>(count * sizeof(D_T));
        AscendC::DataCopyPad(gmOut_[kOutDgx][dgxOff], castBuf_.template Get<D_T>(), extDg);
    } else {
        extDg.blockLen = static_cast<uint32_t>(count * sizeof(float));
        AscendC::DataCopyPad(gmOut_[kOutDgx][dgxOff], buf_[kSlotDgx].template Get<float>(), extDg);
    }
    SetFlag<HardEvent::MTE3_V>(evMTE3_V_);                       // ② dgx CopyOut(MTE3) 读完 → 原地改写(V)（WAR）
    WaitFlag<HardEvent::MTE3_V>(evMTE3_V_);
    AscendC::Muls(buf_[kSlotDgx].template Get<float>(), buf_[kSlotDgx].template Get<float>(),  // dx=alpha·dgx 原地
                  alpha_, static_cast<int32_t>(count));
    SetFlag<HardEvent::V_MTE3>(evV_MTE3_);                       // ③ dx(V) → dx CopyOut(MTE3)
    WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
    AscendC::DataCopyExtParams extDx;
    extDx.blockCount = 1; extDx.srcStride = 0; extDx.dstStride = 0;
    if constexpr (kNeedCast) {
        AscendC::Cast(castBuf_.template Get<D_T>(), buf_[kSlotDgx].template Get<float>(),
                      AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(count));
        SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
        WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
        extDx.blockLen = static_cast<uint32_t>(count * sizeof(D_T));
        AscendC::DataCopyPad(gmOut_[kOutDx][dxOff], castBuf_.template Get<D_T>(), extDx);
    } else {
        extDx.blockLen = static_cast<uint32_t>(count * sizeof(float));
        AscendC::DataCopyPad(gmOut_[kOutDx][dxOff], buf_[kSlotDgx].template Get<float>(), extDx);
    }
    // ── REDUCE-B 沿 P：本 chunk M 段 AtomicAdd dbeta/dgamma（MED-1，host GM 预清零；P 维 stride=0 → 同 M 段）──
    const int64_t dbetaOff  = CalcOutputOffset(coord, td_->output_strides[kOutDbeta])  + mOff;
    const int64_t dgammaOff = CalcOutputOffset(coord, td_->output_strides[kOutDgamma]) + mOff;
    asc_vf_call<TdgPreVF<float>>((__ubuf__ float*)buf_[kSlotTdvar].template Get<float>().GetPhyAddr(),  // t_dg=dy·rstd·tmptwo
                                 (__ubuf__ float*)buf_[kSlotDyf].template Get<float>().GetPhyAddr(),
                                 (__ubuf__ float*)buf_[kSlotRstd].template Get<float>().GetPhyAddr(),
                                 (__ubuf__ float*)buf_[kSlotTmptwo].template Get<float>().GetPhyAddr(),
                                 count, VL, rep);
    SetFlag<HardEvent::V_MTE3>(evV_MTE3_);                       // VF(V) 写 dyf/t_dg 完成 → AtomicAdd(MTE3) 前
    WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
    AscendC::DataCopyExtParams extB;
    extB.blockCount = 1;
    extB.blockLen = static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float)));
    extB.srcStride = 0; extB.dstStride = 0;
    AscendC::SetAtomicAdd<float>();
    AscendC::DataCopyPad(gmOutF_[kOutDbeta][dbetaOff],   buf_[kSlotDyf].template Get<float>(),   extB);  // dbeta += dy
    AscendC::DataCopyPad(gmOutF_[kOutDgamma][dgammaOff], buf_[kSlotTdvar].template Get<float>(), extB);  // dgamma += t_dg
    AscendC::SetAtomicNone();
    SetFlag<HardEvent::MTE3_V>(evMTE3_V_);                       // AtomicAdd(MTE3) 完成 → 下游覆写槽前（WAR）
    WaitFlag<HardEvent::MTE3_V>(evMTE3_V_);
}

// REDUCE-B 单遍（旧单 chunk 路径残留；流式下由 ProcessOneRChunkPass2 内联承载，本函数保留供 group/审计）。
//   本遍按 norm 维 M（=A_B）保留、非 norm 维 P（=R_B）累加；与 REDUCE-A 同 bisection 结构，cache 用 cacheBuf_[1]。
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::ReduceBOnePass(
    int srcSlot, int outFp32Idx, const int64_t* coord, int64_t a_i_seg)
{
    // REDUCE-B 物理布局（host tiling 实测口径，7c 暴露并修正）：
    //   每 tile = 单个 P 行（host split.a_i=1，splitAxis 落 P 段最内）；buf_[srcSlot] 持有本 P 行的
    //   M 维向量（count = a_i_seg×innerCount = M = normN 个连续 fp32）。
    //   dbeta[m]=sum_P(dy[p,m]) 的【跨 P 求和】= 跨 tile 累加（同核顺序 tile + 跨核），全部由 AtomicAdd
    //   承载；**tile 内不归约**。旧实现误用 ReduceSum<RA> 把本行 M 维压成 innerAProd(=1) 个 → dbeta/dgamma
    //   全错（5R 因 tiling POD 全 0 未暴露，7c 上板实测 max_abs_err≈11 暴露）。
    //   coord 的 P 分量乘 dbeta/dgamma 的 stride（gamma-shape，P 维 size=1 → stride=0）→ 各 P 行写同一
    //   GM 段 [0..M) → AtomicAdd 自然完成跨 P 求和（GM 由 SetNeedAtomic(true) 在 launch 前清零，MED-1 前提）。
    int64_t innerCount = 1;
    for (int64_t d = splitAxis_ + 1; d < RANK; ++d) innerCount *= td_->max_bro_shape[d];
    const int64_t count = a_i_seg * innerCount;          // = M（本 tile P 行 norm 维元素数）

    int64_t outOff = CalcOutputOffset(coord, td_->output_strides[outFp32Idx]);  // P 分量 stride=0 → 同段
    SetFlag<HardEvent::V_MTE3>(evV_MTE3_);               // 上游 VF（dyf 载入 / TdgPreVF）写 srcSlot 完成 → MTE3 原子写前
    WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
    AscendC::DataCopyExtParams ext;
    ext.blockCount = 1;
    ext.blockLen = static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(float)));
    ext.srcStride = 0;
    ext.dstStride = 0;
    AscendC::LocalTensor<float> srcLt = buf_[srcSlot].template Get<float>();
    AscendC::SetAtomicAdd<float>();                                  // 跨 tile / 跨核部分和原子累加
    AscendC::DataCopyPad(gmOutF_[outFp32Idx][outOff], srcLt, ext);
    AscendC::SetAtomicNone();                                        // 复位，避免污染后续非原子写
    SetFlag<HardEvent::MTE3_V>(evMTE3_V_);              // 原子写(MTE3) 完成 → 下游覆写 srcSlot 前（WAR）
    WaitFlag<HardEvent::MTE3_V>(evMTE3_V_);
}

// ════════════════════════════════════════════════════════════════════
// Group 模板（templateType=1，RSTATE gn/gt）：2D 分核 + SyncAll + SetScheduleMode(1)（trap-025）。
//   group 与 normal 同 kernel 类 / TilingData / 入口，靠 TilingKey templateType 区分。
//   本算子 group 路径处理 REDUCE 跨核 R 切分场景：Phase1 局部部分和写 workspace → SyncAll → Phase2 二段归约。
// ════════════════════════════════════════════════════════════════════
template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::InitGroup(
    GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots], GM_ADDR workspace,
    const DeepNormGradRegbaseTilingData<RANK>* td)
{
    Init(inputs, outputs, td);                                  // 复用 normal 全套初始化
    wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
}

template <typename DType, int RANK, bool isTailR>
__aicore__ inline void DeepNormGradRegbaseKernel<DType, RANK, isTailR>::ProcessGroup()
{
    // trap-025 调度：CANN 9.1.0 asc 公共 API 无 AscendC::SetScheduleMode（旧参考 API 已下线）；
    //   本算子 kernel 为 KERNEL_TYPE_AIV_ONLY（apt KERNEL_TASK_TYPE_DEFAULT），group 跨核 barrier 由
    //   AIV-only 的 AscendC::SyncAll<true>() 承载（dav_3510 SyncAllImpl AIV-only 路径），无需独立 ScheduleMode 设置。
    //   注：group 路径仅当 host SetTilingKey templateType==1 才进；本 phase 功能路径 templateType=0（normal），
    //   group 为保底分支（跨核超长 R 切分），上板验证由 Phase 7c 在命中 group 判据的 case 覆盖。
    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    if (blockIdx >= td_->usedCoreNum) { AscendC::SyncAll(); return; }
    evMTE2_V_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
    evV_MTE3_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
    evMTE2_S_    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S));   // bug A

    // Phase 1：本核局部 A/R 段部分和（复用 normal 主体逻辑的 REDUCE 路径）写 workspace。
    //   group 下 rLoopCntTotal 跨核切分，本核处理 [rStart,rEnd) 子段；几何与 normal 一致，输出落 wsGm_。
    int64_t start = 0, end = 0;
    GetCoreRange(blockIdx, td_->multicore.tiles_main, td_->multicore.cores_tail, start, end);
    int64_t coord[8] = {};
    for (int64_t flat = start; flat < end; ++flat) {
        FlatToEffectiveCoord(flat, splitAxis_, td_->split.a_i, td_->split.a_o, coord);
        // group Phase1：局部部分和写 workspace（与 normal CopyOut 同 DataCopyPad 接口，目标 = wsGm_）。
        int64_t wsOff = flat * td_->aTotalB;
        AscendC::DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.blockLen = static_cast<uint32_t>(td_->aTotalB * static_cast<int64_t>(sizeof(float)));
        ext.srcStride = 0;
        ext.dstStride = 0;
        AscendC::DataCopyPad(wsGm_[wsOff], cacheBuf_[1].template Get<float>(), ext);
    }

    AscendC::SyncAll();                                          // 所有核 workspace 写完成

    // Phase 2：二段归约 workspace[rGroupCnt, aTotalB]（消解 rGroupCnt 维）→ 最终 dbeta；blockIdx 0 主核汇总。
    //   workspace → preIn（DataCopyPad isPad=true 兜底 pad=identity）→ ReduceSum<RA> → 树根 → 写出。
    if (blockIdx == 0) {
        const int64_t aLen = td_->aTotalB;
        const int64_t aLenUb = (aLen + static_cast<int64_t>(kBlockF32) - 1) /
                               static_cast<int64_t>(kBlockF32) * static_cast<int64_t>(kBlockF32);  // CeilAlign
        // MTE2 CopyIn：workspace[rGroupCnt, aTotalB] → tmpBuf_[0]（dense [rGroupCnt, aLenUb]）。
        AscendC::DataCopyExtParams inExt;
        inExt.blockCount = static_cast<uint16_t>(td_->rGroupCnt);
        inExt.blockLen   = static_cast<uint32_t>(aLen * static_cast<int64_t>(sizeof(float)));
        inExt.srcStride  = static_cast<uint32_t>((td_->aTotalB - aLen) * static_cast<int64_t>(sizeof(float)));
        inExt.dstStride  = 0;
        // isPad=true：尾段右补 identity=0（sum），防 dummy=首元素值污染（trap-014）。
        AscendC::DataCopyPadExtParams<float> padParams{true, 0,
            static_cast<uint8_t>(aLenUb - aLen), 0.0f};
        AscendC::DataCopyPad(tmpBuf_[0].template Get<float>(), wsGm_[0], inExt, padParams);
        SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
        WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
        // ReduceSum<RA>：沿 R=rGroupCnt 归约保 A=aLenUb → tmpBuf_[1]（src/dst 物理隔离）。
        {
            auto src = tmpBuf_[0].template Get<float>();
            auto dst = tmpBuf_[1].template Get<float>();
            uint32_t srcShape[2] = {static_cast<uint32_t>(td_->rGroupCnt), static_cast<uint32_t>(aLenUb)};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
                dst, src, srcShape, /*srcInnerPad=*/true);
        }
        SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
        WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
        AscendC::DataCopyExtParams outExt;
        outExt.blockCount = 1;
        outExt.blockLen = static_cast<uint32_t>(aLen * static_cast<int64_t>(sizeof(float)));
        outExt.srcStride = 0;
        outExt.dstStride = 0;
        AscendC::DataCopyPad(gmOutF_[kOutDbeta][0], tmpBuf_[1].template Get<float>(), outExt);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// ════════════════════════════════════════════════════════════════════
// VF 函数体（broadcast 相位 5 条 + 通用 Mul；全 RegBase 寄存器版，asc_vf_call 调用）
// ════════════════════════════════════════════════════════════════════

// MulVF：dst = s0 * s1（tmpone = dy*gamma / t_dmean = tmpone*rstd）。
template <typename T>
__simd_vf__ inline void MulVF(
    __ubuf__ T* dst, __ubuf__ T* s0, __ubuf__ T* s1, uint32_t count, uint32_t oneRep, uint16_t rep)
{
    AscendC::Reg::RegTensor<T> r0, r1;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < rep; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRep);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(r0, s0, aReg);
        AscendC::Reg::LoadAlign(r1, s1, aReg);
        AscendC::Reg::Mul(r0, r0, r1, mask);
        AscendC::Reg::StoreAlign(dst, r0, aReg, mask);
    }
}

// TmptwoVF：dst = (xf*alpha + gxf) - mean（alpha 寄存器常量构造 [c]）。
template <typename T>
__simd_vf__ inline void TmptwoVF(
    __ubuf__ T* dst, __ubuf__ T* xf, __ubuf__ T* gxf, __ubuf__ T* mean, float alpha,
    uint32_t count, uint32_t oneRep, uint16_t rep)
{
    AscendC::Reg::RegTensor<T> rx, rgx, rm, ra;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < rep; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRep);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(rx, xf, aReg);
        AscendC::Reg::LoadAlign(rgx, gxf, aReg);
        AscendC::Reg::LoadAlign(rm, mean, aReg);
        AscendC::Reg::Duplicate(ra, static_cast<T>(alpha));     // alpha 常量构造
        AscendC::Reg::Mul(rx, rx, ra, mask);                    // ax = x*alpha
        AscendC::Reg::Add(rx, rx, rgx, mask);                   // axgx = ax + gx
        AscendC::Reg::Sub(rx, rx, rm, mask);                    // tmptwo = axgx - mean
        AscendC::Reg::StoreAlign(dst, rx, aReg, mask);
    }
}

// TdvarPreVF：dst = tmpone * tmptwo * rstd^3（rstd^2/rstd^3 寄存器内消，单消费）。
template <typename T>
__simd_vf__ inline void TdvarPreVF(
    __ubuf__ T* dst, __ubuf__ T* tmpone, __ubuf__ T* tmptwo, __ubuf__ T* rstd,
    uint32_t count, uint32_t oneRep, uint16_t rep)
{
    AscendC::Reg::RegTensor<T> r1, r2, rr, r3;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < rep; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRep);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(r1, tmpone, aReg);
        AscendC::Reg::LoadAlign(r2, tmptwo, aReg);
        AscendC::Reg::LoadAlign(rr, rstd, aReg);
        AscendC::Reg::Mul(r3, rr, rr, mask);                    // rstd^2
        AscendC::Reg::Mul(r3, r3, rr, mask);                    // rstd^3
        AscendC::Reg::Mul(r1, r1, r2, mask);                    // tmpone*tmptwo
        AscendC::Reg::Mul(r1, r1, r3, mask);                    // *rstd^3
        AscendC::Reg::StoreAlign(dst, r1, aReg, mask);
    }
}

// DgxVF（HIGH-2 修法：方案 B，仅算 dgx）：dgx = a1 + dvar_brc*tmptwo + dmean_brc。
//   ⚠ HIGH-1' 修法保留：dvar/dmean 是每 A 行 1 个标量（dvar[a]/dmean[a]，compact laneN 长，REDUCE-A 树根输出），
//   必须沿 norm 维 M「单元素 Reg replicate」展开后再与 [aBundle, rowStride] 布局的 a1/tmptwo 逐元素运算
//   （设计 02-physical §2.2[d]/§7.1 / 02-pseudo §7-a S13 注）。a1/tmptwo/dgx 与 REDUCE-A 源同物理布局：
//   每 A 行物理步距 rowStride（=rStrideSrc，64 对齐 → 行基址 LoadAlign 起点安全 trap-021），有效 norm 维 mValid。
//   实现：外层逐 A 行（aBundle 行）取 dvar[a]/dmean[a] 单标量 → Reg::Duplicate 广播到整条 norm 行（VL 寄存器）；
//   内层逐 M repeat 对本行 mValid 个元素做 dgx；每行各用本行标量、不越界、不串行。
//   行内 a1/tmptwo/dgx 基址 = ptr + a*rowStride（bundled [aBundle, rowStride]，与 ReduceAOnePass srcBase 同布局）。
//   ⚠ HIGH-2（05R Round3）：dx=alpha·dgx **不在本 VF 内算**——dgx 与 dx 共用 kSlotDgx 物理槽（设计 03-budget
//   「dx 借 dgx 槽 in-place」省槽，physical_slots=13）。若在此即时 Mul+StoreAlign 同址覆写 → dgx 未搬出即被
//   dx 覆盖、两次 CopyOut 读到同值 dx → dgx_gm 错写 alpha·dgx。故拆时序：本 VF 仅算并存 dgx；CopyOut dgx_gm 后
//   再由调用方对 kSlotDgx 原地 Muls(alpha) 算 dx（此时 dgx 已 DMA 读走，安全），见 Process S13/S14 + 05-hold-law §5.8.6。
template <typename T>
__simd_vf__ inline void DgxVF(
    __ubuf__ T* dgx, __ubuf__ T* a1, __ubuf__ T* dvar, __ubuf__ T* tmptwo,
    __ubuf__ T* dmean, uint32_t aBundle, uint32_t mValid, uint32_t rowStride, uint32_t oneRep)
{
    AscendC::Reg::RegTensor<T> ra1, rdvar, rt2, rdm, racc;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    const uint16_t mRep = static_cast<uint16_t>((mValid + oneRep - 1) / oneRep);
    const uint16_t aU16 = static_cast<uint16_t>(aBundle);
    for (uint16_t a = 0; a < aU16; ++a) {
        // 行标量沿 M 单元素 replicate：取本 A 行的 dvar[a]/dmean[a] 标量 → Reg::Duplicate 广播到整条 norm 行。
        const T dvarS = dvar[a];                                  // UB 单标量读（scalar 单元，非 GetValue 路径）
        const T dmeanS = dmean[a];
        AscendC::Reg::Duplicate(rdvar, dvarS);                    // dvar 沿 M 广播（每行常量）
        AscendC::Reg::Duplicate(rdm, dmeanS);                     // dmean 沿 M 广播
        __ubuf__ T* a1Row  = a1     + static_cast<int32_t>(a) * static_cast<int32_t>(rowStride);
        __ubuf__ T* t2Row  = tmptwo + static_cast<int32_t>(a) * static_cast<int32_t>(rowStride);
        __ubuf__ T* dgxRow = dgx    + static_cast<int32_t>(a) * static_cast<int32_t>(rowStride);
        uint32_t remaining = mValid;                             // 每行重置（UpdateMask 取引用内部递减，禁手动减）
        for (uint16_t i = 0; i < mRep; ++i) {
            aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRep);
            mask = AscendC::Reg::UpdateMask<T>(remaining);
            AscendC::Reg::LoadAlign(ra1, a1Row, aReg);
            AscendC::Reg::LoadAlign(rt2, t2Row, aReg);
            racc = ra1;
            AscendC::Reg::MulAddDst(racc, rdvar, rt2, mask);      // dgx = a1 + dvar_brc*tmptwo
            AscendC::Reg::Add(racc, racc, rdm, mask);             // + dmean_brc
            AscendC::Reg::StoreAlign(dgxRow, racc, aReg, mask);   // 仅存 dgx（dx 见 S13/S14 原地 Muls）
        }
    }
}

// TdgPreVF：dst = dyf * rstd * tmptwo（REDUCE-B pre-elewise；dy*rstd 寄存器内消）。
template <typename T>
__simd_vf__ inline void TdgPreVF(
    __ubuf__ T* dst, __ubuf__ T* dyf, __ubuf__ T* rstd, __ubuf__ T* tmptwo,
    uint32_t count, uint32_t oneRep, uint16_t rep)
{
    AscendC::Reg::RegTensor<T> rdy, rr, rt2;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < rep; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRep);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(rdy, dyf, aReg);
        AscendC::Reg::LoadAlign(rr, rstd, aReg);
        AscendC::Reg::LoadAlign(rt2, tmptwo, aReg);
        AscendC::Reg::Mul(rdy, rdy, rr, mask);                  // dy*rstd
        AscendC::Reg::Mul(rdy, rdy, rt2, mask);                 // *tmptwo
        AscendC::Reg::StoreAlign(dst, rdy, aReg, mask);
    }
}

} // namespace NsDeepNormGradRegbase

#endif // DEEP_NORM_GRAD_REGBASE_KERNEL_H
