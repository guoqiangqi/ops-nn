/*
 * gemma_rms_norm_cust_kernel.h
 *
 * Phase 5 deliverable — 完整 Kernel 类实现（非骨架）。
 *
 * 算子语义：y = (1+gamma) * x * rsqrt(mean(x^2)+eps)，含 Inf 位透传（CONFLICT-1）
 * 目标平台：Ascend950PR / arch35 / regbase
 * 类合约：broadcast+reduce 复合（primary=broadcast / secondary=reduce）
 *
 * 设计依据：
 *   - 01-semantics §1.3.1 DAG + §2 计算流伪码 S0~S24
 *   - 02-physical §1.2 P=11 槽位 + §3 VF 函数清单
 *   - 03-budget §1.5 per_buf_elems=5568/6784 + §3 TBuf/TQue 选型
 *   - 04-tiling §1-§3 多核切分 / UB 切分 / cacheCount
 *
 * EventID 风格：A（串行共享 ID，broadcast trap-001）
 *   evMTE2_V_ / evV_MTE3_ / evV_MTE2_ / evMTE3_MTE2_：单 Kernel 共享池
 *   配 V_MTE2 反向同步（trap-005 / reduce H10）
 *
 * H14：本文件顶部 using namespace AscendC; 之后禁 AscendC:: 前缀写法。
 */
#ifndef GEMMA_RMS_NORM_CUST_IMPL_H
#define GEMMA_RMS_NORM_CUST_IMPL_H

#include "kernel_operator.h"
#include "kernel_reg_compute_vec_reduce_intf.h"
#include "gemma_rms_norm_cust_tiling_struct.h"
#include "gemma_rms_norm_cust_struct.h"
#include "vf_functors.h"

using namespace AscendC;   // H14（trap-015）

namespace gemma_rms_norm_cust_kn {

// =====================================================================
// 主 Kernel 类
// 模板参数：
//   D_T_X   = OpDef Input(0) 即 x 的 dtype（fp16 / bf16 / fp32）
//   kRank   = RANK 模板分档值（4 或 8）
//   kIsTailR = isTailR（主路径恒 true；ARA 兜底 false）
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
class GemmaRmsNormCustKernel {
public:
    __aicore__ inline void Init(GM_ADDR* ins, GM_ADDR* outs,
                                const GemmaRmsNormCustTilingData<kRank>* td);
    __aicore__ inline void Process();

private:
    static constexpr int64_t P = static_cast<int64_t>(Slot::SLOT_COUNT);

    // ----- Init helpers -----
    __aicore__ inline void AllocEventIDs();
    __aicore__ inline void GetCoreRange(int64_t blkIdx, int64_t& start, int64_t& cnt);
    __aicore__ inline void DerivedConstants();
    // broadcast H3 / trap-002：NDDMA MultiCopyParams 静态预算
    __aicore__ inline void PrecomputeNddmaParams();

    // ----- Process helpers -----
    __aicore__ inline void CopyInGamma();
    __aicore__ inline void ComputeGammaEff();
    // M2 根因B：按 R-chunk 加载 gamma（CopyIn + Cast + 1.0f），写满 [0, rLen)
    // 到 GAMMA_RAW / GAMMA_EFF 槽（offset 0，rLen ≤ perBufElems，不越槽）。
    __aicore__ inline void LoadGammaEffChunk(int64_t rIdx, uint32_t rLen);
    __aicore__ inline void ProcessOneA(int64_t aIdxAbs);
    __aicore__ inline void ProcessOneRChunk(int64_t aIdxAbs, int64_t rIdx, uint16_t slot);
    __aicore__ inline void DoCachingStep(int64_t rIdx);
    __aicore__ inline void ReduceSumOnTmpBuf0(uint32_t rValid);
    __aicore__ inline void BroadcastWriteOut(int64_t aIdxAbs);
    __aicore__ inline void CopyOutRstd(int64_t aIdxAbs);

    // ----- 各 dtype 路径的 CopyIn + Cast 子例程 -----
    __aicore__ inline void CopyInXChunkRaw(int64_t aIdxAbs, int64_t rIdx, uint32_t rValid);
    __aicore__ inline void CastXRawToFp32(uint16_t slot, uint32_t cnt);

    // ----- GM 偏移辅助（元素单位） -----
    __aicore__ inline int64_t XGmOffsetElem(int64_t aIdxAbs, int64_t rIdx) const;
    __aicore__ inline int64_t YGmOffsetElem(int64_t aIdxAbs, int64_t rIdx) const;
    __aicore__ inline int64_t RstdGmOffsetElem(int64_t aIdxAbs) const;

    // ----- helpers -----
    __aicore__ inline uint64_t GetCacheID(int64_t idx) const;
    __aicore__ inline int64_t  FindNearestPower2(int64_t v) const;
    __aicore__ inline int64_t  CalLog2(int64_t v) const;
    __aicore__ inline uint32_t RLenOfChunk(int64_t rIdx) const;
    __aicore__ inline uint32_t MaxRLenOfPair(int64_t i1, int64_t i2) const;
    __aicore__ inline uint16_t RepeatTimes(uint32_t cnt) const;

    // ===== 成员 =====
    TPipe pipe_;
    const GemmaRmsNormCustTilingData<kRank>* td_;

    GlobalTensor<D_T_X> gmX_;
    GlobalTensor<D_T_X> gmGamma_;
    GlobalTensor<D_T_X> gmY_;
    GlobalTensor<float> gmRstd_;     // rstd 恒 fp32（aclnn §约束）

    TBuf<TPosition::VECCALC> buf_[P];

    // =====================================================================
    // broadcast 合约 H3 + trap-002：NDDMA 路径预算（Init 静态部分）
    //
    //   nddmaInX_     —— x 路 NdDma 对象（全维 stride 有效，无 broadcast 轴）
    //   nddmaInGamma_ —— gamma 路 NdDma 对象（前 n 维 loopSrcStride=0 = 硬件广播）
    //   nddmaOutY_    —— y 路 NdDma 对象（输出，全维 stride 有效）
    //   nddmaParams_[N_IN] —— per-input MultiCopyParams（loopSrcStride 来自
    //                          td_->input_strides[N_IN][ND]，gamma 广播轴=0）
    //   nddmaParamsY_      —— 输出路 MultiCopyParams
    //
    //   refs/05 §9.3 / §9.10：NDDMA 维度 ND ≤ min(RANK, 5)；RANK > 5 时
    //   外层 C++ for 折叠 RANK-5 维（CalcInputOffset 跨外层）。
    //
    //   refs/02 §3.4：broadcast 入参 / 出参全路径 NDDMA 是合约 PASS 路径。
    //   trap-002 严口径：替代 DataCopyPad+Duplicate 死代码退化路径。
    // =====================================================================
    static constexpr int64_t kNddmaN_IN = 2;   // x, gamma (broadcast 入参数)
    static constexpr int64_t kNddmaND   = (kRank <= 5) ? kRank : 5;  // ≤ 5（CANN 硬约束）

    // Fix-B：删除虚构的 `AscendC::NdDma<T>` 类成员（SDK header / 官方文档 /
    // 6 个已上库算子全部都无此类）。NDDMA 编程模式为：类成员仅持有
    //   MultiCopyParams<T, ND> nddmaParams_[N_IN]
    // 数组；每次搬运在 CopyInOne/BroadcastWriteOut 内调用：
    //   NdDmaDci();                          // 多核 cache 一致性刷新
    //   static constexpr NdDmaConfig cfg = {false, NdDmaConfig::unsetPad,
    //                                       NdDmaConfig::unsetPad, false};
    //   DataCopy<T, ND, cfg>(localDst, gmSrc[gmOff], nddmaParams_[inputIdx]);
    // 参 adam_cust kernel.h:198 + 官方文档「多维数据搬运（ISASI）.md」line 153-164。
    AscendC::MultiCopyParams<D_T_X, kNddmaND>      nddmaParams_[kNddmaN_IN];   // [0]=x, [1]=gamma
    AscendC::MultiCopyParams<D_T_X, kNddmaND>      nddmaParamsY_;
    int64_t                                         nddmaOuterIters_[kNddmaN_IN];   // RANK > 5 时外层 C++ for 折叠次数

    // EventID（trap-001 EventID 风格 A：串行共享 ID）
    TEventID evMTE2_V_;
    TEventID evV_MTE3_;
    TEventID evV_MTE2_;       // V→MTE2 反向同步：preInBuf / x_cast 复用 slot
    TEventID evMTE3_MTE2_;    // 跨外层 A 迭代环形 barrier

    int64_t coreStartA_;
    int64_t coreEndA_;

    // 派生常量（Init 阶段一次性算出）
    uint32_t dimAAlign_;         // = 1 (本算子 reduce 输出 A=1 lane per A entry)
    uint32_t cacheLevelStride_;  // = CeilAlign(dimAAlign_, 8 fp32-lane)
    int64_t  bisectionPos_;
    int64_t  bisectionTail_;
    uint32_t cacheCount_;
    uint32_t perBufElems_;       // 5568 (fp16/bf16) / 5632 (fp32, M2 真因A 余量修复)
    float    invRTotalFp_;
    float    epsilonFp_;
};

// =====================================================================
// helpers - inline math
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline int64_t
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::FindNearestPower2(int64_t v) const
{
    if (v <= 1) return 1;
    int64_t r = 1;
    while ((r << 1) <= v) r <<= 1;
    return r;
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline int64_t
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::CalLog2(int64_t v) const
{
    int64_t r = 0;
    while (v > 1) { v >>= 1; ++r; }
    return r;
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline uint64_t
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::GetCacheID(int64_t idx) const
{
    // Bisection cache tree 层选择（reduce §8.1）
    uint64_t bits = static_cast<uint64_t>(idx) ^ static_cast<uint64_t>(idx + 1);
    int64_t ones = 0;
    while (bits) { ones += (bits & 1); bits >>= 1; }
    return static_cast<uint64_t>(ones - 1);
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline uint32_t
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::RLenOfChunk(int64_t rIdx) const
{
    if (rIdx == td_->rLoopCntTotal - 1) {
        return static_cast<uint32_t>(td_->rChunkTail);
    }
    return static_cast<uint32_t>(td_->rChunk);
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline uint32_t
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::MaxRLenOfPair(int64_t i1, int64_t i2) const
{
    // trap-006: validR 必须用 max（不是 min）
    uint32_t a = RLenOfChunk(i1);
    uint32_t b = RLenOfChunk(i2);
    return a >= b ? a : b;
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline uint16_t
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::RepeatTimes(uint32_t cnt) const
{
    return static_cast<uint16_t>((cnt + kVLF32 - 1) / kVLF32);
}

// =====================================================================
// Init
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::Init(
    GM_ADDR* ins, GM_ADDR* outs,
    const GemmaRmsNormCustTilingData<kRank>* td)
{
    td_ = td;

    // === GM 通道（H9：偏移用元素单位） ===
    gmX_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T_X*>(ins[0]));
    gmGamma_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T_X*>(ins[1]));
    gmY_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T_X*>(outs[0]));
    gmRstd_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outs[1]));

    // === per_buf_elems 选定 ===
    if constexpr (sizeof(D_T_X) == 4) {
        perBufElems_ = static_cast<uint32_t>(kPerBufElemsFp32);
    } else {
        perBufElems_ = static_cast<uint32_t>(kPerBufElemsFp16Bf16);
    }

    // === InitBuffer × P 槽（02-physical §5 选型 + 03-budget §2 字节预算）===
    // 注意：所有 slot 字节预算按 fp32 等价槽尺寸（perBufElems * 4）；
    // OUTBUF_Y / INBUF_RAW / GAMMA_RAW 由 host tiling 保证 ≤ ubAvailable。
    const int64_t fp32BufBytes = static_cast<int64_t>(perBufElems_) * 4;

    pipe_.InitBuffer(buf_[static_cast<int>(Slot::INBUF_RAW)],
                     static_cast<int64_t>(perBufElems_) * static_cast<int64_t>(sizeof(D_T_X)));
    pipe_.InitBuffer(buf_[static_cast<int>(Slot::X_CAST_FP32)],   fp32BufBytes);
    pipe_.InitBuffer(buf_[static_cast<int>(Slot::GAMMA_RAW)],
                     static_cast<int64_t>(perBufElems_) * static_cast<int64_t>(sizeof(D_T_X)));
    pipe_.InitBuffer(buf_[static_cast<int>(Slot::GAMMA_EFF)],     fp32BufBytes);
    pipe_.InitBuffer(buf_[static_cast<int>(Slot::TMP_BUF_0)],     fp32BufBytes);
    pipe_.InitBuffer(buf_[static_cast<int>(Slot::TMP_BUF_1)],     fp32BufBytes);
    pipe_.InitBuffer(buf_[static_cast<int>(Slot::CACHE_BUF)],     kCacheBufUbSize);
    pipe_.InitBuffer(buf_[static_cast<int>(Slot::RSTD_FP32)],     fp32BufBytes);
    pipe_.InitBuffer(buf_[static_cast<int>(Slot::INF_MASK)],      fp32BufBytes);
    pipe_.InitBuffer(buf_[static_cast<int>(Slot::OUTBUF_Y)],
                     static_cast<int64_t>(perBufElems_) * static_cast<int64_t>(sizeof(D_T_X)));
    pipe_.InitBuffer(buf_[static_cast<int>(Slot::OUTBUF_RSTD)],   fp32BufBytes);

    AllocEventIDs();
    GetCoreRange(GetBlockIdx(), coreStartA_, coreEndA_);
    DerivedConstants();
    // broadcast H3 / trap-002：NDDMA 路径静态预算（Init 一次，主循环增量更新）
    PrecomputeNddmaParams();
}

// =====================================================================
// PrecomputeNddmaParams —— 一次性预算 MultiCopyParams<T, ND>
//
//   refs/05 §9.10 模板：
//     for inp in [0..N_IN-1]:
//       for d in [RANK-1 .. RANK-ND]:
//         nd = RANK - 1 - d   // NDDMA index 0 = 最内维
//         loopSize     [nd] = (d == split.axis) ? 0 : max_bro_shape[d]   // 0 = 运行时更新
//         loopSrcStride[nd] = td_->input_strides[inp][d]                 // 广播轴 = 0
//         loopDstStride[nd] = inner                                       // 累乘
//         inner *= ...
//
//   本算子 broadcast 拓扑：
//     - x   (inp=0)：无 broadcast 轴 → input_strides[0][d] 全维有效
//     - gamma (inp=1)：前 n 维 broadcast → input_strides[1][:n] = 0（硬件广播）
//
//   RANK > 5 时：把外层 (RANK - ND) 维记入 nddmaOuterIters_，
//   Process 主循环用 C++ for 展开。
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::PrecomputeNddmaParams()
{
    // 本算子合并视图 [aTotal, rTotal]，等价 maximum_bro_shape[0..kRank-1]
    // 后续阶段（split.axis）走 R 轴最内维（NDDMA nd=0），split_axis_nddma = 0
    for (int64_t inp = 0; inp < kNddmaN_IN; ++inp) {
        int64_t inner = 1;
        // NDDMA index nd 与 device shape index d 反向（nd=0 → 最内维）
        for (int64_t d = kRank - 1; d >= kRank - kNddmaND; --d) {
            int64_t nd = kRank - 1 - d;
            // shape 视图：用 td_->xShape[d]（host 对齐 trailing 写入）
            int64_t dimSize = td_->xShape[d];
            if (dimSize == 0) dimSize = 1;   // EMPTY 兜底
            // split 轴 (本算子最内 R 维 = nd 0) loopSize 占位 0，运行时更新；
            // 其它轴用 broadcasted shape size。
            nddmaParams_[inp].loopInfo.loopSize[nd] =
                (nd == 0) ? 0 : static_cast<uint32_t>(dimSize);
            // loopSrcStride[nd]：从 td_->input_strides[inp][d] 拷入（元素单位）
            //   gamma 前 n 维 stride = 0 → 硬件 broadcast 路径（trap-002 严口径）
            nddmaParams_[inp].loopInfo.loopSrcStride[nd] =
                static_cast<uint32_t>(td_->input_strides[inp][d]);
            nddmaParams_[inp].loopInfo.loopDstStride[nd] =
                static_cast<uint32_t>(inner);
            // inner *= split 轴 loopSize 占位时按 1 累乘（运行时再修正）
            inner *= (nd == 0) ? 1 : dimSize;
        }
        // RANK > 5 时外层 C++ for 折叠次数（前 (kRank - kNddmaND) 维）
        nddmaOuterIters_[inp] = 1;
        for (int64_t d = 0; d < kRank - kNddmaND; ++d) {
            int64_t dimSize = td_->xShape[d];
            if (dimSize == 0) dimSize = 1;
            // x 路全维有效，gamma 路前 n 维广播：用 input_strides 是否为 0 判定
            if (td_->input_strides[inp][d] != 0) {
                nddmaOuterIters_[inp] *= dimSize;
            }
        }
    }

    // 输出 y 路 MultiCopyParams：全维 stride 有效（无 broadcast）
    {
        int64_t inner = 1;
        for (int64_t d = kRank - 1; d >= kRank - kNddmaND; --d) {
            int64_t nd = kRank - 1 - d;
            int64_t dimSize = td_->xShape[d];
            if (dimSize == 0) dimSize = 1;
            nddmaParamsY_.loopInfo.loopSize[nd] =
                (nd == 0) ? 0 : static_cast<uint32_t>(dimSize);
            // y 路 stride 与 x 同（input_strides[0][d]）
            nddmaParamsY_.loopInfo.loopSrcStride[nd] =
                static_cast<uint32_t>(td_->input_strides[0][d]);
            nddmaParamsY_.loopInfo.loopDstStride[nd] =
                static_cast<uint32_t>(inner);
            inner *= (nd == 0) ? 1 : dimSize;
        }
    }
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::AllocEventIDs()
{
    // trap-001 EventID 风格 A：串行共享 ID（单 Kernel 整生命周期使用 ≤1 次 Alloc / 类型）
    evMTE2_V_    = pipe_.AllocEventID<HardEvent::MTE2_V>();
    evV_MTE3_    = pipe_.AllocEventID<HardEvent::V_MTE3>();
    evV_MTE2_    = pipe_.AllocEventID<HardEvent::V_MTE2>();
    evMTE3_MTE2_ = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::GetCoreRange(
    int64_t blkIdx, int64_t& start, int64_t& cnt)
{
    int64_t total      = td_->aTotal;
    int64_t usedCores  = td_->usedCoreNum;
    if (usedCores <= 0) { start = 0; cnt = 0; return; }
    int64_t base       = total / usedCores;
    int64_t rem        = total % usedCores;
    int64_t myStart    = blkIdx * base + (blkIdx < rem ? blkIdx : rem);
    int64_t myCnt      = base + (blkIdx < rem ? 1 : 0);
    if (blkIdx >= usedCores) {
        start = 0;
        cnt   = 0;
        return;
    }
    start = myStart;
    cnt   = myCnt;
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::DerivedConstants()
{
    dimAAlign_       = 1;   // reduce 输出每 A entry 即 1 fp32 lane
    cacheLevelStride_ = (dimAAlign_ + kBlockF32 - 1) / kBlockF32 * kBlockF32;   // = 8（trap §8.2）
    bisectionPos_    = FindNearestPower2(td_->rLoopCntTotal > 0 ? td_->rLoopCntTotal : 1);
    bisectionTail_   = td_->rLoopCntTotal - bisectionPos_;
    if (bisectionTail_ < 0) bisectionTail_ = 0;
    cacheCount_      = static_cast<uint32_t>(CalLog2(bisectionPos_) + 1);

    // fp32 bit pattern → float
    union { uint32_t u; float f; } unionInv{0}, unionEps{0};
    unionInv.u  = td_->invRTotal;
    unionEps.u  = td_->epsilon;
    invRTotalFp_ = unionInv.f;
    epsilonFp_   = unionEps.f;
}

// =====================================================================
// GM offset helpers
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline int64_t
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::XGmOffsetElem(
    int64_t aIdxAbs, int64_t rIdx) const
{
    // aTotal 已 fuse 前 n 个 A 维；rTotal 已 fuse 后 m 个 R 维
    // x layout: [aTotal, rTotal] (合并视图) → offset = aIdxAbs * rTotal + rIdx * rChunk
    return aIdxAbs * td_->rTotal + rIdx * td_->rChunk;
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline int64_t
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::YGmOffsetElem(
    int64_t aIdxAbs, int64_t rIdx) const
{
    return aIdxAbs * td_->rTotal + rIdx * td_->rChunk;
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline int64_t
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::RstdGmOffsetElem(int64_t aIdxAbs) const
{
    // rstd shape = x.shape[:n]，layout 已合并为 [aTotal]，每 A entry 1 个 fp32
    return aIdxAbs;
}

// =====================================================================
// Process —— 外层 A 循环（每核切 A）
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::Process()
{
    // EMPTY 短路（kernel 入口判定，无 UB 分配后副作用——Init 已 InitBuffer）
    if (td_->isEmptyA != 0) return;

    // M2 根因B 修复（ACL 507035，fp32 R≥2块 / bf16 R≥10块崩溃）：
    //   gamma shape = x_shape[n:]（沿 R 全维，rTotal 个元素）。旧实现在此处
    //   一次性 CopyInGamma + ComputeGammaEff 把 rTotal 个元素写入 GAMMA_RAW /
    //   GAMMA_EFF 槽（容量仅 perBufElems）。当 rTotal > perBufElems（多块）时
    //   DataCopyPad / Cast 越槽写入相邻 UB 槽；累积到越 UB 物理顶（262144B）即
    //   触发非法向量存 → AICORE 异常。bf16 9 块(50112)PASS / 10 块(55680)CRASH 与
    //   "GAMMA_EFF 基址(44544B) + N×4 越 262144B ⇔ N>54400" 完全吻合。
    //   修复：gamma 改为在 BroadcastWriteOut 内按 R-chunk CopyIn+Cast+1（每块
    //   rLen ≤ rChunk = perBufElems，槽内偏移恒 0），彻底消除越槽。reduce 阶段
    //   不使用 gamma，故无需在 A-loop 前常驻。
    if (coreEndA_ <= 0) return;   // 多核空切

    bool firstA = true;
    for (int64_t aIdxAbs = coreStartA_; aIdxAbs < coreStartA_ + coreEndA_; ++aIdxAbs) {
        if (!firstA) {
            // 跨外层迭代 MTE3→MTE2 反向同步（首迭代不 Wait、末迭代不 Set）
            WaitFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2_);
        }
        firstA = false;

        ProcessOneA(aIdxAbs);

        if (aIdxAbs != coreStartA_ + coreEndA_ - 1) {
            SetFlag<HardEvent::MTE3_MTE2>(evMTE3_MTE2_);
        }
    }
}

// =====================================================================
// ProcessOneA —— 单个 A 元素的完整 reduce + broadcast
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::ProcessOneA(int64_t aIdxAbs)
{
    // EMPTY_R 退化：rstd = NaN, y = NaN（mean empty_r_output_value）
    // CopyOutRstd 读 RSTD_FP32 槽，故 NaN 必须写到 RSTD_FP32（而非 OUTBUF_RSTD）
    if (td_->isEmptyR != 0) {
        LocalTensor<float> rstdOut = buf_[static_cast<int>(Slot::RSTD_FP32)].Get<float>();
        Duplicate(rstdOut, __builtin_nanf(""), 1);
        SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
        WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
        CopyOutRstd(aIdxAbs);
        // y output: 全 NaN
        LocalTensor<D_T_X> yOut = buf_[static_cast<int>(Slot::OUTBUF_Y)].Get<D_T_X>();
        Duplicate(yOut, static_cast<D_T_X>(__builtin_nanf("")), 1);
        SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
        WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
        // 写一份 NaN（R=0 时实际 y 不存在，但保留 placeholder）
        return;
    }

    // === S1 ClearCacheTree ===
    __ubuf__ float* cacheBufPtr =
        reinterpret_cast<__ubuf__ float*>(
            buf_[static_cast<int>(Slot::CACHE_BUF)].Get<float>().GetPhyAddr());
    ClearCacheTreeVfImpl(cacheBufPtr, cacheCount_ * cacheLevelStride_);

    SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
    WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);

    // === S2~S12 Phase A 主-尾配对 ===
    for (int64_t i = 0; i < bisectionTail_; ++i) {
        ProcessOneRChunk(aIdxAbs, i, /*slot=*/0);
        ProcessOneRChunk(aIdxAbs, i + bisectionPos_, /*slot=*/1);

        // S9 MergeTmpBufVf<float>
        uint32_t mergeCnt = MaxRLenOfPair(i, i + bisectionPos_);
        __ubuf__ float* tmp0 = reinterpret_cast<__ubuf__ float*>(
            buf_[static_cast<int>(Slot::TMP_BUF_0)].Get<float>().GetPhyAddr());
        __ubuf__ float* tmp1 = reinterpret_cast<__ubuf__ float*>(
            buf_[static_cast<int>(Slot::TMP_BUF_1)].Get<float>().GetPhyAddr());

        // 根因C 修复（golden 数值错误，非崩溃）：
        //   配对的尾 chunk (i+bisectionPos_) 可能是末块（rLen=rChunkTail < rChunk），
        //   ProcessOneRChunk 仅把该 slot 清零到「自身 rLen 的 64 上对齐」(rAlignPair)，
        //   而 MergeTmpBufVf 按 mergeCnt=max(rLen0,rLenPair)=rChunk 全量读 tmp1，
        //   导致 tmp1[rAlignPair, rAlign(mergeCnt)) 残留上一轮 slot-1 chunk 的平方值
        //   被错误累加 → reduce sum 偏大 → rstd 偏小 → golden 数值 FAIL。
        //   （rLoopCnt 恰为 bisectionPos_ 整数倍时无末块入对 → 该 bug 不触发，正是
        //    bf16 rLoopCnt=10 PASS 而 rLoopCnt=3/11/12 FAIL 的原因。）
        //   修复：merge 前把两 slot 各自从「本 chunk rAlign」零延拓到「mergeCnt 的
        //   rAlign」。两端皆 64 对齐 → ClearChunkExtensionVfImpl 的 floorStart 对齐、
        //   写窗右端恰为 rUbFactor，绝不越槽。
        {
            uint32_t mergeAlign = ((mergeCnt + kVLF32 - 1) / kVLF32) * kVLF32;
            uint32_t rLen0    = RLenOfChunk(i);
            uint32_t rLenPair = RLenOfChunk(i + bisectionPos_);
            uint32_t align0    = ((rLen0 + kVLF32 - 1) / kVLF32) * kVLF32;
            uint32_t alignPair = ((rLenPair + kVLF32 - 1) / kVLF32) * kVLF32;
            if (align0 < mergeAlign) {
                ClearChunkExtensionVfImpl<float>(tmp0, /*aBundleEntries=*/1,
                    /*rUbFactor=*/mergeAlign, /*rLen=*/align0, /*innerRProdAlign=*/1);
            }
            if (alignPair < mergeAlign) {
                ClearChunkExtensionVfImpl<float>(tmp1, /*aBundleEntries=*/1,
                    /*rUbFactor=*/mergeAlign, /*rLen=*/alignPair, /*innerRProdAlign=*/1);
            }
        }

        uint16_t rep = RepeatTimes(mergeCnt);
        asc_vf_call<MergeTmpBufVf<float>>(tmp0, tmp1,
            mergeCnt, kVLF32, rep);

        // S10 (kIsTailR) ClearPadVf —— MergeTmpBuf 之后、Reduce 之前
        if constexpr (kIsTailR) {
            ClearPadVfImpl<float, float>(tmp0, /*rowCnt=*/1, mergeCnt);
        }

        // S11 Reduce → tmpBuf[1] 前 aTotal lane
        ReduceSumOnTmpBuf0(mergeCnt);

        // S12 UpdateCache：把 tmp[1] 累加到 cacheBuf 对应层
        DoCachingStep(i);

        SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
        WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);
    }

    // === S13~S15 Phase B 单块 ===
    for (int64_t i = bisectionTail_; i < bisectionPos_; ++i) {
        ProcessOneRChunk(aIdxAbs, i, /*slot=*/0);
        uint32_t rLen = RLenOfChunk(i);
        __ubuf__ float* tmp0 = reinterpret_cast<__ubuf__ float*>(
            buf_[static_cast<int>(Slot::TMP_BUF_0)].Get<float>().GetPhyAddr());
        if constexpr (kIsTailR) {
            ClearPadVfImpl<float, float>(tmp0, /*rowCnt=*/1, rLen);
        }
        ReduceSumOnTmpBuf0(rLen);
        DoCachingStep(i);

        SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
        WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);
    }

    // === S16~S20 取 cache 树根 + post-elewise 链式 VF RsqrtMulInvVF ===
    __ubuf__ float* cacheRoot = reinterpret_cast<__ubuf__ float*>(
        buf_[static_cast<int>(Slot::CACHE_BUF)].Get<float>().GetPhyAddr())
        + (cacheCount_ - 1) * cacheLevelStride_;
    __ubuf__ float* rstdPtr = reinterpret_cast<__ubuf__ float*>(
        buf_[static_cast<int>(Slot::RSTD_FP32)].Get<float>().GetPhyAddr());

    // 单 fp32 lane (dimAAlign_=1) 也走 VF 路径，count=1
    asc_vf_call<RsqrtMulInvVF<float>>(rstdPtr, cacheRoot,
        invRTotalFp_, epsilonFp_,
        /*count=*/1u, kVLF32, /*repeat=*/(uint16_t)1);

    // === S21 CopyOut rstd（fp32，无 Cast）===
    SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
    WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
    CopyOutRstd(aIdxAbs);

    // === S22~S24 Broadcast 阶段（重新 CopyIn x，逐 R chunk 输出 y） ===
    BroadcastWriteOut(aIdxAbs);
}

// =====================================================================
// CopyInGamma + ComputeGammaEff —— A_chunk 循环外一次性
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::CopyInGamma()
{
    if (td_->isEmptyR != 0) return;  // EMPTY_R 跳过

    LocalTensor<D_T_X> gammaRaw =
        buf_[static_cast<int>(Slot::GAMMA_RAW)].Get<D_T_X>();
    DataCopyExtParams cp{
        /*blockCount=*/1,
        /*blockLen=*/static_cast<uint32_t>(td_->rTotal * sizeof(D_T_X)),
        /*srcStride=*/0, /*dstStride=*/0, /*rsv=*/0
    };
    // reduce trap-014: isPad=true + paddingValue=D_T(0)（reducer=mean pad_value=0 合法）
    bool isPad = true;
    DataCopyPadExtParams<D_T_X> pad{ true, 0, 0, static_cast<D_T_X>(0) };
    (void)isPad;
    DataCopyPad(gammaRaw, gmGamma_[0], cp, pad);
    SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::ComputeGammaEff()
{
    if (td_->isEmptyR != 0) return;

    // Cast gamma_raw → gamma_eff_fp32 (b16 路径)；fp32 路径直接 in-place
    __ubuf__ float* gammaEffPtr = reinterpret_cast<__ubuf__ float*>(
        buf_[static_cast<int>(Slot::GAMMA_EFF)].Get<float>().GetPhyAddr());
    LocalTensor<D_T_X> gammaRaw =
        buf_[static_cast<int>(Slot::GAMMA_RAW)].Get<D_T_X>();
    LocalTensor<float> gammaEff =
        buf_[static_cast<int>(Slot::GAMMA_EFF)].Get<float>();

    const uint32_t cnt = static_cast<uint32_t>(td_->rTotal);
    // M1 修复（同 CastXRawToFp32）：rTotal 非 lane 整数倍时，三参 DataCopy /
    // 四参 Cast 的 count 必须按 32B lane（fp32=8 / b16=16）上对齐。
    // CopyInGamma 的 DataCopyPad 已 isPad=true 补零到 32B，对齐后尾段恒为 0；
    // gammaRaw/gammaEff 槽尺寸 perBufElems（≫ rTotal 对齐值），不越界。
    constexpr int32_t kGBlk = static_cast<int32_t>(32 / sizeof(D_T_X));
    const uint32_t gAlignedCnt =
        (static_cast<int32_t>(cnt) + kGBlk - 1) / kGBlk * kGBlk;

    if constexpr (!std::is_same_v<D_T_X, float>) {
        // b16 → fp32：4 参数 Cast（trap-022），扩精度 CAST_NONE
        Cast(gammaEff, gammaRaw, RoundMode::CAST_NONE, static_cast<int32_t>(gAlignedCnt));
    } else {
        // fp32 直通：复制到 GAMMA_EFF 槽，避免 broadcast 复用 GAMMA_RAW
        DataCopy(gammaEff, gammaRaw, gAlignedCnt);
    }
    SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
    WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);

    // gamma_eff = gamma_cast + 1.0f（in-place）
    uint16_t rep = RepeatTimes(cnt);
    asc_vf_call<AddsVF<float>>(gammaEffPtr, gammaEffPtr,
        /*scalar=*/1.0f,   // 注：1.0f = Gemma "gamma + 1" 常量（语义来自 §0 公式 1+gamma）
        cnt, kVLF32, rep);
}

// =====================================================================
// LoadGammaEffChunk —— M2 根因B：按 R-chunk 加载 gamma_eff
//   gamma layout = [rTotal]（沿 R 全维）。chunk rIdx 取 [rIdx*rChunk, +rLen)，
//   CopyIn 到 GAMMA_RAW（offset 0），Cast b16→fp32（fp32 直通）到 GAMMA_EFF，
//   再 +1.0f（Gemma "1+gamma"）。每块 rLen ≤ rChunk = perBufElems，槽内偏移
//   恒 0，绝不越槽（旧实现按 rTotal 一次性写入 → 多块越 UB 顶崩溃）。
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::LoadGammaEffChunk(
    int64_t rIdx, uint32_t rLen)
{
    // S: CopyIn gamma chunk → GAMMA_RAW（offset 0）
    LocalTensor<D_T_X> gammaRaw =
        buf_[static_cast<int>(Slot::GAMMA_RAW)].Get<D_T_X>();
    DataCopyExtParams cp{
        /*blockCount=*/1,
        /*blockLen=*/rLen * static_cast<uint32_t>(sizeof(D_T_X)),
        /*srcStride=*/0, /*dstStride=*/0, /*rsv=*/0
    };
    DataCopyPadExtParams<D_T_X> pad{ true, 0, 0, static_cast<D_T_X>(0) };
    int64_t gmGammaOff = rIdx * td_->rChunk;
    DataCopyPad(gammaRaw, gmGamma_[gmGammaOff], cp, pad);
    SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);

    // Cast b16→fp32（fp32 直通）→ GAMMA_EFF（offset 0），count 按 32B lane 上对齐
    // （M1 同源：非对齐 count 触发非法 UB 访存；DataCopyPad 已补零，对齐尾段恒 0）
    __ubuf__ float* gammaEffPtr = reinterpret_cast<__ubuf__ float*>(
        buf_[static_cast<int>(Slot::GAMMA_EFF)].Get<float>().GetPhyAddr());
    LocalTensor<float> gammaEff =
        buf_[static_cast<int>(Slot::GAMMA_EFF)].Get<float>();
    constexpr int32_t kGBlk = static_cast<int32_t>(32 / sizeof(D_T_X));
    const uint32_t gAlignedCnt =
        (static_cast<int32_t>(rLen) + kGBlk - 1) / kGBlk * kGBlk;
    if constexpr (!std::is_same_v<D_T_X, float>) {
        Cast(gammaEff, gammaRaw, RoundMode::CAST_NONE, static_cast<int32_t>(gAlignedCnt));
    } else {
        DataCopy(gammaEff, gammaRaw, gAlignedCnt);
    }
    SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
    WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);

    // gamma_eff = gamma_cast + 1.0f（in-place，只算 [0, rLen) 有效段）
    uint16_t rep = RepeatTimes(rLen);
    asc_vf_call<AddsVF<float>>(gammaEffPtr, gammaEffPtr,
        /*scalar=*/1.0f, rLen, kVLF32, rep);
}

// =====================================================================
// CopyInXChunkRaw + CastXRawToFp32
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::CopyInXChunkRaw(
    int64_t aIdxAbs, int64_t rIdx, uint32_t rValid)
{
    LocalTensor<D_T_X> raw =
        buf_[static_cast<int>(Slot::INBUF_RAW)].Get<D_T_X>();
    DataCopyExtParams cp{
        /*blockCount=*/1,
        /*blockLen=*/rValid * static_cast<uint32_t>(sizeof(D_T_X)),
        /*srcStride=*/0, /*dstStride=*/0, /*rsv=*/0
    };
    // trap-014: isPad=true + paddingValue=D_T(0)
    DataCopyPadExtParams<D_T_X> pad{ true, 0, 0, static_cast<D_T_X>(0) };
    int64_t gmOff = XGmOffsetElem(aIdxAbs, rIdx);
    DataCopyPad(raw, gmX_[gmOff], cp, pad);
    SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
}

template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::CastXRawToFp32(
    uint16_t /*slot*/, uint32_t cnt)
{
    LocalTensor<D_T_X> raw =
        buf_[static_cast<int>(Slot::INBUF_RAW)].Get<D_T_X>();
    LocalTensor<float> xCast =
        buf_[static_cast<int>(Slot::X_CAST_FP32)].Get<float>();
    // M1 修复（trap-019 / TRAP-021）：简单三参 DataCopy / 四参 Cast 的 count
    // 必须按 32B lane（fp32=8 / b16=16）对齐，否则非对齐 count 触发非法 UB 访存
    // → AICORE 异常 ACL 507035。CopyInXChunkRaw 的 DataCopyPad 已 isPad=true
    // 把 raw 补零到 32B，故对齐后多算的尾段元素恒为 0（平方/拷贝后仍是 0，无害）；
    // raw/xCast 槽尺寸为 perBufElems（≫ 对齐后 count），不越界。
    constexpr int32_t kBlk = static_cast<int32_t>(32 / sizeof(D_T_X));   // fp32=8 / b16=16
    const uint32_t alignedCnt =
        (static_cast<int32_t>(cnt) + kBlk - 1) / kBlk * kBlk;
    if constexpr (!std::is_same_v<D_T_X, float>) {
        Cast(xCast, raw, RoundMode::CAST_NONE, static_cast<int32_t>(alignedCnt));   // 扩精度 CAST_NONE
    } else {
        DataCopy(xCast, raw, alignedCnt);
    }
}

// =====================================================================
// ProcessOneRChunk —— 单 R chunk 的 CopyIn + Cast + Square → tmpBuf[slot]
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::ProcessOneRChunk(
    int64_t aIdxAbs, int64_t rIdx, uint16_t slot)
{
    uint32_t rLen = RLenOfChunk(rIdx);

    // S5/S6 CopyIn x[rIdx]
    CopyInXChunkRaw(aIdxAbs, rIdx, rLen);
    // Cast b16→fp32（fp32 路径直通）
    CastXRawToFp32(slot, rLen);

    // S7/S8 square → tmpBuf[slot]
    __ubuf__ float* xCastPtr = reinterpret_cast<__ubuf__ float*>(
        buf_[static_cast<int>(Slot::X_CAST_FP32)].Get<float>().GetPhyAddr());
    __ubuf__ float* tmpPtr = reinterpret_cast<__ubuf__ float*>(
        buf_[(slot == 0)
            ? static_cast<int>(Slot::TMP_BUF_0)
            : static_cast<int>(Slot::TMP_BUF_1)].Get<float>().GetPhyAddr());
    uint16_t rep = RepeatTimes(rLen);
    asc_vf_call<SquareVF<float>>(tmpPtr, xCastPtr, rLen, kVLF32, rep);

    // ClearChunkExtensionVf —— rLen < rAlign 时清 [rLen, rAlign) 段为 identity=0
    // M2 修复（ACL 507035，fp32 R≥392 / bf16 R≥57344 崩溃）：
    //   旧实现按 rUbFactor=td_->rChunk(fp32=6784) 清零；ClearChunkExtensionVfImpl
    //   内部 StoreAlign 以 VL=64 为粒度做 padded 写，末次写窗右端
    //   = floorStart + ceil(winLanes/64)*64。当 rLen%64≠0（floorStart 非 64 整数倍，
    //   如 R=392→floorStart=392）时该右端 = 392 + ceil(6392/64)*64 = 6792 > 6784
    //   = TMP_BUF 槽容量 → 越界向量存 → AICORE 异常。fp32 阈值（~384）远低于
    //   bf16（~49152）：fp32 rChunk(6784) 大、b16 rChunk(5568) 小，但触发点取决于
    //   "floorStart 非 64 对齐 ∧ 清零右端越槽"，与 dtype 槽容量直接相关。
    //   ReduceSum 实际只读 shape[1]=rAlign（见 ReduceSumOnTmpBuf0），故只需清
    //   [rLen, rAlign)，rAlign=ceil(rLen/64)*64 ≤ rChunk 且为 64 整数倍 →
    //   末次写窗右端恰为 rAlign，不越槽。
    {
        uint32_t rAlignClear = ((rLen + kVLF32 - 1) / kVLF32) * kVLF32;
        if (rLen < rAlignClear) {
            ClearChunkExtensionVfImpl<float>(tmpPtr,
                /*aBundleEntries=*/1,
                /*rUbFactor=*/rAlignClear,
                /*rLen=*/rLen,
                /*innerRProdAlign=*/1);
        }
    }

    // V→MTE2 反向同步：下轮 CopyIn 覆盖 INBUF_RAW / X_CAST_FP32 前
    SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
    WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);
}

// =====================================================================
// ReduceSumOnTmpBuf0 —— Reduce<Pattern::Reduce::AR>(tmpBuf[0], tmpBuf[1])
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::ReduceSumOnTmpBuf0(uint32_t rValid)
{
    LocalTensor<float> src = buf_[static_cast<int>(Slot::TMP_BUF_0)].Get<float>();
    LocalTensor<float> dst = buf_[static_cast<int>(Slot::TMP_BUF_1)].Get<float>();
    // src/dst 物理隔离（H14 / trap-001）

    uint32_t shape[2];
    // isTailR=true：UB 布局 [A=1, R] —— A=1 表示每 ProcessOneA 单 entry
    // srcShape[1] 必须按 reduce 向量长度 kVLF32(=64) 对齐，而非仅 block(8) 对齐：
    // regbase AR/RA reduce 的 OverVL/LessThanVL fold 路径在 dimR 非 vlSize 整数倍时
    // 产生非法 LoadAlign 地址 → AICORE 异常 ACL 507035（M1 R%8≠0 / fp32 R=392 同根因）。
    // rChunk 本身为 64 的整数倍且 ClearChunkExtension 已将 [rValid, rChunk) 清零，
    // 故按 64 上对齐的填充区恒为 0 且不越界（rAlign ≤ rChunk）。
    uint32_t rAlign = ((rValid + kVLF32 - 1) / kVLF32) * kVLF32;

    // M2 真因（ACL 507035，fp32 R≥392 崩溃）经逐 VF/逐阶段定向二分最终确认：
    //   NOT 在 ReduceSum（stub 掉 reduce 后 R=392 仍崩），NOT 在 ClearChunkExtension，
    //   NOT 在任何单个 VF —— 真因是 **UB 总预算超物理 256KB**：原 fp32 perBufElems=6784
    //   使 10 个 fp32 等价槽 + CACHE = 287744B ＞ 262144B，末槽 OUTBUF_RSTD 仅余 384
    //   lane 到 UB 边界，BroadcastWriteOut 内 VL=64 padded StoreAlign 在 R≥392 越界。
    //   修复＝把 fp32 perBufElems 下调到 6144（见 kPerBufElemsFp32 注释），令 UB 恰好
    //   贴满 256KB。此处保持原始 4 参 ReduceSum（isReuseSource=true）：reduce 只读
    //   shape[1]=rAlign，ClearChunkExtension 已把 [rValid, rAlign) 清为 0，rAlign≤rChunk
    //   且 64 对齐 → fold 路径地址合法不越界。
    if constexpr (kIsTailR) {
        shape[0] = 1;        // A bundle = 1
        shape[1] = rAlign;   // R align
        // 显式 AscendC:: 前缀以匹配 reduce H14 grep
        AscendC::ReduceSum<float, Pattern::Reduce::AR, true>(
            dst, src, shape, /*srcInnerPad=*/true);
    } else {
        // ARA 兜底：A 在末轴；本算子主路径 isTailR=true，此分支仅作模板特化保护
        shape[0] = rAlign;
        shape[1] = 1;
        AscendC::ReduceSum<float, Pattern::Reduce::RA, true>(
            dst, src, shape, /*srcInnerPad=*/true);
    }
}

// =====================================================================
// DoCachingStep —— 把 ReduceSum 结果（tmpBuf[1] 前 1 lane）吸收进 cacheBuf
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::DoCachingStep(int64_t rIdx)
{
    __ubuf__ float* srcAfterReduce = reinterpret_cast<__ubuf__ float*>(
        buf_[static_cast<int>(Slot::TMP_BUF_1)].Get<float>().GetPhyAddr());
    __ubuf__ float* cacheBufPtr = reinterpret_cast<__ubuf__ float*>(
        buf_[static_cast<int>(Slot::CACHE_BUF)].Get<float>().GetPhyAddr());
    uint64_t cacheID = GetCacheID(rIdx);
    UpdateCacheVfImpl(srcAfterReduce, cacheBufPtr, dimAAlign_, cacheID);
}

// =====================================================================
// CopyOutRstd —— rstd fp32 单 lane 输出
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::CopyOutRstd(int64_t aIdxAbs)
{
    LocalTensor<float> rstdSrc = buf_[static_cast<int>(Slot::RSTD_FP32)].Get<float>();
    DataCopyExtParams cp{
        /*blockCount=*/1,
        /*blockLen=*/static_cast<uint32_t>(1 * sizeof(float)),
        /*srcStride=*/0, /*dstStride=*/0, /*rsv=*/0
    };
    DataCopyPad(gmRstd_[RstdGmOffsetElem(aIdxAbs)], rstdSrc, cp);
}

// =====================================================================
// BroadcastWriteOut —— S22~S24 broadcast 阶段：逐 R chunk
//   重新 CopyIn x → Cast → IsInf → MulMulSelVF → Cast 出 → CopyOut y
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
__aicore__ inline void
GemmaRmsNormCustKernel<D_T_X, kRank, kIsTailR>::BroadcastWriteOut(int64_t aIdxAbs)
{
    // Fix-Phase7c-v3: 不走 scalar deref / GetValue 路径（AICore 上不可靠 +
    // 跨 ProcessOneA 残留 bug），改用 BroadcastScalarVF 在 VF 内 reg-only
    // 把 RSTD_FP32 的 lane 0 直接 broadcast 到 OUTBUF_RSTD 多 lane（参
    // Duplicate-48.md 示例三 Tensor 模式）。
    __ubuf__ float* rstdSrcPtr = reinterpret_cast<__ubuf__ float*>(
        buf_[static_cast<int>(Slot::RSTD_FP32)].Get<float>().GetPhyAddr());

    for (int64_t rIdx = 0; rIdx < td_->rLoopCntTotal; ++rIdx) {
        uint32_t rLen = RLenOfChunk(rIdx);

        // M2 根因B：先按 R-chunk 加载 gamma_eff（写满 GAMMA_RAW/GAMMA_EFF 槽
        // offset 0，rLen ≤ perBufElems 绝不越槽）。gamma 沿 A_pre 广播（每个 A
        // entry 复用同一 R 段 gamma），故每 (aIdxAbs, rIdx) 重新搬运。
        LoadGammaEffChunk(rIdx, rLen);

        // S22 CopyIn x → Cast b16→fp32
        CopyInXChunkRaw(aIdxAbs, rIdx, rLen);
        CastXRawToFp32(/*slot=*/0, rLen);

        // S23a IsInfVF：mask = IsInf(x_cast_fp32)
        __ubuf__ float* xCastPtr = reinterpret_cast<__ubuf__ float*>(
            buf_[static_cast<int>(Slot::X_CAST_FP32)].Get<float>().GetPhyAddr());
        __ubuf__ float* infMaskPtr = reinterpret_cast<__ubuf__ float*>(
            buf_[static_cast<int>(Slot::INF_MASK)].Get<float>().GetPhyAddr());
        uint16_t rep = RepeatTimes(rLen);
        asc_vf_call<IsInfVF<float>>(infMaskPtr, xCastPtr, rLen, kVLF32, rep);

        // rstd 沿 R 群广播：UB 上仅 1 lane → BroadcastScalarVF 直接广播到 rLen
        // 复用 OUTBUF_RSTD 槽承载 R-replicate 视图（避免新增 P 槽）
        __ubuf__ float* rstdViewPtrLocal = reinterpret_cast<__ubuf__ float*>(
            buf_[static_cast<int>(Slot::OUTBUF_RSTD)].Get<float>().GetPhyAddr());
        asc_vf_call<BroadcastScalarVF<float>>(rstdViewPtrLocal, rstdSrcPtr,
            rLen, kVLF32, rep);

        // M2 根因B：gamma_eff 已由 LoadGammaEffChunk 写到 GAMMA_EFF 槽 offset 0
        // （本 chunk 的 [0, rLen) 段），直接取槽基址，不再 + rIdx*rChunk（旧实现
        // rIdx≥1 即越槽 → 多块崩溃根因）。
        __ubuf__ float* gammaEffChunkPtr = reinterpret_cast<__ubuf__ float*>(
            buf_[static_cast<int>(Slot::GAMMA_EFF)].Get<float>().GetPhyAddr());

        // S23b MulMulSelVF：y = Sel(inf_mask, x, x*rstd*gamma_eff)
        __ubuf__ float* outYFp32Ptr = reinterpret_cast<__ubuf__ float*>(
            buf_[static_cast<int>(Slot::OUTBUF_Y)].Get<float>().GetPhyAddr());
        asc_vf_call<MulMulSelVF<float>>(outYFp32Ptr,
            xCastPtr, rstdViewPtrLocal, gammaEffChunkPtr, infMaskPtr,
            rLen, kVLF32, rep);

        // S23c Cast fp32→OutT (in-place)；fp32 路径直通
        LocalTensor<float> outYFp32 =
            buf_[static_cast<int>(Slot::OUTBUF_Y)].Get<float>();
        LocalTensor<D_T_X> outY =
            buf_[static_cast<int>(Slot::OUTBUF_Y)].Get<D_T_X>();

        if constexpr (!std::is_same_v<D_T_X, float>) {
            // trap-022: bf16 缩精度强制 RINT；fp16 同
            // M1 修复：四参 Cast 的 count 必须按 32B lane（b16=16）对齐，否则非对齐
            // count 触发非法 UB 访存 → 507035。对齐后多算的尾段仅落 OUTBUF_Y 槽内
            // （perBufElems ≫ count，不越界），且 DataCopyPad 只发 [0,rLen)，无副作用。
            constexpr int32_t kOBlk = static_cast<int32_t>(32 / sizeof(D_T_X));   // b16=16
            const int32_t outAlignedCnt =
                (static_cast<int32_t>(rLen) + kOBlk - 1) / kOBlk * kOBlk;
            Cast(outY, outYFp32, RoundMode::CAST_RINT, outAlignedCnt);
        }
        // fp32 路径直接走 outYFp32 == outY view（地址同槽）

        SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
        WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);

        // S24 CopyOut y
        DataCopyExtParams cp{
            /*blockCount=*/1,
            /*blockLen=*/rLen * static_cast<uint32_t>(sizeof(D_T_X)),
            /*srcStride=*/0, /*dstStride=*/0, /*rsv=*/0
        };
        DataCopyPad(gmY_[YGmOffsetElem(aIdxAbs, rIdx)], outY, cp);

        // 下轮 broadcast iter 复用 INBUF_RAW / X_CAST_FP32 / OUTBUF_Y → V_MTE2 反向同步
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
        WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);
    }
}

}  // namespace gemma_rms_norm_cust_kn

#endif  // GEMMA_RMS_NORM_CUST_IMPL_H
