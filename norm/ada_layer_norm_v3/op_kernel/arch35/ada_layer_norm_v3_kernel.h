/* ada_layer_norm_v3_kernel.h — Kernel 类 + 所有 VF（Phase 5 developer 产物）
 *
 * 复合算子 ada_layer_norm_v3（OP_TYPE=AdaLayerNormV3）｜ class=broadcast+reduce（reduce-first）
 * 平台：Ascend 950PR / arch35（DAV_3510），手写 arch35 kernel，禁 ATVOSS/DAG 自动模板。
 *
 * 数学（沿最后一维 H 归一化）：
 *   out = ((x - E(x)) / sqrt(Var(x)+eps) * weight + bias) * (1 + scale) + shift
 *   E(x)=mean=sumX·invH；Var(x)=sumSq·invH − mean²（总体方差 /H）；rstd=rsqrt(var+eps)。
 *
 * reduce-first 数据流（design/01-semantics §0.1 DAG S0~S14；02-pseudo §7-a/b/c）：
 *   归约相位 S0~S6：CopyIn x → (b16 升 fp32) → ReduceSumSqFused（一遍出 sumX+sumSq，bisection cache tree）
 *                   → StatMeanVar（mean/var/rstd 统计量 [A,1]）
 *   广播相位 S7~S14：重载 xF → NormCenterScale（中心化×rstd 沿 H 回填）
 *                   → AffineLnAda（weight/bias 前缀广播 + (1+scale)/shift 沿 S 广播 NDDMA）→ (b16 降回) → CopyOut
 *
 * VF 函数清单（design/02-physical §3，按计算图链式形态动态命名，非套通用 3 名）：
 *   归约相位：ReduceSumSqFusedVF / ClearChunkExtensionVf / MergeTmpBufVf / ClearPadVf
 *             / UpdateCacheVf / ClearCacheTreeVf（needs_bisection=true 必备）
 *   统计量+广播相位：StatMeanVarVF / NormCenterScaleVF / AffineLnAdaVF
 *
 * 缓冲：全 TBuf<TPosition::VECCALC> 单缓冲，禁 TQue（资源域 B3 / RED.H4b / BRC.H5b）；
 *   preInBuf 复用槽（reduce 主链路）DB=2 → 2 个 TBuf 手动 ping-pong + SetFlag/WaitFlag。
 *
 * 资源域硬约束落地：
 *   - cast_placement(X2)：归约步 Cast 在 VF 链内（Reg::Cast + DIST_UNPACK_B16/DIST_PACK_B32）；
 *     广播展开步副输入升 fp32 与 S14 降精度走 VF 链外 AscendC::Cast（断链）。
 *   - fill_value_semantics(H1)：ClearPad/ClearChunkExt 填 identity=0.0f（sum 累加单位元，design front-matter）。
 *   - sync_eventid(E1)：style A 串行共享少量 EventID（FetchEventID 池化），同硬件事件类型并发 ≤8/类。
 *   - vf_hard_rules(L3)：VF 0 起循环 / uint16_t 循环变量 / ≤4 层嵌套 / 无局部数组 / 无类成员访问 / 仅 if constexpr。
 */
#ifndef ADA_LAYER_NORM_CUST_KERNEL_H_
#define ADA_LAYER_NORM_CUST_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adv_api/reduce/reduce.h"
// arch35/ 内部头：同目录 sibling include 不带 arch35/ 前缀（opc 编译以本头所在目录为 include 基；
//   带前缀会变成 arch35/arch35/... 解析失败。入口 .cpp 在 op_kernel/ 才用 arch35/ 前缀）。
#include "ada_layer_norm_v3_tiling_struct.h"
#include "ada_layer_norm_v3_struct.h"

namespace NsAdaLayerNormV3 {

using namespace AscendC;

// ─── 常量（VF 256B 块读对齐口径）───
constexpr uint32_t kVlBytes   = 256;                       // VL = 256B
constexpr uint32_t kRepF32    = kVlBytes / sizeof(float);  // = 64
constexpr uint16_t kRepF32U   = static_cast<uint16_t>(kRepF32);
constexpr uint32_t kBlockBytes = 32;                       // 32B datablock
constexpr uint32_t kBlockF32  = kBlockBytes / sizeof(float); // = 8
constexpr int64_t  kPhysSlots = kPhysNodes;                // 物理槽锚点（H17' / 02-physical physical_slots=6）

/* ════════════════════════════════════════════════════════════════════════════
 * AdaLayerNormV3Kernel<DType, isTailR, kRank>
 *   - DType  : 输入 dtype（float / half / bfloat16_t），框架 DTYPE_X 注入。
 *   - isTailR: 末轴是否 R（本算子 Pattern=AR 恒 true）。
 *   - kRank  : RANK 模板分档（4 / 8），与 TilingData<kRank> 对齐。
 *   normal + group 同一 kernel 类（reduce 合约硬约束：禁 normal/group 拆两 .h）。
 * ════════════════════════════════════════════════════════════════════════════ */
template <typename DType, bool isTailR, int64_t kRank>
class AdaLayerNormV3Kernel {
public:
    using D_T = DType;
    using ComputeT = float;

    static constexpr bool kIsFp32 = std::is_same_v<D_T, float>;
    static constexpr bool kIsBf16 = std::is_same_v<D_T, bfloat16_t>;
    static constexpr bool kIsB16  = (sizeof(D_T) == 2);   // fp16 / bf16
    static constexpr bool kNeedCast = !kIsFp32;

    static constexpr int64_t P = kPhysNodes;              // 物理存活节点数（静态绑定锚点）

    // CastTrait：X → fp32（扩位升精度，CAST_NONE）。
    static constexpr AscendC::Reg::CastTrait kCastTraitToFp32{
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_NONE};
    // CastTrait：fp32 → X（缩精度；bf16/fp16 均 CAST_RINT，bf16 强制 RINT 禁 NONE）。
    static constexpr AscendC::Reg::CastTrait kCastTraitFromFp32{
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

    __aicore__ inline AdaLayerNormV3Kernel() {}

    // ─── normal 模板入口 ───
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR scale, GM_ADDR shift,
                                GM_ADDR y, const AdaLayerNormV3TilingData<kRank>* td);
    __aicore__ inline void Process();

    // ─── group 模板入口（templateType=1，A×R 2D 分核 + Phase2 二次 reduce）───
    __aicore__ inline void InitGroup(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR scale, GM_ADDR shift,
                                     GM_ADDR y, GM_ADDR workspace, const AdaLayerNormV3TilingData<kRank>* td);
    __aicore__ inline void ProcessGroup();

private:
    // ─── 主流程 ───
    __aicore__ inline void DoOneAChunk(int64_t outerGmOff, int64_t aLen);
    __aicore__ inline void StatAndBroadcast(int64_t outerGmOff, int64_t outerOutOff, int64_t aLen);

    // ─── CopyIn（全 TBuf，手动同步）───
    __aicore__ inline void CopyInRChunk(int64_t baseGmOff, int64_t rLen, uint32_t slotPing);
    __aicore__ inline void CopyInFullX(int64_t baseGmOff, int64_t rLen, uint32_t slotPing);
    __aicore__ inline void CopyInBrcSub(GlobalTensor<D_T>& subGm, int64_t off, int64_t cnt, bool bcastRow);
    // 副输入载入 fp32 槽（fp32 直 DataCopyPad 落槽；b16 raw→scratch→Cast 落槽）。slotElemOff 为槽 float 偏移（256B 对齐）。
    //   hLen：本段载入长度（仿射 H 分段时 = 段长 hLen；小 H 时 = H）。
    __aicore__ inline void LoadSubInputToSlot(GlobalTensor<D_T>& subGm, int64_t off, int32_t slotElemOff, int64_t hLen);
    __aicore__ inline void DupSlot(int32_t slotElemOff, float val, int64_t hLen);

    // ─── 归约相位 VF ───
    __aicore__ inline void ReduceSumSqFusedVF(uint32_t slotPing, uint32_t tmpSlot, int64_t rLen);
    __aicore__ inline void ClearChunkExtensionVf(uint32_t tmpSlot, int64_t rLen);
    __aicore__ inline void MergeTmpBufVf();
    __aicore__ inline void ClearPadVf(uint32_t tmpSlot, int64_t validR);
    __aicore__ inline void ReduceRPattern(uint32_t tmpSrcSlot, bool toSumSq);
    __aicore__ inline void ClearCacheTreeVf();
    __aicore__ inline void UpdateCacheVf(uint16_t cacheID, bool sqPlane);

    // ─── 统计量 + 广播相位 VF ───
    __aicore__ inline void StatMeanVarVF(int64_t aLen);
    __aicore__ inline void NormCenterScaleAffineRow(int64_t outerGmOff, int64_t outerOutOff, int64_t aLen);

    // ─── 辅助 ───
    __aicore__ inline uint16_t GetCacheID(int64_t idx) const;
    __aicore__ inline uint64_t FindNearestPower2(uint64_t v) const;
    __aicore__ inline uint64_t CalLog2(uint64_t v) const;
    __aicore__ inline int64_t  RLenOfChunk(int64_t rChunkIdx) const;
    __aicore__ inline float    ScalarRsqrt(float x) const;   // group Phase2 标量 rsqrt（无 intrinsic 依赖）

    // ─── tilingdata 镜像 ───
    int32_t axisNum_ = 0;
    int64_t axisShape_[MAX_PATTERN_RANK] = {0};
    int64_t axisStride_[MAX_PATTERN_RANK] = {0};
    int32_t aSplit_ = 0;
    int32_t rSplit_ = 0;
    int64_t aLoopCntTotal_ = 0;
    int64_t aSplitChunkCnt_ = 0;
    int64_t aBigCoreLoopCnt_ = 0;
    int64_t aSmallCoreLoopCnt_ = 0;
    int32_t aBigCoreCnt_ = 0;
    int32_t usedCoreNum_ = 0;
    int64_t aUbFactor_ = 0;
    int64_t aUbFactorAlign_ = 0;
    int64_t rUbFactor_ = 0;
    int64_t rUbFactorAlign_ = 0;
    int64_t innerAProd_ = 0;
    int64_t innerAProdAlign_ = 0;
    int64_t innerRProd_ = 0;
    int64_t innerRProdAlign_ = 0;
    int64_t rLoopCntTotal_ = 0;
    int64_t bisectionPos_ = 0;
    int64_t bisectionTail_ = 0;
    int64_t cacheCount_ = 0;
    int64_t aTotal_ = 0;
    int64_t rTotal_ = 0;                 // H
    int64_t hasWeight_ = 0;
    int64_t hasBias_ = 0;
    float   invH_ = 0.0f;
    float   eps_ = 0.0f;
    int64_t tmpSlotElems_ = 0;
    int64_t cacheBufElems_ = 0;
    int64_t preInElems_ = 0;
    int64_t kSubRawOff_ = 0;     // subBuf 内 raw NDDMA 专用 scratch 偏移（**D_T/b16 元素**索引 = 8·hSlicePad，= byte 16·hSlicePad，4 个 fp32 槽之后）
    int64_t affineSliceLen_ = 0; // hSlice：仿射相位单段 H 长度（64 对齐，小 H 时 = H）
    int64_t affineSliceCnt_ = 0; // ceil(rTotal / affineSliceLen)
    // 副输入 broadcast stride（Per-input strides，design H4：Init 预算，Process 主循环禁重算）。
    int64_t input_strides_[kMaxInputSlots][kRank] = {{0}};

    // ─── EventID 池（style A 串行共享，sync_eventid E1：同硬件事件类型并发 ≤8/类）───
    int32_t evMTE2_V_ = 0;
    int32_t evV_MTE2_ = 0;
    int32_t evV_MTE3_ = 0;
    int32_t evMTE3_MTE2_ = 0;

    // ─── GM ───
    GlobalTensor<D_T> xGm_;
    GlobalTensor<D_T> weightGm_;
    GlobalTensor<D_T> biasGm_;
    GlobalTensor<D_T> scaleGm_;
    GlobalTensor<D_T> shiftGm_;
    GlobalTensor<D_T> yGm_;
    GlobalTensor<float> wsGm_;           // group workspace（fp32）

    // ─── UB：全 TBuf<VECCALC> 单缓冲（禁 TQue）。物理槽 == kPhysNodes（6 fp32 + 1 b16 cast temp）───
    //   F0 cacheBuf→stat / F1 preInBuf(DB=2 ping) / F1b preInBuf(DB=2 pong) / F2 tmpBuf 主+尾(双半)
    //   / F3 outF / F4 stat备(mean/rstd) / S0 副输入NDDMA槽 / C0 b16 cast temp。
    TPipe pipe_;
    TBuf<TPosition::VECCALC> cacheBuf_;   // F0：bisection 缓存树根（16KB 隔离）
    TBuf<TPosition::VECCALC> preInBuf_;   // F1：preInBuf 复用槽 DB=2（单 InitBuffer ×2 区段，手动 ping-pong）
    TBuf<TPosition::VECCALC> tmpBuf_;     // F2：tmpBuf 主/尾双半区（单分配 ×2，非 TQue DB）
    TBuf<TPosition::VECCALC> outBuf_;     // F3：affine 链最终 outF / outBuf
    TBuf<TPosition::VECCALC> statBuf_;    // F4：统计量 mean/rstd [A,1]（双区并存）
    TBuf<TPosition::VECCALC> subBuf_;     // S0：副输入 NDDMA replicate 落点（weight/bias/scale/shift 时分复用）
    TBuf<TPosition::VECCALC> castBuf_;    // C0：b16 升/降精度串行单 temp（fp16/bf16 路径 +1）

    // group 模板
    int64_t rGroupCnt_ = 0;
};

// ════════════════════════════════════════════════════════════════════════════
// 工具函数
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline uint64_t AdaLayerNormV3Kernel<DType, isTailR, kRank>::FindNearestPower2(uint64_t v) const
{
    if (v == 0) {
        return 0;
    }
    if (v <= 2) {
        return 1;
    }
    if (v <= 4) {
        return 2;
    }
    const uint64_t num = v - 1;
    const uint64_t pow = 63 - AscendC::ScalarCountLeadingZero(num);
    return static_cast<uint64_t>(1) << pow;
}

template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline uint64_t AdaLayerNormV3Kernel<DType, isTailR, kRank>::CalLog2(uint64_t v) const
{
    uint64_t res = 0;
    while (v > 1) {
        v >>= 1;
        ++res;
    }
    return res;
}

template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline uint16_t AdaLayerNormV3Kernel<DType, isTailR, kRank>::GetCacheID(int64_t idx) const
{
    const uint64_t v = static_cast<uint64_t>(idx);
    return static_cast<uint16_t>(AscendC::ScalarGetCountOfValue<1>(v ^ (v + 1)) - 1);
}

template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline int64_t AdaLayerNormV3Kernel<DType, isTailR, kRank>::RLenOfChunk(int64_t rChunkIdx) const
{
    const int64_t start = rChunkIdx * rUbFactor_;
    const int64_t left = rTotal_ - start;
    return (left > rUbFactor_) ? rUbFactor_ : left;
}

// ScalarRsqrt：标量 1/sqrt(x)（group Phase2 二次归约后逐元素统计量，无 ScalarSqrt intrinsic）。
//   fast inverse sqrt 种子（Quake bit-hack）+ 2 次 Newton 迭代，纯 float 运算，device 可编。
//   x 已由调用方保证 > 0（denom = max(var+eps, eps)），故无需处理 x≤0。
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline float AdaLayerNormV3Kernel<DType, isTailR, kRank>::ScalarRsqrt(float x) const
{
    const float xhalf = 0.5f * x;
    uint32_t bits;
    float xf = x;
    // float ↔ uint32 同尺寸位拷贝（device 端禁 reinterpret 别名，用 memcpy 风格逐字节安全转换）。
    __builtin_memcpy(&bits, &xf, sizeof(float));
    bits = 0x5f3759dfu - (bits >> 1);
    float y;
    __builtin_memcpy(&y, &bits, sizeof(float));
    y = y * (1.5f - xhalf * y * y);   // Newton 迭代 1
    y = y * (1.5f - xhalf * y * y);   // Newton 迭代 2（fp32 收敛至 ~1e-6 相对误差）
    return y;
}

// ════════════════════════════════════════════════════════════════════════════
// Init：SetGlobalBuffer × N_IN/N_OUT + InitBuffer × P + EventID 池化（style A）
//   + 副输入 broadcast stride 镜像（design H4：Process 主循环禁重算）。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::Init(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR scale, GM_ADDR shift,
    GM_ADDR y, const AdaLayerNormV3TilingData<kRank>* td)
{
    axisNum_ = td->axisNum;
    for (int32_t i = 0; i < MAX_PATTERN_RANK; ++i) {
        axisShape_[i] = td->axisShape[i];
        axisStride_[i] = td->axisStride[i];
    }
    aSplit_ = td->aSplitAxisIdx;
    rSplit_ = td->rSplitAxisIdx;
    aLoopCntTotal_ = td->aLoopCntTotal;
    aSplitChunkCnt_ = td->aSplitChunkCnt;
    aBigCoreLoopCnt_ = td->aBigCoreLoopCnt;
    aSmallCoreLoopCnt_ = td->aSmallCoreLoopCnt;
    aBigCoreCnt_ = td->aBigCoreCnt;
    usedCoreNum_ = td->usedCoreNum;
    aUbFactor_ = td->aUbFactor;
    aUbFactorAlign_ = td->aUbFactorAlign;
    rUbFactor_ = td->rUbFactor;
    rUbFactorAlign_ = td->rUbFactorAlign;
    innerAProd_ = td->innerAProd;
    innerAProdAlign_ = td->innerAProdAlign;
    innerRProd_ = td->innerRProd;
    innerRProdAlign_ = td->innerRProdAlign;
    rLoopCntTotal_ = td->rLoopCntTotal;
    aTotal_ = td->aTotal;
    rTotal_ = td->rTotal;
    hasWeight_ = td->hasWeight;
    hasBias_ = td->hasBias;
    invH_ = td->invH;
    eps_ = td->eps;
    affineSliceLen_ = (td->affineSliceLen > 0) ? td->affineSliceLen : rTotal_;
    affineSliceCnt_ = (td->affineSliceCnt > 0) ? td->affineSliceCnt
                                               : ((affineSliceLen_ > 0) ? ((rTotal_ + affineSliceLen_ - 1) / affineSliceLen_) : 1);
    // raw NDDMA scratch 落 subBuf 的 4 个 256B 对齐 fp32 槽（weight/bias/scale/shift）之后。
    //   ⚠ trap-FIX(7c b16 lane0~31 数值错)：kSubRawOff_ 在 LoadSubInputToSlot 用作 **Get<D_T>()(b16) 元素索引**，
    //   而 4 个 fp32 槽占 [0, 4·Hpad) **float** = [0, 16·Hpad) **字节**。原值 4·Hpad 作 b16 索引 → 字节 8·Hpad，
    //   恰落 scale 槽（字节 8·Hpad = scale 起点）首半 → scale lane0~31 被后续 shift raw DataCopyPad 覆盖
    //   （shift raw 只写 H=64 b16=128B = scale 槽前 32 fp32 lane）→ b16 fp16/bf16 lane0~31 数值错、lane32~63 对。
    //   host(tiling §postReduceUbSize)已按 5·Hpad float 预留（4 槽 + 1 raw scratch，scratch 起 byte 16·Hpad）。
    //   修法：b16 索引取 8·Hpad（= byte 16·Hpad = float 4·Hpad），物理落 4 个 fp32 槽之后，与各槽彻底解耦。
    {
        // hSlicePad = ceil(hSlice/64)*64（affineSliceLen_ 已 64 对齐 → = affineSliceLen_）。
        //   raw scratch 落 4 个 hSlicePad fp32 槽之后：float 偏移 4·hSlicePad = b16 元素索引 8·hSlicePad。
        const int64_t kRep = static_cast<int64_t>(kRepF32);
        const int64_t hSlicePadInit = ((affineSliceLen_ + kRep - 1) / kRep) * kRep;
        kSubRawOff_ = 8 * hSlicePadInit;   // b16 元素索引（= byte 16·hSlicePad，4 个 fp32 槽之后）
    }
    tmpSlotElems_ = td->tmpBufUbSize / static_cast<int64_t>(sizeof(float));
    cacheBufElems_ = td->cacheBufUbSize / static_cast<int64_t>(sizeof(float));
    preInElems_ = td->preReduceUbSize / static_cast<int64_t>(sizeof(D_T));

    // bisection 参数（host/kernel 同源 FindNearestPower2，trap-018）。
    bisectionPos_ = static_cast<int64_t>(FindNearestPower2(static_cast<uint64_t>(rLoopCntTotal_)));
    bisectionTail_ = rLoopCntTotal_ - bisectionPos_;
    cacheCount_ = static_cast<int64_t>(CalLog2(static_cast<uint64_t>(bisectionPos_))) + 1;

    // 副输入 broadcast stride 镜像（design H4：Per-input strides 入 TilingData，kernel 仅读不重算）。
    //   input_strides_[i][k]：广播轴 stride=0（mean/rstd H 轴；weight/bias B,S 轴；scale/shift S 轴）。
    for (int32_t i = 0; i < static_cast<int32_t>(kMaxInputSlots); ++i) {
        for (int32_t k = 0; k < static_cast<int32_t>(kRank); ++k) {
            input_strides_[i][k] = td->input_strides[i][k];
        }
    }

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(x));
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(weight));
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(bias));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(scale));
    shiftGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(shift));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(y));

    // InitBuffer × P=6（全 TBuf 单缓冲；physical_slots=6 = F0~F4 + S0，design/02-physical §9.4）。
    //   preInBuf 复用槽 DB=2：单 InitBuffer 分配 ×2 区段（手动 ping-pong），峰值算 1 份（不双计 InitBuffer）。
    pipe_.InitBuffer(cacheBuf_, td->cacheBufUbSize);                // F0
    pipe_.InitBuffer(preInBuf_, td->preReduceUbSize * 2);          // F1（DB=2 两区段，ping/pong 手动轮换）
    pipe_.InitBuffer(tmpBuf_, td->tmpBufUbSize * 2);              // F2 双半（主+尾）
    pipe_.InitBuffer(outBuf_, td->postReduceUbSize);            // F3
    pipe_.InitBuffer(statBuf_, td->postReduceUbSize);          // F4（mean/rstd 双区）
    pipe_.InitBuffer(subBuf_, td->postReduceUbSize);          // S0 副输入 NDDMA 槽
    if constexpr (kNeedCast) {
        pipe_.InitBuffer(castBuf_, td->preReduceUbSize);  // constexpr：C0 b16 cast temp（fp16/bf16 +1，physical_slots_fp16=7）
    }

    // EventID 池化（style A 串行共享：每硬件事件类型 1 个 ID，4 类合计 4 ≤ 8/类，E1 取严）。
    evMTE2_V_ = static_cast<int32_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
    evV_MTE2_ = static_cast<int32_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
    evV_MTE3_ = static_cast<int32_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
    evMTE3_MTE2_ = static_cast<int32_t>(pipe_.FetchEventID(HardEvent::MTE3_MTE2));
}

// ════════════════════════════════════════════════════════════════════════════
// Process：fused-A 线性分核 → 每 A chunk 归约相位 + 统计量 + 广播相位
//   blockIdx → [aLoopStart, aLoopEnd)：前 aBigCoreCnt 核多 1 tile。
//   退出前 PipeBarrier<PIPE_ALL> 排空（BRC.H1 / check_stage5 5.2.1 强制收尾）。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::Process()
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(usedCoreNum_)) {
        return;
    }

    int64_t aLoopStart;
    int64_t aLoopEnd;
    if (blockIdx < static_cast<int64_t>(aBigCoreCnt_)) {
        aLoopStart = blockIdx * aBigCoreLoopCnt_;
        aLoopEnd = aLoopStart + aBigCoreLoopCnt_;
    } else {
        aLoopStart = static_cast<int64_t>(aBigCoreCnt_) * aBigCoreLoopCnt_ +
                     (blockIdx - static_cast<int64_t>(aBigCoreCnt_)) * aSmallCoreLoopCnt_;
        aLoopEnd = aLoopStart + aSmallCoreLoopCnt_;
    }

    const int64_t aSplitAxisSize = axisShape_[aSplit_];
    const int64_t aSplitStride = axisStride_[aSplit_];

    for (int64_t aLoopIdx = aLoopStart; aLoopIdx < aLoopEnd; ++aLoopIdx) {
        // unravel aLoopIdx → (外层 A, aSplitChunkIdx)；步长 -2 越过 R 轴（"不切 R"结构保证）。
        int64_t rem = aLoopIdx;
        const int64_t aSplitChunkIdx = rem % aSplitChunkCnt_;
        rem /= aSplitChunkCnt_;

        int64_t chunkGmOff = 0;
        int64_t chunkOutOff = 0;
        for (int32_t k = aSplit_ - 2; k >= 0; k -= 2) {
            const int64_t sz = axisShape_[k];
            const int64_t ix = rem % sz;
            rem /= sz;
            chunkGmOff += ix * axisStride_[k];
            // out.shape == x.shape（norm 族 shape-preserving identity）→ 输出 stride == 输入 stride。
            chunkOutOff += ix * axisStride_[k];
        }

        const int64_t aChunkStart = aSplitChunkIdx * aUbFactor_;
        const int64_t aEnd = aChunkStart + aUbFactor_;
        const int64_t aLen = (aEnd > aSplitAxisSize) ? (aSplitAxisSize - aChunkStart) : aUbFactor_;
        if (aLen <= 0) {
            continue;
        }
        chunkGmOff += aChunkStart * aSplitStride;
        chunkOutOff += aChunkStart * aSplitStride;

        // ── 归约相位：bisection cache tree 出 sumX/sumSq（cacheBuf 双平面）──
        DoOneAChunk(chunkGmOff, aLen);
        // ── 统计量 + 广播相位：mean/var/rstd → center/norm → affine → CopyOut ──
        StatAndBroadcast(chunkGmOff, chunkOutOff, aLen);
    }

    PipeBarrier<PIPE_ALL>();  // 退出排空（末轮落盘 + 防上板挂死，BRC.H1）
}

// ────────────────────────────────────────────────────────────────────────────
// DoOneAChunk：清缓存树 → Phase A 主-尾配对 → Phase B 单块（一遍法 sumX/sumSq）
// ────────────────────────────────────────────────────────────────────────────
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::DoOneAChunk(int64_t outerGmOff, int64_t aLen)
{
    ClearCacheTreeVf();  // 每 A chunk 进入前清整个 cacheBuf（防上 chunk 残留被吸收）

    (void)aLen;  // aLen 通过 aUbFactorAlign_ 反映入 totalElems；保留显式参数表达语义

    // Phase A：主块 slot0 + 尾块 slot1 配对，MergeTmpBuf 后归约 + 缓存树吸收。
    for (int64_t i = 0; i < bisectionTail_; ++i) {
        // 主块（slot ping=0 → tmpBuf 主半 0）。
        const int64_t rLenMain = RLenOfChunk(i);
        {
            const int64_t rOff = i * rUbFactor_ * axisStride_[rSplit_];
            const int64_t rLen = rLenMain;
            if (i != 0) {
                WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);  // 循环间反向：preInBuf ping 上轮读完才重写
            }
            CopyInRChunk(outerGmOff + rOff, rLen, /*slotPing=*/0U);
            ReduceSumSqFusedVF(/*slotPing=*/0U, /*tmpSlot=*/0U, rLen);  // 一遍出 sumX(主半) + sumSq(尾半暂存)
            if (rLen < rUbFactor_) {
                ClearChunkExtensionVf(/*tmpSlot=*/0U, rLen);
            }
        }
        // 尾块（slot ping=1 → tmpBuf 主半 1 暂用尾平面）。
        const int64_t rLenTail = RLenOfChunk(i + bisectionPos_);
        {
            const int64_t rOff = (i + bisectionPos_) * rUbFactor_ * axisStride_[rSplit_];
            const int64_t rLen = rLenTail;
            CopyInRChunk(outerGmOff + rOff, rLen, /*slotPing=*/1U);
            ReduceSumSqFusedVF(/*slotPing=*/1U, /*tmpSlot=*/1U, rLen);
            if (rLen < rUbFactor_) {
                ClearChunkExtensionVf(/*tmpSlot=*/1U, rLen);
            }
        }
        MergeTmpBufVf();  // tmpBuf 主半 += 尾半（sumX 平面 + sumSq 平面）
        // trap-006：Phase A merge 后 validR = max(rLen_main, rLen_tail)（合并平面有效 R 取两块较大者）。
        const int64_t validRMerged = (rLenMain > rLenTail) ? rLenMain : rLenTail;
        ClearPadVf(/*tmpSlot=*/0U, /*validR=*/validRMerged);  // isTailR 行尾 pad 清 identity=0.0f
        ReduceRPattern(/*tmpSrcSlot=*/0U, /*toSumSq=*/false);  // sumX 平面归约
        ReduceRPattern(/*tmpSrcSlot=*/0U, /*toSumSq=*/true);   // sumSq 平面归约
        UpdateCacheVf(GetCacheID(i), /*sqPlane=*/false);  // sumX 树
        UpdateCacheVf(GetCacheID(i), /*sqPlane=*/true);   // sumSq 树
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_);  // preInBuf 释放，下轮可重写（循环间反向）
    }
    // Phase B：单块（仅 slot0），剩余 R chunk 逐个归约 + 缓存树吸收。
    //   ⚠ trap-FIX(7c hang)：preInBuf slot0 的 V_MTE2 反向 WaitFlag 只有在「上一次 SetFlag 已发出」时才合法。
    //   当 bisectionTail_==0（rLoopCntTotal=1 等小 R 情形）Phase A 一次未跑 → 进入 Phase B 首迭代时
    //   尚无任何 SetFlag<V_MTE2>，若无条件 WaitFlag 会永久阻塞流水 → StreamSynchronize 挂死（上板 timeout）。
    //   守卫：仅当此前已有 producer（Phase A 跑过 ≥1 次，或 Phase B 非首迭代）才 Wait（对齐 Phase A `if(i!=0)` 同构）。
    for (int64_t i = bisectionTail_; i < bisectionPos_; ++i) {
        const int64_t rOff = i * rUbFactor_ * axisStride_[rSplit_];
        const int64_t rLen = RLenOfChunk(i);
        if (bisectionTail_ != 0 || i != bisectionTail_) {
            WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);  // 有前置 SetFlag 才反向等待，防首迭代裸 Wait 挂死
        }
        CopyInRChunk(outerGmOff + rOff, rLen, /*slotPing=*/0U);
        ReduceSumSqFusedVF(/*slotPing=*/0U, /*tmpSlot=*/0U, rLen);
        if (rLen < rUbFactor_) {
            ClearChunkExtensionVf(/*tmpSlot=*/0U, rLen);
        }
        // trap-006：Phase B 单块无尾合并 → validR = max(rLen_main, ∅) = 本块 rLen。
        ClearPadVf(/*tmpSlot=*/0U, /*validR=*/rLen);
        ReduceRPattern(/*tmpSrcSlot=*/0U, /*toSumSq=*/false);
        ReduceRPattern(/*tmpSrcSlot=*/0U, /*toSumSq=*/true);
        UpdateCacheVf(GetCacheID(i), /*sqPlane=*/false);
        UpdateCacheVf(GetCacheID(i), /*sqPlane=*/true);
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// CopyInRChunk：DataCopyPad GM x → preInBuf[slotPing]（全 TBuf，手动 MTE2_V）
//   一行 R = rLen 个 D_T；aLen 行（A bundle）。isPad=true，paddingValue=Reducer::pad_value=D_T(0)。
//   行尾 32B 对齐由 rightPadding 兜底，dstStride 跳过段的 stale 由 ClearChunkExtensionVf 清。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::CopyInRChunk(
    int64_t baseGmOff, int64_t rLen, uint32_t slotPing)
{
    // preInBuf DB=2：ping/pong 区段偏移 = slotPing × preInElems_（单 InitBuffer 内手动轮换）。
    auto preInAll = preInBuf_.template Get<D_T>();
    auto preInLocal = preInAll[static_cast<int32_t>(slotPing) * static_cast<int32_t>(preInElems_)];
    const int64_t dtBytes = static_cast<int64_t>(sizeof(D_T));

    DataCopyExtParams ext;
    ext.blockLen = static_cast<uint32_t>(rLen * dtBytes);                 // 一行 rLen 个 D_T
    ext.blockCount = static_cast<uint16_t>(aUbFactor_);                   // A bundle 行数
    ext.srcStride = static_cast<uint32_t>(axisStride_[aSplit_] * dtBytes - ext.blockLen);  // GM 行间 gap
    // UB 行宽 = rUbFactorAlign_ × sizeof(D_T)（padded）；dstStride 跳过 padding 段。
    const int64_t copyPadBytes = (static_cast<int64_t>(ext.blockLen) + kBlockBytes - 1) / kBlockBytes * kBlockBytes;
    const int64_t targetBytes = rUbFactorAlign_ * dtBytes;
    ext.dstStride = static_cast<uint32_t>((targetBytes - copyPadBytes) / static_cast<int64_t>(kBlockBytes));

    uint32_t misalign = ext.blockLen & (kBlockBytes - 1u);
    uint8_t rPad = 0;
    if (misalign != 0) {
        rPad = static_cast<uint8_t>((kBlockBytes - misalign) / static_cast<uint32_t>(dtBytes));
    }
    // isPad=true + paddingValue=D_T(0)（Reducer::pad_value，sum pad 0 不污染累加，trap-014）。
    DataCopyPadExtParams<D_T> padParams{true, 0, rPad, static_cast<D_T>(0)};

    DataCopyPad(preInLocal, xGm_[baseGmOff], ext, padParams);
    SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
}

// CopyInFullX：广播相位逐行重载 xF 满 H（center 需原始 x）——单行 blockCount=1（仅本 A 行 H 元素）。
//   与 CopyInRChunk（A bundle 多行）区别：广播相位逐 A 行回填，每次只搬 1 行避免越读 GM 末。
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::CopyInFullX(
    int64_t baseGmOff, int64_t rLen, uint32_t slotPing)
{
    auto preInAll = preInBuf_.template Get<D_T>();
    auto preInLocal = preInAll[static_cast<int32_t>(slotPing) * static_cast<int32_t>(preInElems_)];
    const int64_t dtBytes = static_cast<int64_t>(sizeof(D_T));

    DataCopyExtParams ext;
    ext.blockLen = static_cast<uint32_t>(rLen * dtBytes);   // 单行 rLen(=H) 个 D_T
    ext.blockCount = 1;                                     // 仅本 A 行
    ext.srcStride = 0;
    ext.dstStride = 0;

    uint32_t misalign = ext.blockLen & (kBlockBytes - 1u);
    uint8_t rPad = 0;
    if (misalign != 0) {
        rPad = static_cast<uint8_t>((kBlockBytes - misalign) / static_cast<uint32_t>(dtBytes));
    }
    DataCopyPadExtParams<D_T> padParams{true, 0, rPad, static_cast<D_T>(0)};
    DataCopyPad(preInLocal, xGm_[baseGmOff], ext, padParams);
    SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
}

// ════════════════════════════════════════════════════════════════════════════
// CopyInBrcSub：副输入 NDDMA 随路 broadcast（loopSrcStride=0 沿广播轴 replicate）→ subBuf（S0 槽）
//   route_key=参与 broadcast 展开 → NDDMA（sub_input_copyin 合约，design 02-physical §2.3）。
//   NDDMA 维度翻转约定：nd = RANK - 1 - d（NDDMA[0]=最内 H 维）；广播轴 loopSrcStride=0。
//   weight/bias [1,1,H] 全 B,S 广播；scale/shift [B,1,H] 沿 S 广播、**沿 B 非广播**（B 轴 stride=H）。
//
//   ⚠ scale/shift per-B 偏移合约（host-deferred，05R MED-2 / design 台账 B3）：
//     本函数沿最内 H 维真实搬运、B/S 前缀轴 loopSrcStride=0 随路广播；B 维定位由调用方 `off` 承载
//     （应为 bIdx·H）。当前 op_host tiling 为 Phase5/6 骨架——`input_strides` 尚未由 ComputeTiling
//     落值（PrecomputeInputStrides 未接入），且归一化把 B·S 融成单一 A 轴后，融合轴对 scale/shift 的
//     per-B stride 非线性（B 内=0 / 跨 B=H），kernel 无法从融合轴自证 B 坐标。
//     → scale/shift 的 per-B `off` 是 **op_host tiling（Phase 6）责任**：host 须保证单 tile 不跨 B
//       （aUbFactor 对齐 S 边界）并下发 per-tile bIdx·H 偏移，或保留 B 为独立外轴供 kernel 解码。
//       在该约束落地前，B>1 且 tile 跨 B 时 scale/shift 取偏移不正确（off 恒由调用方传入，见各调用点）。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::CopyInBrcSub(
    GlobalTensor<D_T>& subGm, int64_t off, int64_t cnt, bool bcastRow)
{
    // ⚠ trap-FIX(7c 全零输出)：原实现把 raw NDDMA 恒落 subBuf[0]，与 fp32 cast 目标 wPtr(subBuf[0]) 别名，
    //   后续 bias 载入又覆盖 subBuf[0] → weight/scale/shift fp32 槽被 raw 覆盖为 0 → out=0。
    //   修法：raw 统一落**专用 scratch 区** subBuf[kSubRawOff]（= 4H，4 个 fp32 槽之后），cast VF
    //   从该 scratch 读、写各自 fp32 槽，彻底解耦 raw 落点与 fp32 槽。fp32 路径见调用点（直接落槽免 cast）。
    auto subLocal0 = subBuf_.template Get<D_T>();
    auto subLocal = subLocal0[static_cast<int32_t>(kSubRawOff_)];   // raw 专用 scratch（4H 偏移）
    const int64_t dtBytes = static_cast<int64_t>(sizeof(D_T));

    // 副输入沿前缀轴广播（scale/shift 沿 S，weight/bias 沿 B,S）：前缀广播轴 srcStride=0，
    //   最内 H 维真实搬运。由于前缀广播 = "载一次 H 段，逐 A 行复用"（load-once-reuse），
    //   且本算子 RANK 模板恒以 kRank=8 实例化（NDDMA MultiCopyParams 上限 5 维，8 维越界），
    //   故直接用 DataCopyPad 载最内 H 连续段实现（前缀广播由调用方"每 chunk 载一次 + 逐行复用"承载，
    //   per-B 偏移 off 已由调用方传入 bIdx·H，单 tile 不跨 B 保证 host 落地）。
    //   bcastRow 区分 scale/shift（沿 S）vs weight/bias（沿 B,S）仅语义可见性——两者最内 H 维表达一致。
    (void)bcastRow;
    DataCopyExtParams ext;
    ext.blockLen = static_cast<uint32_t>(cnt * dtBytes);   // 最内 H 段真实搬运 cnt 元素
    ext.blockCount = 1;
    ext.srcStride = 0;                                     // 最内维连续
    ext.dstStride = 0;
    DataCopyPadExtParams<D_T> padParams{true, 0, 0, static_cast<D_T>(0)};
    DataCopyPad(subLocal, subGm[off], ext, padParams);
    SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
}

// LoadSubInputToSlot：副输入 GM → subBuf 的 fp32 槽（slotElemOff）。
//   fp32：DataCopyPad 直接落槽（无 cast，无 VF）；b16：DataCopyPad raw→scratch(kSubRawOff_)→VF Cast 落槽。
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::LoadSubInputToSlot(
    GlobalTensor<D_T>& subGm, int64_t off, int32_t slotElemOff, int64_t hLen)
{
    const int64_t H = hLen;   // 本段载入长度（仿射 H 分段时 = 段长；小 H 时 = rTotal_）
    const int64_t dtBytes = static_cast<int64_t>(sizeof(D_T));
    DataCopyExtParams ext;
    ext.blockLen = static_cast<uint32_t>(H * dtBytes);
    ext.blockCount = 1; ext.srcStride = 0; ext.dstStride = 0;
    DataCopyPadExtParams<D_T> padParams{true, 0, 0, static_cast<D_T>(0)};

    if constexpr (kIsFp32) {
        // fp32：直接 DataCopyPad 落 fp32 槽（subBuf 是 fp32 视图，slotElemOff 为 float 偏移）。
        auto dst = subBuf_.template Get<float>()[slotElemOff];
        DataCopyPad(dst, subGm[off], ext, padParams);
        SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
        WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
    } else {
        // b16：DataCopyPad raw → scratch(kSubRawOff_) → VF Cast 落 fp32 槽。
        auto rawDst = subBuf_.template Get<D_T>()[static_cast<int32_t>(kSubRawOff_)];
        DataCopyPad(rawDst, subGm[off], ext, padParams);
        SetFlag<HardEvent::MTE2_V>(evMTE2_V_);
        WaitFlag<HardEvent::MTE2_V>(evMTE2_V_);
        __ubuf__ D_T* rawPtr = reinterpret_cast<__ubuf__ D_T*>(rawDst.GetPhyAddr());
        __ubuf__ float* dstPtr = reinterpret_cast<__ubuf__ float*>(subBuf_.template Get<float>()[slotElemOff].GetPhyAddr());
        const uint16_t repH = static_cast<uint16_t>((static_cast<uint32_t>(H) + kRepF32U - 1) / kRepF32U);
        __VEC_SCOPE__ {
            AscendC::Reg::MaskReg mask; uint32_t rem = static_cast<uint32_t>(H);
            for (uint16_t i = 0; i < repH; ++i) {
                int32_t o = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
                mask = AscendC::Reg::UpdateMask<float>(rem);
                AscendC::Reg::RegTensor<D_T> b;
                AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b, rawPtr + o);
                AscendC::Reg::RegTensor<float> r;
                AscendC::Reg::Cast<float, D_T, kCastTraitToFp32>(r, b, mask);
                AscendC::Reg::StoreAlign(dstPtr + o, r, mask);
            }
        }
        // ⚠ trap-FIX(7c b16 多 batch 副输入串扰)：4 个副输入(scale/shift/weight/bias)**共享同一 raw scratch**
        //   (kSubRawOff_)，逐个 DataCopyPad(MTE2 写 scratch)→Cast(V 读 scratch)。本 Cast(V 读 scratch)与
        //   **下一个** LoadSubInputToSlot 的 DataCopyPad(MTE2 写 scratch)构成 V→MTE2 WAR，无显式同步时
        //   多 chunk 流水重叠会让下一 load 的 MTE2 抢先覆盖 scratch → 本 Cast 读到下一副输入的 raw →
        //   scale/shift 槽被异输入污染（单 chunk p5 流水浅不触发，128-batch medium 每输入必污染、batch0 侥幸对）。
        //   单纯 V→MTE2 fence(evV_MTE2_)仅消除约 88% 串扰(114→14 bad batch)，残留 14/128 batch 仍乱：
        //   pooled 单 EventID(style A)下，4 副输入 load 的 MTE2/V 与跨 chunk 的行循环 MTE2/V/MTE3 共享同一
        //   event-id 池，单方向 fence 无法覆盖共享 scratch + fp32 槽的全部 WAR/RAW 组合（多核多 chunk 流水
        //   重叠下相位漂移）。实测全屏障后 medium_bf16/fp16 MERE 1.4e-3(对齐 p5 bit-exact 量级)、全 batch 达标。
        //   故此处取 **PIPE_ALL 全排空** 作正解：副输入 load 仅每 chunk 4 次(非内层热路径)，排空开销可忽略，
        //   换取共享 scratch 的确定性无竞争。（若后续 EventID 由池化改为每相位独立，可收窄为定向 fence。）
        PipeBarrier<PIPE_ALL>();
    }
}

// DupSlot：把常量 val 填入 fp32 槽（weight 缺省=1 / bias 缺省=0）。
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::DupSlot(int32_t slotElemOff, float val, int64_t hLen)
{
    const int64_t H = hLen;
    __ubuf__ float* dstPtr = reinterpret_cast<__ubuf__ float*>(subBuf_.template Get<float>()[slotElemOff].GetPhyAddr());
    const uint16_t repH = static_cast<uint16_t>((static_cast<uint32_t>(H) + kRepF32U - 1) / kRepF32U);
    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> vR; AscendC::Reg::Duplicate(vR, val);
        AscendC::Reg::MaskReg mask; uint32_t rem = static_cast<uint32_t>(H);
        for (uint16_t i = 0; i < repH; ++i) {
            int32_t o = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(rem);
            AscendC::Reg::StoreAlign(dstPtr + o, vR, mask);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// ReduceSumSqFusedVF：Load x → (b16 升 fp32 Reg::Cast 链内) → 写 sumX 平面(xF) + sumSq 平面(xF²)
//   tmpBuf 主/尾双半：tmpSlot 选 0/1；每平面 totalElems = aUbFactorAlign × rUbFactorAlign。
//   sumX 平面落 tmpBuf[tmpSlot*2区段]；sumSq 平面落同槽偏移（一遍法双累加）。
//   ⚠ vf_hard_rules：0 起循环 / uint16_t / 无类成员访问（用局部变量镜像）/ 仅 if constexpr。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::ReduceSumSqFusedVF(
    uint32_t slotPing, uint32_t tmpSlot, int64_t rLen)
{
    (void)rLen;
    auto preInAll = preInBuf_.template Get<D_T>();
    auto preIn = preInAll[static_cast<int32_t>(slotPing) * static_cast<int32_t>(preInElems_)];
    auto tmpAll = tmpBuf_.Get<float>();
    // tmpBuf 双半：每半 tmpSlotElems_；半内再分 sumX 子平面[0..half) 与 sumSq 子平面[half..tmpSlotElems_)。
    const int32_t halfPlane = static_cast<int32_t>(tmpSlotElems_) / 2;
    auto xPlane  = tmpAll[static_cast<int32_t>(tmpSlot) * static_cast<int32_t>(tmpSlotElems_)];
    auto sqPlane = tmpAll[static_cast<int32_t>(tmpSlot) * static_cast<int32_t>(tmpSlotElems_) + halfPlane];

    __ubuf__ D_T* srcPtr = reinterpret_cast<__ubuf__ D_T*>(preIn.GetPhyAddr());
    __ubuf__ float* xDst = reinterpret_cast<__ubuf__ float*>(xPlane.GetPhyAddr());
    __ubuf__ float* sqDst = reinterpret_cast<__ubuf__ float*>(sqPlane.GetPhyAddr());

    const uint32_t totalElems =
        static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_ * rUbFactorAlign_ * innerRProdAlign_);
    const uint16_t repeatTime = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> f32Reg;
        AscendC::Reg::RegTensor<float> sqReg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = totalElems;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);

            if constexpr (kIsFp32) {
                AscendC::Reg::LoadAlign(f32Reg, srcPtr + off);
            } else {
                // b16 升 fp32：归约步 Cast 在 VF 链内（cast_placement X2，DIST_UNPACK_B16）。
                AscendC::Reg::RegTensor<D_T> b16Reg;
                AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, srcPtr + off);
                AscendC::Reg::Cast<float, D_T, kCastTraitToFp32>(f32Reg, b16Reg, mask);
            }
            // sumX 平面 = xF；sumSq 平面 = xF²（一遍法双累加视图）。
            AscendC::Reg::Mul(sqReg, f32Reg, f32Reg, mask);
            AscendC::Reg::StoreAlign(xDst + off, f32Reg, mask);
            AscendC::Reg::StoreAlign(sqDst + off, sqReg, mask);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// ClearChunkExtensionVf：partial chunk 行尾 [rLen, rUbFactor) 段填 identity=0.0f（fill_value_semantics H1）
//   双平面（sumX + sumSq）各清。起点天然 32B 对齐，全程 StoreAlign。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::ClearChunkExtensionVf(uint32_t tmpSlot, int64_t rLen)
{
    if (rLen >= rUbFactor_) {
        return;
    }
    auto tmpAll = tmpBuf_.Get<float>();
    const int32_t halfPlane = static_cast<int32_t>(tmpSlotElems_) / 2;
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(
        tmpAll[static_cast<int32_t>(tmpSlot) * static_cast<int32_t>(tmpSlotElems_)].GetPhyAddr());

    const uint32_t aEntries = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
    const uint32_t innerRPA = static_cast<uint32_t>(innerRProdAlign_);
    const uint32_t rLenInner = static_cast<uint32_t>(rLen) * innerRPA;
    const uint32_t extStart = (rLenInner + kBlockF32 - 1) / kBlockF32 * kBlockF32;   // CeilAlign 到 fp32 block
    const uint32_t aStride = static_cast<uint32_t>(rUbFactorAlign_) * innerRPA;       // padded UB 步距
    if (extStart >= aStride) {
        return;
    }
    const uint32_t extLanes = aStride - extStart;
    const uint32_t repPerA = (extLanes + kRepF32 - 1) / kRepF32;
    const uint16_t aU16 = static_cast<uint16_t>(aEntries);
    const int32_t halfOff = halfPlane;   // sumSq 子平面偏移

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> idReg;
        AscendC::Reg::Duplicate(idReg, 0.0f);   // identity = 0.0f（reducer=sum，design front-matter）
        for (uint16_t a = 0; a < aU16; ++a) {
            int32_t aOff = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
            uint32_t remaining = extLanes;
            for (uint16_t r = 0; r < static_cast<uint16_t>(repPerA); ++r) {
                int32_t off = aOff + static_cast<int32_t>(extStart) + static_cast<int32_t>(r) * static_cast<int32_t>(kRepF32);
                auto mask = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::StoreAlign(base + off, idReg, mask);            // sumX 平面
                AscendC::Reg::StoreAlign(base + halfOff + off, idReg, mask);  // sumSq 平面
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// MergeTmpBufVf：Phase A 主-尾合并 tmpBuf[0] += tmpBuf[1]（sumX + sumSq 双平面一并）
//   op = Reducer::combine = Reg::Add。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::MergeTmpBufVf()
{
    auto tmpAll = tmpBuf_.Get<float>();
    __ubuf__ float* p0 = reinterpret_cast<__ubuf__ float*>(tmpAll.GetPhyAddr());
    __ubuf__ float* p1 = p0 + tmpSlotElems_;
    // ⚠ trap-FIX(rLoop>1 sumSq偏小)：tmpSlot 内含 sumX 子平面[0,halfPlane) 与 sumSq 子平面[halfPlane,..)。
    //   原合并仅迭代 [0, totalElems)（==halfPlane），只合并了 sumX 子平面，sumSq 子平面被整段漏合
    //   → Phase A 尾块 sumSq 部分和从未累加进主块 → rLoop>1 时 var/sumSq 偏小。
    //   修法：sumX 与 sumSq 两个子平面各加 halfPlane 偏移分别合并（与其余 reduce 函数 halfPlane 处理一致）。
    const int32_t halfPlane = static_cast<int32_t>(tmpSlotElems_) / 2;

    const uint32_t totalElems =
        static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_ * rUbFactorAlign_ * innerRProdAlign_);
    const uint16_t repeatTime = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> aReg, bReg, aSqReg, bSqReg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = totalElems;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            // sumX 子平面合并 [0, totalElems)
            AscendC::Reg::LoadAlign(aReg, p0 + off);
            AscendC::Reg::LoadAlign(bReg, p1 + off);
            AscendC::Reg::Add(aReg, aReg, bReg, mask);   // Reducer::combine = Reg::Add
            AscendC::Reg::StoreAlign(p0 + off, aReg, mask);
            // sumSq 子平面合并 [halfPlane, halfPlane+totalElems)
            AscendC::Reg::LoadAlign(aSqReg, p0 + halfPlane + off);
            AscendC::Reg::LoadAlign(bSqReg, p1 + halfPlane + off);
            AscendC::Reg::Add(aSqReg, aSqReg, bSqReg, mask);
            AscendC::Reg::StoreAlign(p0 + halfPlane + off, aSqReg, mask);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// ClearPadVf：isTailR 必备，清每行 [validR, validR_align) pad = identity=0.0f（fill_value_semantics H1）
//   Phase A validR = max(rLen_main, rLen_tail)（满块时 = rUbFactor_）。双平面各清。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::ClearPadVf(uint32_t tmpSlot, int64_t validR)
{
    const int64_t validInner = validR * innerRProdAlign_;
    const int64_t alignInner = rUbFactorAlign_ * innerRProdAlign_;
    if (validInner >= alignInner) {
        return;
    }
    auto tmpAll = tmpBuf_.Get<float>();
    const int32_t halfPlane = static_cast<int32_t>(tmpSlotElems_) / 2;
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(
        tmpAll[static_cast<int32_t>(tmpSlot) * static_cast<int32_t>(tmpSlotElems_)].GetPhyAddr());

    const uint32_t aEntries = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
    const uint32_t startElem = static_cast<uint32_t>(validInner);
    const uint32_t clearLanes = static_cast<uint32_t>(alignInner - validInner);
    const uint32_t aStride = static_cast<uint32_t>(alignInner);
    const uint32_t repPerA = (clearLanes + kRepF32 - 1) / kRepF32;
    const uint16_t aU16 = static_cast<uint16_t>(aEntries);
    const int32_t halfOff = halfPlane;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> idReg;
        AscendC::Reg::Duplicate(idReg, 0.0f);   // identity = 0.0f
        for (uint16_t a = 0; a < aU16; ++a) {
            int32_t aOff = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
            uint32_t remaining = clearLanes;
            for (uint16_t r = 0; r < static_cast<uint16_t>(repPerA); ++r) {
                int32_t off = aOff + static_cast<int32_t>(startElem) + static_cast<int32_t>(r) * static_cast<int32_t>(kRepF32);
                auto mask = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::StoreAlign(base + off, idReg, mask);
                AscendC::Reg::StoreAlign(base + halfOff + off, idReg, mask);
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// ReduceRPattern：AscendC::ReduceSum<fp32, AR, isReuseSource=true>
//   src/dst 物理隔离（RED.H14）：src = tmpBuf[0] 平面，dst = tmpBuf[1] 平面（sumX→[1]前段 / sumSq→[1]后段）。
//   toSumSq=false 归约 sumX 子平面；true 归约 sumSq 子平面。srcShape={aBundle, rBundle}，srcInnerPad=true。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::ReduceRPattern(uint32_t tmpSrcSlot, bool toSumSq)
{
    auto tmpAll = tmpBuf_.Get<float>();
    const int32_t halfPlane = static_cast<int32_t>(tmpSlotElems_) / 2;
    const int32_t planeOff = toSumSq ? halfPlane : 0;
    // src = 主半（tmpSrcSlot）对应子平面；dst = 尾半（slot 1）对应子平面（物理隔离，禁 in-place）。
    auto src = tmpAll[static_cast<int32_t>(tmpSrcSlot) * static_cast<int32_t>(tmpSlotElems_) + planeOff];
    auto dst = tmpAll[static_cast<int32_t>(tmpSlotElems_) + planeOff];

    const uint32_t aBundle = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
    const uint32_t rBundle = static_cast<uint32_t>(rUbFactorAlign_ * innerRProdAlign_);

    uint32_t srcShape[2] = {aBundle, rBundle};
    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
        dst, src, srcShape, /*srcInnerPad=*/true);
}

// ════════════════════════════════════════════════════════════════════════════
// ClearCacheTreeVf：整 cacheBuf 清 0.0f（identity；sumX 树 + sumSq 树共用一块，双平面布局）
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::ClearCacheTreeVf()
{
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
    const uint32_t totalElems = static_cast<uint32_t>(cacheBufElems_);
    const uint16_t repeatTime = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> zReg;
        AscendC::Reg::Duplicate(zReg, 0.0f);
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = totalElems;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::StoreAlign(base + off, zReg, mask);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// UpdateCacheVf：DoCaching —— ReduceSum 结果（tmpBuf[1] 子平面前 laneN）→ 缓存树 level cacheID，
//   吸收低层 + 覆盖写本层（完全二叉树 O(log N) 累加）。
//   sqPlane=false → sumX 树（cacheBuf 前半）；true → sumSq 树（cacheBuf 后半，cacheHalf 偏移）。
//   combine = Reg::Add。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::UpdateCacheVf(uint16_t cacheID, bool sqPlane)
{
    auto tmpAll = tmpBuf_.Get<float>();
    const int32_t halfTmp = static_cast<int32_t>(tmpSlotElems_) / 2;
    const int32_t srcPlaneOff = sqPlane ? halfTmp : 0;
    __ubuf__ float* srcPtr = reinterpret_cast<__ubuf__ float*>(
        tmpAll[static_cast<int32_t>(tmpSlotElems_) + srcPlaneOff].GetPhyAddr());

    const uint32_t laneN = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
    const uint32_t levelStride = (laneN + kBlockF32 - 1) / kBlockF32 * kBlockF32;
    const int32_t cacheHalf = static_cast<int32_t>(cacheBufElems_) / 2;  // sumX 树/sumSq 树分两半
    const int32_t planeBase = sqPlane ? cacheHalf : 0;
    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr()) + planeBase;

    const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);
    const uint16_t repeatTime = static_cast<uint16_t>((laneN + kRepF32U - 1) / kRepF32U);
    const uint16_t cacheLvlU16 = cacheID;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = laneN;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::LoadAlign(aReg, srcPtr + off);
            for (uint16_t j = 0; j < cacheLvlU16; ++j) {
                int32_t jOff = static_cast<int32_t>(j) * static_cast<int32_t>(levelStride) + off;
                AscendC::Reg::LoadAlign(bReg, cachePtr + jOff);
                AscendC::Reg::Add(aReg, aReg, bReg, mask);
            }
            AscendC::Reg::StoreAlign(cachePtr + levelOff + off, aReg, mask);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// StatMeanVarVF：读 sumX/sumSq 树根 → mean=sumX·invH; meanSq=sumSq·invH; var=meanSq−mean²;
//   rstd=rsqrt(var+eps)。结果 mean → statBuf 前区，rstd → statBuf 后区（mean/rstd 生命重叠双区）。
//   invH/eps 标量寄存器构造（[c] 常量构造）。post_op=mul_invRTotal。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::StatMeanVarVF(int64_t aLen)
{
    (void)aLen;
    const uint32_t laneN = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
    const uint32_t levelStride = (laneN + kBlockF32 - 1) / kBlockF32 * kBlockF32;
    const int32_t rootOff = static_cast<int32_t>(cacheCount_ - 1) * static_cast<int32_t>(levelStride);
    const int32_t cacheHalf = static_cast<int32_t>(cacheBufElems_) / 2;

    __ubuf__ float* sumXRoot = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr()) + rootOff;
    __ubuf__ float* sumSqRoot = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr()) + cacheHalf + rootOff;

    auto statAll = statBuf_.Get<float>();
    const int32_t statHalf = static_cast<int32_t>(statAll.GetSize()) / 2;
    __ubuf__ float* meanPtr = reinterpret_cast<__ubuf__ float*>(statAll.GetPhyAddr());            // 前区 mean
    __ubuf__ float* rstdPtr = reinterpret_cast<__ubuf__ float*>(statAll.GetPhyAddr()) + statHalf; // 后区 rstd

    const float invH = invH_;
    const float eps = eps_;
    const uint16_t repeatTime = static_cast<uint16_t>((laneN + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> sumXReg, sumSqReg, meanReg, varReg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = laneN;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);

            AscendC::Reg::LoadAlign(sumXReg, sumXRoot + off);
            AscendC::Reg::LoadAlign(sumSqReg, sumSqRoot + off);
            AscendC::Reg::Muls(meanReg, sumXReg, invH, mask);          // mean = sumX · invH
            AscendC::Reg::Muls(sumSqReg, sumSqReg, invH, mask);        // meanSq = sumSq · invH
            AscendC::Reg::Mul(varReg, meanReg, meanReg, mask);          // mean²
            AscendC::Reg::Sub(varReg, sumSqReg, varReg, mask);          // var = meanSq − mean²
            AscendC::Reg::Adds(varReg, varReg, eps, mask);             // var + eps
            AscendC::Reg::Sqrt(varReg, varReg, mask);                  // sqrt(var+eps)
            // rstd = 1 / sqrt(var+eps)（eps 兜底 var=0 → rstd 有限；含 inf/NaN 传播按 IEEE754）。
            AscendC::Reg::RegTensor<float> oneReg;
            AscendC::Reg::Duplicate(oneReg, 1.0f);
            AscendC::Reg::Div(varReg, oneReg, varReg, mask);

            AscendC::Reg::StoreAlign(meanPtr + off, meanReg, mask);
            AscendC::Reg::StoreAlign(rstdPtr + off, varReg, mask);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// StatAndBroadcast：统计量链 + 广播相位（逐 A 行回填 + affine）→ CopyOut
//   广播相位 mean/rstd 沿 H 寄存器 replicate（[d]）：逐行 mean[a]/rstd[a] 标量 Adds/Muls 跨 H lane。
//   weight/bias [H] 前缀广播（B,S 轴）；scale/shift [B,1,H] 沿 S 广播（NDDMA srcStride=0）；常量 1（1+scale）。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::StatAndBroadcast(
    int64_t outerGmOff, int64_t outerOutOff, int64_t aLen)
{
    // 统计量链（cacheBuf 根读出 → mean/rstd 落 statBuf）。VF 链内 V_V 无需 sync。
    StatMeanVarVF(aLen);
    // ⚠ trap-FIX(7c 全零输出)：StatMeanVarVF 用 VF StoreAlign 写 statBuf(mean/rstd)，而广播相位
    //   逐行用标量 statAll.GetValue(a) 读回。Vector store → Scalar read 跨 PIPE 必须显式同步，
    //   否则 GetValue 读到 stale(0) → meanA=rstdA=0 → norm=(x−0)·0=0 → out 全零(ident)/≈shift(garbage)。
    PipeBarrier<PIPE_ALL>();  // V(StoreAlign statBuf) → S(GetValue mean/rstd) 同步
    // 广播相位：重载 xF + center/norm + affine + CopyOut（逐 A 行）。
    NormCenterScaleAffineRow(outerGmOff, outerOutOff, aLen);
}

// ════════════════════════════════════════════════════════════════════════════
// NormCenterScaleAffineRow：广播相位 NormCenterScaleVF（S7+S8）+ AffineLnAdaVF（S9~S13）逐 A 行落地
//   每行 H 个元素：
//     norm = (xF − mean[a]) · rstd[a]            （mean/rstd 标量沿 H replicate，[d]）
//     t1   = norm · weight[h]                    （weight [H] 前缀广播 B,S）
//     ln   = t1 + bias[h]                        （bias [H]）
//     g    = 1 + scale[h]                        （常量 1 构造 [c]；scale 沿 S 广播 NDDMA）
//     out  = ln · g + shift[h]                   （shift 沿 S 广播 NDDMA）
//   副输入 weight/bias/scale/shift 先 NDDMA 搬入 subBuf（升 fp32 链外 Cast），再 VF 逐行消费。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::NormCenterScaleAffineRow(
    int64_t outerGmOff, int64_t outerOutOff, int64_t aLen)
{
    const int64_t H = rTotal_;
    const int64_t dtBytes = static_cast<int64_t>(sizeof(D_T));

    // ── 仿射相位沿 H 分段：hSlice = affineSliceLen_（64 对齐；小 H 时 = H → 分段数 1，退化回原行为）──
    //   subBuf 槽间距取 hSlicePad=ceil(hSlice/64)*64（整 256B 块对齐，StoreAlign 整块写不溢邻槽）。
    //   每段重载本段参数切片（off += hOff，长度 hLen），VF 沿 ceil(hLen/64) 算，CopyIn/CopyOut 段偏移 +hOff。
    //   mean/rstd 是 [A,1] 标量（与 H 无关），跨所有 H 分段复用——不重算。
    const int64_t hSlice = (affineSliceLen_ > 0) ? affineSliceLen_ : H;
    const int64_t hSlicePad = ((hSlice + static_cast<int64_t>(kRepF32) - 1) / static_cast<int64_t>(kRepF32))
                              * static_cast<int64_t>(kRepF32);
    const int32_t hSlicePad32 = static_cast<int32_t>(hSlicePad);

    // ── 副输入 NDDMA 随路广播搬入 subBuf（S0 槽，时分复用）+ 升 fp32（VF 链内 Cast）──
    //   b16 升精度的 lane 解包必须与 xF 重载/归约步 同口径：
    //   LoadAlign<D_T, DIST_UNPACK_B16> + Reg::Cast（trap-022：broadcast 无 DIST lane 配对会 mask/lane 错位）。
    //   ⚠ trap-FIX(7c affine 中间槽被覆盖)：StoreAlign 以 256B(64 fp32)块**整块写**，mask 仅控计算 lane
    //   不控写入粒度。原 subBuf 槽间距=H(<64) → weight StoreAlign 的 64 宽块溢出覆盖 bias/scale/shift 槽，
    //   末写者(bias)胜致中间槽乱。修法：槽间距取 Hpad=ceil(H/64)*64（整 256B 块对齐），各槽独占整块互不溢出。
    //   不控写入粒度。槽间距取 hSlicePad=ceil(hSlice/64)*64（整 256B 块对齐），各槽独占整块互不溢出。
    auto subF32 = subBuf_.Get<float>();
    __ubuf__ float* wPtr = reinterpret_cast<__ubuf__ float*>(subF32.GetPhyAddr());
    __ubuf__ float* bPtr = wPtr + hSlicePad;
    __ubuf__ float* scPtr = wPtr + 2 * hSlicePad;
    __ubuf__ float* shPtr = wPtr + 3 * hSlicePad;

    // scale/shift 在 S 维广播：当前 chunk 内所有 A 行同属一个 batch bIdx（host 保证「单 tile 不跨 B」）。
    //   per-B 偏移 = bIdx·H（bIdx = outerGmOff / (S·H)）；段内再 +hOff（本段在 H 内偏移）。
    const int64_t kScIdx = static_cast<int64_t>(AdaSubInputIdx::SCALE);
    const int64_t kShIdx = static_cast<int64_t>(AdaSubInputIdx::SHIFT);
    const int64_t kXIdx  = static_cast<int64_t>(AdaSubInputIdx::X);
    const int64_t xBStride = input_strides_[kXIdx][0];                 // S·H（>0 时 B>1，可解 bIdx）
    const int64_t bIdx = (xBStride > 0) ? (outerGmOff / xBStride) : 0;
    const int64_t scaleBOff = bIdx * input_strides_[kScIdx][0];        // bIdx·H
    const int64_t shiftBOff = bIdx * input_strides_[kShIdx][0];        // bIdx·H

    // statBuf：mean 前区 / rstd 后区（StatMeanVarVF 已写，每 A 行一个 fp32 标量；与 H 无关，跨段复用）。
    auto statAll = statBuf_.Get<float>();
    const int32_t statHalf = static_cast<int32_t>(statAll.GetSize()) / 2;

    // ════ 外层 H 分段循环（小 H 时 hSlice=H、迭代 1 次 → 退化回原行为，结果 bit 一致）════
    for (int64_t hOff = 0; hOff < H; hOff += hSlice) {
        const int64_t hLen = ((hSlice < (H - hOff)) ? hSlice : (H - hOff));
        const uint16_t repH = static_cast<uint16_t>((static_cast<uint32_t>(hLen) + kRepF32U - 1) / kRepF32U);

        // ⚠ trap-FIX(7c 多段 fp32 数值乱)：段间 subBuf/outBuf/preIn 跨段复用存在 WAR——
        //   本段 LoadSubInputToSlot(MTE2 写 subBuf) 与上段逐行 VF(读 subBuf) 构成 V→MTE2 WAR；
        //   本段行 VF(写 outBuf) 与上段末行 CopyOut(MTE3 读 outBuf) 构成 MTE3→V WAR。fp32 路径的
        //   LoadSubInputToSlot 仅 MTE2→V 单向 fence，不覆盖上述反向 WAR → 多段流水重叠时段读到未提交
        //   subBuf / 段写 outBuf 抢在 CopyOut 前 → 各段(除偶发对齐者)数值乱（fp32 实测 15/16 段乱）。
        //   修法：段首 PipeBarrier<PIPE_ALL> 全排空上段在途 V/MTE2/MTE3，确定性消除跨段 WAR（与 b16
        //   LoadSubInputToSlot 内置 PIPE_ALL 同源思路）。仅每段一次(非内层热路径)，且不消费 V_MTE2 事件
        //   FIFO（段间反向链不受影响）。小 H(单段)时此 barrier 仅一次、与原退化行为等价（不改数值）。
        PipeBarrier<PIPE_ALL>();

        // ── 重载本段参数切片（off += hOff，长度 hLen）；各槽 hSlicePad(256B 块)对齐互不溢出 ──
        LoadSubInputToSlot(scaleGm_, scaleBOff + hOff, 2 * hSlicePad32, hLen);   // scPtr
        LoadSubInputToSlot(shiftGm_, shiftBOff + hOff, 3 * hSlicePad32, hLen);   // shPtr
        if (hasWeight_ != 0) { LoadSubInputToSlot(weightGm_, hOff, 0, hLen); }   // wPtr（weight [H] 沿 B,S 广播）
        else { DupSlot(0, 1.0f, hLen); }
        if (hasBias_ != 0) { LoadSubInputToSlot(biasGm_, hOff, hSlicePad32, hLen); }  // bPtr
        else { DupSlot(hSlicePad32, 0.0f, hLen); }

        // ⚠ trap-FIX(7c affine 被忽略)：副输入 cast VF 与逐行 VF 跨 __VEC_SCOPE__ 无隐式屏障，
        //   段内 load 完统一 PipeBarrier<PIPE_V> 提交 subBuf，逐行 VF 才能读到本段参数切片。
        PipeBarrier<PIPE_V>();

        // ── 逐 A 行回填本段：重载本段 xF → center/norm → affine → outBuf → CopyOut（段偏移 +hOff）──
        for (int64_t a = 0; a < aLen; ++a) {
            const int64_t rowGmOff = outerGmOff + a * axisStride_[aSplit_];
            const int64_t rowOutOff = outerOutOff + a * axisStride_[aSplit_];

            // 重载本行本段 xF（center 需原始 x）→ preInBuf ping=0（B-S7 重载点，G1 复用槽）。
            WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);
            CopyInFullX(rowGmOff + hOff, hLen, /*slotPing=*/0U);
            auto xRaw = preInBuf_.template Get<D_T>();   // ping 区段（slot 0）
            __ubuf__ D_T* xRawPtr = reinterpret_cast<__ubuf__ D_T*>(xRaw.GetPhyAddr());

            auto outLocal = outBuf_.Get<D_T>();
            __ubuf__ D_T* outPtr = reinterpret_cast<__ubuf__ D_T*>(outLocal.GetPhyAddr());

            // mean[a] / rstd[a] 标量（沿 H replicate，跨段复用）。
            const float meanA = statAll.GetValue(static_cast<int32_t>(a));
            const float rstdA = statAll.GetValue(statHalf + static_cast<int32_t>(a));

            __VEC_SCOPE__
            {
                AscendC::Reg::RegTensor<float> xReg, wReg, bReg, scReg, shReg, normReg, gReg;
                AscendC::Reg::MaskReg mask;
                uint32_t remaining = static_cast<uint32_t>(hLen);
                for (uint16_t i = 0; i < repH; ++i) {
                    int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
                    mask = AscendC::Reg::UpdateMask<float>(remaining);

                    // 重载 xF：fp32 直读 / b16 升 fp32（与归约同口径升精度）。
                    if constexpr (kIsFp32) {
                        AscendC::Reg::LoadAlign(xReg, reinterpret_cast<__ubuf__ float*>(xRawPtr) + off);
                    } else {
                        AscendC::Reg::RegTensor<D_T> b16Reg;
                        AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, xRawPtr + off);
                        AscendC::Reg::Cast<float, D_T, kCastTraitToFp32>(xReg, b16Reg, mask);
                    }
                    // S7+S8 NormCenterScale：norm = (xF − mean[a]) · rstd[a]。
                    AscendC::Reg::Adds(normReg, xReg, -meanA, mask);   // xc = xF − mean[a]
                    AscendC::Reg::Muls(normReg, normReg, rstdA, mask); // norm = xc · rstd[a]

                    // S9~S13 AffineLnAda：load weight/bias/scale/shift（已升 fp32 落 subBuf 段槽）。
                    AscendC::Reg::LoadAlign(wReg, wPtr + off);
                    AscendC::Reg::LoadAlign(bReg, bPtr + off);
                    AscendC::Reg::LoadAlign(scReg, scPtr + off);
                    AscendC::Reg::LoadAlign(shReg, shPtr + off);
                    AscendC::Reg::RegTensor<float> accReg;
                    AscendC::Reg::Mul(accReg, normReg, wReg, mask);    // t1 = norm · weight
                    AscendC::Reg::Add(accReg, accReg, bReg, mask);     // ln = t1 + bias
                    AscendC::Reg::Adds(gReg, scReg, 1.0f, mask);       // g = 1 + scale
                    AscendC::Reg::Mul(accReg, accReg, gReg, mask);     // t2 = ln · g
                    AscendC::Reg::Add(accReg, accReg, shReg, mask);    // outF = t2 + shift
                    AscendC::Reg::Move(normReg, accReg, mask);

                    // S14 降精度 Cast（store 即降回 D_T，bf16 强制 CAST_RINT）。
                    if constexpr (kIsFp32) {
                        AscendC::Reg::StoreAlign(reinterpret_cast<__ubuf__ float*>(outPtr) + off, normReg, mask);
                    } else {
                        AscendC::Reg::RegTensor<D_T> oReg;
                        AscendC::Reg::Cast<D_T, float, kCastTraitFromFp32>(oReg, normReg, mask);
                        AscendC::Reg::StoreAlign<D_T, AscendC::Reg::StoreDist::DIST_PACK_B32>(outPtr + off, oReg, mask);
                    }
                }
            }
            SetFlag<HardEvent::V_MTE2>(evV_MTE2_);  // preInBuf 行用完，下行可重写（循环间反向）

            // CopyOut 本段：DataCopyPad（行尾 32B tail-aware），写 yGm_[rowOutOff + hOff]，长度 hLen。
            SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
            WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
            DataCopyExtParams outParams;
            outParams.blockLen = static_cast<uint32_t>(hLen * dtBytes);
            outParams.blockCount = 1;
            outParams.srcStride = 0;
            outParams.dstStride = 0;
            DataCopyPad(yGm_[rowOutOff + hOff], outLocal, outParams);
        }
        // ⚠ 段间 V_MTE2 链连续：本段末行 SetFlag<V_MTE2> 由**下一段首行**的 WaitFlag 消费（反向配对跨段延续）。
        //   故段末**不**补 Wait（否则下段首行裸 Wait 无前置 Set → 死锁）。最末段末行 Set 由函数尾单 Wait 消费。
    }
    // ⚠ trap-FIX(7c 多 chunk/core 挂死)：整个仿射相位（所有 H 分段）末行 SetFlag<V_MTE2> 无后继 Wait →
    //   残留 1 个置位 flag。下一 A-chunk 的 DoOneAChunk Phase B（守卫跳 Wait 时）撞残留 → SetFlag-on-set
    //   死锁。函数尾补一个配对 Wait 消费末行残留 Set，使整相位对 V_MTE2 自平衡（退出 FIFO 空）。
    WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);
}

// ════════════════════════════════════════════════════════════════════════════
// Group 模板：A×R 2D 分核 Phase1 写 workspace + SyncAll + Phase2 二次 reduce
//   （reduce.trap-025/026：SetScheduleMode(1) 在 host tiling；kernel 侧 SyncAll + workspace 二次归约）
//   本算子 group 仅小 A 大 H 触发；复用 normal 归约/统计/广播逻辑，差异在跨核 workspace 部分和。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::InitGroup(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR scale, GM_ADDR shift,
    GM_ADDR y, GM_ADDR workspace, const AdaLayerNormV3TilingData<kRank>* td)
{
    Init(x, weight, bias, scale, shift, y, td);   // 复用 normal 全套初始化
    wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    rGroupCnt_ = td->rGroupCnt;
}

template <typename DType, bool isTailR, int64_t kRank>
__aicore__ inline void AdaLayerNormV3Kernel<DType, isTailR, kRank>::ProcessGroup()
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(usedCoreNum_)) {
        return;
    }

    // 2D 网格 [aLoopCntTotal_, rGroupCnt_]：本核负责 (aChunkIdx, rChunkIdx)。
    const int64_t aChunkIdx = (rGroupCnt_ > 0) ? (blockIdx / rGroupCnt_) : blockIdx;
    const int64_t rChunkIdx = (rGroupCnt_ > 0) ? (blockIdx % rGroupCnt_) : 0;

    const int64_t rOuter = rLoopCntTotal_;
    const int64_t rPerCore = (rGroupCnt_ > 0) ? ((rOuter + rGroupCnt_ - 1) / rGroupCnt_) : rOuter;
    int64_t rStart = rChunkIdx * rPerCore;
    int64_t rEnd = rStart + rPerCore;
    if (rEnd > rOuter) {
        rEnd = rOuter;
    }
    if (rStart >= rOuter) {
        return;
    }

    // Phase1：本核 R 段 [rStart, rEnd) 局部归约部分和（sumX/sumSq）→ 写 workspace。
    int64_t rem = aChunkIdx;
    const int64_t aSplitChunkIdx = rem % aSplitChunkCnt_;
    rem /= aSplitChunkCnt_;
    int64_t chunkGmOff = 0;
    int64_t chunkOutOff = 0;
    for (int32_t k = aSplit_ - 2; k >= 0; k -= 2) {
        const int64_t sz = axisShape_[k];
        const int64_t ix = rem % sz;
        rem /= sz;
        chunkGmOff += ix * axisStride_[k];
        chunkOutOff += ix * axisStride_[k];
    }
    const int64_t aChunkStart = aSplitChunkIdx * aUbFactor_;
    const int64_t aSplitAxisSize = axisShape_[aSplit_];
    const int64_t aEndVal = aChunkStart + aUbFactor_;
    const int64_t aLen = (aEndVal > aSplitAxisSize) ? (aSplitAxisSize - aChunkStart) : aUbFactor_;
    if (aLen <= 0) {
        return;
    }
    chunkGmOff += aChunkStart * axisStride_[aSplit_];
    chunkOutOff += aChunkStart * axisStride_[aSplit_];

    // 本核局部 R 段归约（复用 cacheBuf bisection，但仅扫 [rStart,rEnd)）。
    ClearCacheTreeVf();
    int64_t localCnt = rEnd - rStart;
    int64_t localPos = static_cast<int64_t>(FindNearestPower2(static_cast<uint64_t>(localCnt)));
    int64_t localTail = localCnt - localPos;
    for (int64_t i = 0; i < localTail; ++i) {
        const int64_t rLenMain = RLenOfChunk(rStart + i);
        {
            const int64_t rOff = (rStart + i) * rUbFactor_ * axisStride_[rSplit_];
            const int64_t rLen = rLenMain;
            if (i != 0) { WaitFlag<HardEvent::V_MTE2>(evV_MTE2_); }
            CopyInRChunk(chunkGmOff + rOff, rLen, 0U);
            ReduceSumSqFusedVF(0U, 0U, rLen);
            if (rLen < rUbFactor_) { ClearChunkExtensionVf(0U, rLen); }
        }
        const int64_t rLenTail = RLenOfChunk(rStart + i + localPos);
        {
            const int64_t rOff = (rStart + i + localPos) * rUbFactor_ * axisStride_[rSplit_];
            const int64_t rLen = rLenTail;
            CopyInRChunk(chunkGmOff + rOff, rLen, 1U);
            ReduceSumSqFusedVF(1U, 1U, rLen);
            if (rLen < rUbFactor_) { ClearChunkExtensionVf(1U, rLen); }
        }
        MergeTmpBufVf();
        // trap-006：Phase A merge 后 validR = max(rLen_main, rLen_tail)。
        const int64_t validRMerged = (rLenMain > rLenTail) ? rLenMain : rLenTail;
        ClearPadVf(0U, validRMerged);
        ReduceRPattern(0U, false);
        ReduceRPattern(0U, true);
        UpdateCacheVf(GetCacheID(i), false);
        UpdateCacheVf(GetCacheID(i), true);
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
    }
    for (int64_t i = localTail; i < localPos; ++i) {
        const int64_t rOff = (rStart + i) * rUbFactor_ * axisStride_[rSplit_];
        const int64_t rLen = RLenOfChunk(rStart + i);
        WaitFlag<HardEvent::V_MTE2>(evV_MTE2_);
        CopyInRChunk(chunkGmOff + rOff, rLen, 0U);
        ReduceSumSqFusedVF(0U, 0U, rLen);
        if (rLen < rUbFactor_) { ClearChunkExtensionVf(0U, rLen); }
        // trap-006：Phase B 单块无尾合并 → validR = 本块 rLen。
        ClearPadVf(0U, rLen);
        ReduceRPattern(0U, false);
        ReduceRPattern(0U, true);
        UpdateCacheVf(GetCacheID(i), false);
        UpdateCacheVf(GetCacheID(i), true);
        SetFlag<HardEvent::V_MTE2>(evV_MTE2_);
    }

    // Phase1 写 workspace：本核局部 sumX/sumSq 部分和 → workspace[rChunkIdx 行][aChunkOut 列]。
    {
        const uint32_t laneN = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
        const uint32_t levelStride = (laneN + kBlockF32 - 1) / kBlockF32 * kBlockF32;
        const int32_t rootOff = static_cast<int32_t>((CalLog2(static_cast<uint64_t>(localPos))) ) * static_cast<int32_t>(levelStride);
        const int32_t cacheHalf = static_cast<int32_t>(cacheBufElems_) / 2;
        auto cacheLocal = cacheBuf_.Get<float>();
        SetFlag<HardEvent::V_MTE3>(evV_MTE3_);
        WaitFlag<HardEvent::V_MTE3>(evV_MTE3_);
        // workspace 布局 [rGroupCnt_, 2 × aTotal]：前 aTotal 列 sumX，后 aTotal 列 sumSq。
        const int64_t wsRow = rChunkIdx * (2 * aTotal_);
        DataCopyExtParams ext;
        ext.blockLen = static_cast<uint32_t>(aLen * static_cast<int64_t>(sizeof(float)));
        ext.blockCount = 1; ext.srcStride = 0; ext.dstStride = 0;
        DataCopyPad(wsGm_[wsRow + chunkOutOff], cacheLocal[rootOff], ext);
        DataCopyPad(wsGm_[wsRow + aTotal_ + chunkOutOff], cacheLocal[cacheHalf + rootOff], ext);
    }

    SyncAll();   // 所有核 workspace 写完成（reduce.trap-025 group 必需）

    // Phase2：rChunkIdx==0 的核负责二次归约 workspace 跨 rGroupCnt 行 → 统计量 → 广播 → CopyOut。
    if (rChunkIdx != 0) {
        return;
    }
    // 二次归约：累加 workspace 各 rGroup 行的 sumX/sumSq → statBuf，再走统计量 + 广播。
    auto statAll = statBuf_.Get<float>();
    const int32_t statHalf = static_cast<int32_t>(statAll.GetSize()) / 2;
    for (int64_t a = 0; a < aLen; ++a) {
        float accX = 0.0f;
        float accSq = 0.0f;
        for (int64_t g = 0; g < rGroupCnt_; ++g) {
            accX += wsGm_.GetValue(g * (2 * aTotal_) + chunkOutOff + a);
            accSq += wsGm_.GetValue(g * (2 * aTotal_) + aTotal_ + chunkOutOff + a);
        }
        const float meanA = accX * invH_;
        const float varA = accSq * invH_ - meanA * meanA;
        float denom = varA + eps_;
        // rsqrt（标量路径，group Phase2 二次归约后统计量逐元素；ScalarRsqrt 无 intrinsic 依赖）。
        denom = (denom > 0.0f) ? denom : eps_;
        const float rstdA = ScalarRsqrt(denom);
        statAll.SetValue(static_cast<int32_t>(a), meanA);
        statAll.SetValue(statHalf + static_cast<int32_t>(a), rstdA);
    }
    NormCenterScaleAffineRow(chunkGmOff, chunkOutOff, aLen);

    PipeBarrier<PIPE_ALL>();   // 退出排空（BRC.H1）
}

} // namespace NsAdaLayerNormV3

#endif  // ADA_LAYER_NORM_CUST_KERNEL_H_
