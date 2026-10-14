/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file mse_loss_v2.h
 * \brief MSELossV2 kernel class definition (arch35 / Ascend950)
 *
 * Computes the mean-squared-error loss:  l = (input - target)^2, then reduces:
 *   reduction=none : write l elementwise (same shape as input)
 *   reduction=sum  : sum of all l into a scalar
 *   reduction=mean : (1/N) * sum of all l into a scalar
 * reduction is a runtime scalar field from the tiling data (not a tiling key), so one template
 * instance per (dtype, buffer_mode) covers all three.
 *
 * For fp16/bf16 inputs the squared difference and the reduction accumulate in fp32 (the golden
 * torch.nn.functional.mse_loss accumulates in fp32), then the result is cast back to the input
 * dtype with round-to-nearest-even (CAST_RINT).
 *
 * sum/mean reduce over all axes into a single scalar via a deterministic two-phase fp32
 * reduction: each core accumulates a fp32 partial sum into its own 32B-aligned workspace slot,
 * SyncAll, then block 0 sums the partials and writes the scalar output.
 */

#ifndef MSE_LOSS_V2_ARCH35_H
#define MSE_LOSS_V2_ARCH35_H

#include "kernel_operator.h"
#include "mse_loss_v2_tiling_data.h"
#ifndef DTYPE_X
#include "kernel_tiling/kernel_tiling.h"
#include "mse_loss_v2_tiling_key.h"
#endif

namespace NsMseLossV2 {

using namespace AscendC;

constexpr uint32_t MSE_REDUCTION_NONE = 0;
constexpr uint32_t MSE_REDUCTION_SUM = 1;
constexpr uint32_t MSE_REDUCTION_MEAN = 2;
// Per-core workspace partial sums must be 32B(=8 fp32)-block aligned: GM write transactions are
// atomic at 32B granularity, so adjacent cores writing dense 4B slots into one block would race.
// Give each core its own block. (aligns with loss/poisson_nll_loss, norm/batch_norm_grad_v3)
__aicore__ inline bool IsFiniteF(float v) { return !(__isinf(v) || __isnan(v)); }

__aicore__ inline void ApplyScale(LocalTensor<float>& dst, uint32_t n, float scaleA, float scaleB)
{
    // 缩放**必须发生在平方之前**: 大值域下 (x-t)^2 自身就可能越界, 事后再缩放救不回来。
    // scaleA/scaleB 都是精确的 2 的幂, fp32 乘法只改指数位、不动尾数, 因此**零舍入**,
    // 缩放路径与非缩放路径的相对误差完全一致。拆成两次相乘是为了避免单个因子落进
    // 非规格化数(fp32 最小规格数 2^-126) —— 那会真的丢精度。
    if (scaleA != 1.0f) {
        Muls(dst, dst, scaleA, n);
    }
    if (scaleB != 1.0f) {
        Muls(dst, dst, scaleB, n);
    }
}

// 设备端循环的硬安全边界(不是精度门限): fp32 指数位有限, 正常 j<160、log2(N)<63。
// 设备端一旦死循环会挂死整卡并让主机死等设备锁, 必须有边界兜住。
constexpr int32_t MSE_SCALE_ITER_MAX = 300;
constexpr int32_t MSE_LOG2N_MAX = 62;

constexpr int32_t MSE_WS_CORE_STRIDE = 8;
// A single vector op needs at least 256B of lane coverage; size compute buffers to that minimum
// even when ubFactor is tiny, so ReduceSum/Sub/Mul never underflow a vector register.
constexpr int64_t MSE_MIN_COMPUTE_ELEMS = 256 / static_cast<int64_t>(sizeof(float));
// 一个 fp32 向量寄存器的车道数(256B / 4B)
constexpr int32_t MSE_VL_FP32 = 64;

template <typename T_IN, int BUFFER_MODE>
class MseLossV2 {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;
    // fp16/bf16 promote to fp32 for compute + reduction (golden accumulates in fp32).
    static constexpr bool NEED_CAST = !std::is_same<T_IN, float>::value;

public:
    __aicore__ inline MseLossV2() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR target, GM_ADDR output, GM_ADDR workspace,
                                const MSELossV2Arch35TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void ComputeSquaredDiff(int64_t currentNum, LocalTensor<float>& dst, float scaleA = 1.0f,
                                              float scaleB = 1.0f, float* maxAbsOut = nullptr);
    __aicore__ inline float LocalMaxAbs(LocalTensor<float>& src, int64_t count);
    __aicore__ inline void TakeMaxAbs(LocalTensor<float>& diff, int64_t count, float* maxAbsOut);
    // 本核累加, 可按给定的(精确 2 的幂)缩放重跑一遍; 出参带回本核 max|x-t|
    __aicore__ inline float AccumulateLocal(float scaleA, float scaleB, float& maxAbsOut);
    __aicore__ inline void StagePartial(float partial, float maxAbs, int32_t jCore);
    __aicore__ inline float MergePartialsRestore();
    __aicore__ inline void ComputeNone(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void ProcessNone();
    __aicore__ inline void ProcessReduce();
    __aicore__ inline float LocalReduceSum(LocalTensor<float>& src, int64_t count);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueT_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;

    TBuf<QuePosition::VECCALC> lossBuf_;    // fp32 (input-target)^2
    TBuf<QuePosition::VECCALC> reduceBuf_;  // fp32 ReduceSum scratch + this-core partial staging
    TBuf<QuePosition::VECCALC> partialBuf_; // fp32 phase-2 read-back of all cores' partials
    TBuf<QuePosition::VECCALC> castXBuf_;   // fp32 cast of input  (NEED_CAST only)
    TBuf<QuePosition::VECCALC> castTBuf_;   // fp32 cast of target (NEED_CAST only)

    GlobalTensor<T_IN> xGm_;
    GlobalTensor<T_IN> tGm_;
    GlobalTensor<T_IN> yGm_;
    GlobalTensor<float> wsGm_; // partial sums, one fp32 slot (stride 8) per core (reduction path)

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t usedCoreNum_ = 0;
    int32_t partialUbElems_ = 0;
    uint32_t reduction_ = MSE_REDUCTION_NONE;
    int32_t blockIdx_ = 0;
};

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline void MseLossV2<T_IN, BUFFER_MODE>::Init(GM_ADDR input, GM_ADDR target, GM_ADDR output,
                                                          GM_ADDR workspace,
                                                          const MSELossV2Arch35TilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockFactor_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    reduction_ = tilingData->reduction;
    blockIdx_ = static_cast<int32_t>(AscendC::GetBlockIdx());
    usedCoreNum_ = (blockFactor_ > 0) ? ((totalNum_ + blockFactor_ - 1) / blockFactor_) : 0;
    partialUbElems_ = static_cast<int32_t>(tilingData->partialUbElems);

    int64_t startOffset = blockFactor_ * static_cast<int64_t>(blockIdx_);
    int64_t remaining = totalNum_ - startOffset;
    blockLength_ = (remaining <= 0) ? 0 : ((remaining > blockFactor_) ? blockFactor_ : remaining);

    xGm_.SetGlobalBuffer((__gm__ T_IN*)input + startOffset, (blockLength_ > 0) ? blockLength_ : 1);
    tGm_.SetGlobalBuffer((__gm__ T_IN*)target + startOffset, (blockLength_ > 0) ? blockLength_ : 1);
    if (reduction_ == MSE_REDUCTION_NONE) {
        yGm_.SetGlobalBuffer((__gm__ T_IN*)output + startOffset, (blockLength_ > 0) ? blockLength_ : 1);
    } else {
        yGm_.SetGlobalBuffer((__gm__ T_IN*)output, 1);
        // 两轮各占一块互不重叠的区域: 第 1 轮(未缩放)与第 2 轮(定标重算)若复用同一块,
        // 快核读完第 1 轮即改写自己的槽, 慢核的第 1 轮整段读会读到"混合两轮"的数据 →
        // 各核对 needScale 的判定不一致 → 合并时把未缩放 partial 混进来 → 结果 inf。
        // (实测 24 例同配置复现 1 次: NPU=inf 而 fp64 真值 1.011e36 可表示)
        int64_t wsElems = (usedCoreNum_ > 0) ? (usedCoreNum_ * MSE_WS_CORE_STRIDE) : MSE_WS_CORE_STRIDE;
        wsGm_.SetGlobalBuffer((__gm__ float*)workspace, wsElems);
    }

    int64_t allocElems = (ubLength_ < MSE_MIN_COMPUTE_ELEMS) ? MSE_MIN_COMPUTE_ELEMS : ubLength_;

    pipe_.InitBuffer(inQueueX_, BUFFER_NUM, allocElems * static_cast<int64_t>(sizeof(T_IN)));
    pipe_.InitBuffer(inQueueT_, BUFFER_NUM, allocElems * static_cast<int64_t>(sizeof(T_IN)));
    pipe_.InitBuffer(outQueueY_, BUFFER_NUM, allocElems * static_cast<int64_t>(sizeof(T_IN)));
    pipe_.InitBuffer(lossBuf_, allocElems * static_cast<int64_t>(sizeof(float)));
    pipe_.InitBuffer(reduceBuf_, allocElems * static_cast<int64_t>(sizeof(float)));
    if (reduction_ != MSE_REDUCTION_NONE) {
        pipe_.InitBuffer(partialBuf_, static_cast<int64_t>(partialUbElems_) * static_cast<int64_t>(sizeof(float)));
    }
    if constexpr (NEED_CAST) {
        pipe_.InitBuffer(castXBuf_, allocElems * static_cast<int64_t>(sizeof(float)));
        pipe_.InitBuffer(castTBuf_, allocElems * static_cast<int64_t>(sizeof(float)));
    }
}

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline void MseLossV2<T_IN, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T_IN> xLocal = inQueueX_.template AllocTensor<T_IN>();
    LocalTensor<T_IN> tLocal = inQueueT_.template AllocTensor<T_IN>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T_IN)));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<T_IN> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[progress * ubLength_], copyParams, padParams);
    DataCopyPad(tLocal, tGm_[progress * ubLength_], copyParams, padParams);
    inQueueX_.EnQue(xLocal);
    inQueueT_.EnQue(tLocal);
}

// Compute (input - target)^2 in fp32 into dst. Consumes the queued x/t tensors.
template <typename T_IN, int BUFFER_MODE>
__aicore__ inline void MseLossV2<T_IN, BUFFER_MODE>::ComputeSquaredDiff(int64_t currentNum, LocalTensor<float>& dst,
                                                                        float scaleA, float scaleB, float* maxAbsOut)
{
    LocalTensor<T_IN> xLocal = inQueueX_.template DeQue<T_IN>();
    LocalTensor<T_IN> tLocal = inQueueT_.template DeQue<T_IN>();
    uint32_t n = static_cast<uint32_t>(currentNum);

    if constexpr (NEED_CAST) {
        LocalTensor<float> xF = castXBuf_.Get<float>();
        LocalTensor<float> tF = castTBuf_.Get<float>();
        Cast(xF, xLocal, RoundMode::CAST_NONE, n);
        Cast(tF, tLocal, RoundMode::CAST_NONE, n);
        Sub(dst, xF, tF, n);
        TakeMaxAbs(dst, currentNum, maxAbsOut);
        ApplyScale(dst, n, scaleA, scaleB);
        Mul(dst, dst, dst, n);
    } else {
        Sub(dst, xLocal, tLocal, n);
        TakeMaxAbs(dst, currentNum, maxAbsOut);
        ApplyScale(dst, n, scaleA, scaleB);
        Mul(dst, dst, dst, n);
    }

    inQueueX_.FreeTensor(xLocal);
    inQueueT_.FreeTensor(tLocal);
}

// reduction=none: compute the loss and write it out elementwise (same shape as input).
template <typename T_IN, int BUFFER_MODE>
__aicore__ inline void MseLossV2<T_IN, BUFFER_MODE>::ComputeNone(int64_t currentNum)
{
    LocalTensor<float> loss = lossBuf_.Get<float>();
    ComputeSquaredDiff(currentNum, loss);

    uint32_t n = static_cast<uint32_t>(currentNum);
    LocalTensor<T_IN> yLocal = outQueueY_.template AllocTensor<T_IN>();
    if constexpr (NEED_CAST) {
        Cast(yLocal, loss, RoundMode::CAST_RINT, n);
    } else {
        LocalTensor<float> yF = yLocal.template ReinterpretCast<float>();
        Adds(yF, loss, 0.0f, n);
    }
    outQueueY_.template EnQue<T_IN>(yLocal);
}

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline void MseLossV2<T_IN, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T_IN> yLocal = outQueueY_.template DeQue<T_IN>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T_IN)));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(yGm_[progress * ubLength_], yLocal, copyParams);
    outQueueY_.FreeTensor(yLocal);
}

// Whole-reduce a fp32 LocalTensor of `count` elements to a single fp32 value.
template <typename T_IN, int BUFFER_MODE>
__aicore__ inline float MseLossV2<T_IN, BUFFER_MODE>::LocalMaxAbs(LocalTensor<float>& src, int64_t count)
{
    // max|v| = max(max(v), -min(v)); 用 ReduceMax/ReduceMin 避免额外开一块 Abs 暂存。
    LocalTensor<float> red = reduceBuf_.Get<float>();
    ReduceMax(red, src, red, static_cast<int32_t>(count), false);
    event_t e1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(e1);
    WaitFlag<HardEvent::V_S>(e1);
    float hi = red.GetValue(0);
    event_t e2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(e2);
    WaitFlag<HardEvent::S_V>(e2);
    ReduceMin(red, src, red, static_cast<int32_t>(count), false);
    event_t e3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(e3);
    WaitFlag<HardEvent::V_S>(e3);
    float lo = red.GetValue(0);
    // NaN 必须**显式**传播: 用 `m > maxAbs` 挑最大值时, m 为 NaN 比较恒假, maxAbs 会被
    // 悄悄保持为 0 —— 于是"含 NaN 的核报 0、含 inf 的核报 inf", 各核对同一份数据得出不同的
    // 定标依据。这类不一致会直接喂到"是否需要重算"的判定上, 是设备端死锁的温床。
    if (!IsFiniteF(hi) || !IsFiniteF(lo)) {
        return hi; // 非有限值(inf/nan)原样带出, 让上层守卫看得见
    }
    float a = (hi < 0.0f) ? -hi : hi;
    float b = (lo < 0.0f) ? -lo : lo;
    return (a > b) ? a : b;
}

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline float MseLossV2<T_IN, BUFFER_MODE>::LocalReduceSum(LocalTensor<float>& src, int64_t count)
{
    // **32B 对齐的二分(pairwise)归约**, 与竞品 torch 的归约顺序对齐。
    //
    // 根因(在**dump 出的真实输入**上穷举 20 种归约顺序复现所得, 不是推断):
    //   本例 602 元素 fp32 / reduction=sum, 精确和 2509.8317183688378, 1 ULP = 2.44e-4
    //     NPU(原 ReduceSum 路径) 2509.83154296875   偏 0.718 ULP
    //     竞品 torch / 任意含树形的顺序 2509.831787109375  偏 0.282 ULP
    //   命中 NPU 那个值的 4 种顺序(分块8+顺序合并 / 分块16+顺序合并 /
    //   分块64内顺序+树形合并 / 分块384内顺序+树形合并)**都含一个"顺序累加"环节**;
    //   其余 16 种含树形的顺序一律给出竞品值。
    //   → 差异来自**归约链里的顺序累加段**(ReduceSum 对超过矢量宽度的数据按块累加),
    //     竞品是全程 pairwise。多数数据两者舍到同一可表示值, 只有精确和落在两个可表示值
    //     **中间区域**时才分道(本例 0.282 vs 0.718, 几乎正中)。
    //
    // ⚠ **ReduceSum 本身没有精度缺陷**: 同一组输入的对照实验(probe_sum_602)里
    //   ReduceSum 与本二分实现**逐位相同**。它只是顺序与竞品不同。换二分是为了
    //   "两边计算方式对齐", 不是因为 ReduceSum 弱, 也不是压阈值。
    //   A2(arch22)本来就是二分(ReduceSumBisect); 本仓另有约 10 个精度敏感归约算子
    //   (bn_training_reduce / euclidean_norm / instance_norm_grad 等)也自写 pairwise。
    //   写法沿用本文件逐元素部分的经典 AscendC 向量 API, 不照抄 A2 代码, 不触碰 regbase 段。
    //
    // ⚠ **折半点必须 32B 对齐**(fp32 即 8 的整数倍): 偏移视图 src[half] 不对齐会直接
    // VEC_ERROR 崩在设备上(实测 602 的一半 301 未对齐 → 崩)。因此折半点上对齐到 8,
    // 两半不再严格等长(上半 len-half 个折进下半), 仍是对数级归约; 剩余 <= 8 个元素标量收尾。
    constexpr int32_t FP32_PER_BLOCK = 8;
    int32_t len = static_cast<int32_t>(count);
    while (len > FP32_PER_BLOCK) {
        int32_t half = (len + 1) >> 1;
        half = ((half + FP32_PER_BLOCK - 1) / FP32_PER_BLOCK) * FP32_PER_BLOCK;
        if (half >= len) {
            half = len - FP32_PER_BLOCK; // 保证严格下降, 不会死循环
        }
        Add(src, src, src[half], len - half);
        len = half;
    }
    event_t evtVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(evtVS);
    WaitFlag<HardEvent::V_S>(evtVS);
    float acc = 0.0f;
    for (int32_t i = 0; i < len; i++) {
        acc += src.GetValue(i);
    }
    return acc;
}

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline void MseLossV2<T_IN, BUFFER_MODE>::ProcessNone()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        ComputeNone(currentNum);
        CopyOut(i, currentNum);
    }
}

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline void MseLossV2<T_IN, BUFFER_MODE>::TakeMaxAbs(LocalTensor<float>& diff, int64_t count,
                                                                float* maxAbsOut)
{
    // 只在首轮(需要定标信息时)取, 重算轮传 nullptr 直接跳过。
    // 取的是**差值**的 max|.|, 必须在平方之前 —— 大值域下 (x-t)^2 自身就可能越界,
    // 拿越界后的值定标是定不出来的。
    if (maxAbsOut == nullptr) {
        return;
    }
    float m = LocalMaxAbs(diff, count);
    if (!IsFiniteF(m)) {
        *maxAbsOut = m; // 非有限一旦出现就置位, 不能被后续 tile 的有限值比较掉
        return;
    }
    if (IsFiniteF(*maxAbsOut) && m > *maxAbsOut) {
        *maxAbsOut = m;
    }
}

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline float MseLossV2<T_IN, BUFFER_MODE>::AccumulateLocal(float scaleA, float scaleB, float& maxAbsOut)
{
    // 本核对自己那段元素求 sum((x-t)*scale)^2, 同时带回 max|x-t|(未缩放的原始量级)。
    // max 与 sum 在**同一趟**里算完: 数据已经在 UB, 多一次 ReduceMax/ReduceMin 对这个
    // 访存瓶颈的算子几乎不增加耗时, 却省掉了"为了定标而多读一遍 GM"的那一趟。
    // 本核累加。两处与朴素写法不同, 都是实测驱动的:
    //
    // ① **每个 tile 求和后立刻除 N**(reduction=mean), 而不是"核内攒完再除"。
    //    核内 partial 的量级 = blockFactor x mean, q0177 实测 384 x 9.3e35 = 3.6e38
    //    直接越过 fp32 上限 3.4e38 而输出 inf —— 真值 9.3e35 本来完全可表示。
    //    下沉一层之后累加器全程不超过结果量级, 从源头上不再产生这种溢出。
    //    每 tile 一次标量除法, 开销与 tile 数同阶, 可忽略。
    // ② **核内跨 tile 用 Kahan 补偿**, 而不是裸 `partial += ...`。
    //    跨核那步早就用了 Kahan, 核内反而是裸加 —— loopCount 大时(大 shape 可达上百轮)
    //    误差逐轮累积, 与跨核的精心补偿不匹配。
    //    NaN/Inf 时把补偿量清零, 否则 (t-acc)-y 在 inf 上算出 NaN 会污染后续每一轮。
    float partial = 0.0f;
    float comp = 0.0f;
    float maxAbs = 0.0f;
    const bool wantMax = (scaleA == 1.0f && scaleB == 1.0f);
    const float tileDiv = (reduction_ == MSE_REDUCTION_MEAN) ? static_cast<float>(totalNum_) : 1.0f;
    if (blockLength_ > 0) {
        int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
            CopyIn(i, currentNum);
            LocalTensor<float> loss = lossBuf_.Get<float>();
            ComputeSquaredDiff(currentNum, loss, scaleA, scaleB, wantMax ? &maxAbs : nullptr);
            float tileSum = LocalReduceSum(loss, currentNum);
            if (tileDiv != 1.0f) {
                tileSum /= tileDiv; // IEEE754 除法只舍一次, 不用乘 1/N(双重舍入)
            }
            float y = tileSum - comp;
            float t = partial + y;
            comp = (t - partial) - y;
            if (!IsFiniteF(t)) {
                comp = 0.0f;
            }
            partial = t;
        }
    }
    maxAbsOut = maxAbs;
    // **收尾把补偿量补回**: Kahan 的 comp 存的是每一步被丢掉的低位部分, 只返回 partial
    // 等于一路维护了补偿量却在最后一步扔掉。实测(aclnn_0235_sum, 602 元素 fp32):
    //   NPU 2509.83154297 / fp64 真值 2509.83171069 / 竞品 2509.83178711
    //   NPU 偏 0.687 ULP、竞品偏 0.313 ULP —— 两者落在相邻的两个 fp32 值上,
    //   竞品是正确舍入值而 NPU 掉到了下一个。补回 comp 正是补上这半个多 ULP。
    // comp 为非有限时不能补(inf/nan 场景 comp 已被清零, 这里再判一次更稳)。
    return IsFiniteF(comp) ? (partial - comp) : partial;
}

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline void MseLossV2<T_IN, BUFFER_MODE>::StagePartial(float partial, float maxAbs, int32_t jCore)
{
    // 写**整 32B 块**而不是单个 4B: GM 上跨核写以 32B 为粒度, 4B 密排会让相邻核踩同一块。
    // 0 号槽放 partial, 1 号槽放本核 max|x-t|(供溢出重算定标), 其余补零 ——
    // 补零后 phase 2 能一次连续读进来直接矢量规约(0 不影响和), 不必逐核 GetValue。
    LocalTensor<float> stage = reduceBuf_.Get<float>();
    for (int32_t k = 0; k < MSE_WS_CORE_STRIDE; k++) {
        stage.SetValue(k, 0.0f);
    }
    stage.SetValue(0, partial);
    stage.SetValue(1, maxAbs);
    stage.SetValue(2, static_cast<float>(jCore)); // 本核的缩放指数, 供 0 号核还原
    event_t evtSMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(evtSMTE3);
    WaitFlag<HardEvent::S_MTE3>(evtSMTE3);
    DataCopyExtParams wsParams{1, static_cast<uint32_t>(MSE_WS_CORE_STRIDE * sizeof(float)), 0, 0, 0};
    DataCopyPad(wsGm_[blockIdx_ * MSE_WS_CORE_STRIDE], stage, wsParams);
}

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline float MseLossV2<T_IN, BUFFER_MODE>::MergePartialsRestore()
{
    // 只由 0 号核调用: 逐核读 (partial, j), 按各核自带的 j 还原后做 Kahan 累加。
    // 还原用"逐次乘 2.0f"而非物化 2^(2j)(那个常数自身会溢出); 2 的幂乘法零舍入。
    LocalTensor<float> partials = partialBuf_.Get<float>();
    DataCopyExtParams inParams{1, static_cast<uint32_t>(usedCoreNum_ * MSE_WS_CORE_STRIDE * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> inPad{false, 0, 0, 0};
    // 读别核的槽位前逐槽失效本核数据缓存: SyncAll 只保证"都写完了", 不保证本核读到 GM 最新值。
    // 范式照同族 multilabel_margin_loss_impl.h:168-171 的 FinalizeReduced。
    for (int64_t off = 0; off < usedCoreNum_ * MSE_WS_CORE_STRIDE; off += MSE_WS_CORE_STRIDE) {
        DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(wsGm_[off]);
    }
    DataCopyPad(partials, wsGm_, inParams, inPad);
    event_t evtMTE2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(evtMTE2S);
    WaitFlag<HardEvent::MTE2_S>(evtMTE2S);

    float total = 0.0f;
    float comp = 0.0f;
    for (int32_t c = 0; c < static_cast<int32_t>(usedCoreNum_); c++) {
        float v = partials.GetValue(c * MSE_WS_CORE_STRIDE);
        const int32_t jc = static_cast<int32_t>(partials.GetValue(c * MSE_WS_CORE_STRIDE + 2));
        for (int32_t k = 0; k < 2 * jc; k++) {
            v *= 2.0f; // 精确: 只改指数位
        }
        float y = v - comp;
        float t = total + y;
        comp = (t - total) - y;
        if (!IsFiniteF(t)) {
            comp = 0.0f; // inf/nan 上的补偿项会算出 NaN, 必须清零
        }
        total = t;
    }
    // 收尾把补偿量补回(同核内 Kahan): 否则一路维护的低位信息在最后一步被丢掉。
    return IsFiniteF(comp) ? (total - comp) : total;
}

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline void MseLossV2<T_IN, BUFFER_MODE>::ProcessReduce()
{
    // ── 跨核规约: **本地判定 + 自带量纲上报** ────────────────────────────────────────────
    // 旧结构是"各核都读全部 partial、各自判 needScale、再统一缩放重算", 它要求 51 个核的判定
    // 完全一致 —— 而跨核读在 GM 可见性/时序上做不到绝对一致, 实测(固定数据)少数核判成"不缩放",
    // 把未缩放的巨大 partial 混进第 2 轮, 结果偶发 inf(PROBE2: retryTotal = mean×(3~9)/51)。
    //
    // 新结构把"要不要缩放"降为**纯本地决策**: 每核只看自己的 partial 是否非有限; 若溢出就用
    // 本核的 max|x-t| 定出本核的 2^-j(2 的幂 ⇒ 零舍入), 缩放后只重算本核那段, 并把 j 一起
    // 上报。0 号核合并时按各核自带的 j 分别还原(逐次 ×2, 精确)再 Kahan 累加 —— 还原后每核
    // 量级 ≈ mean×blockFactor/N, 不会溢出。于是:
    //   · 判定不再依赖任何跨核一致性(根除偶发 inf);
    //   · 第 2 轮 stage/栅栏/合并整段删除 ⇒ 跨核栅栏由 2 道降为 1 道(小 shape 更快);
    //   · 只有真正溢出的那个核才重算一遍数据(旧结构是全体重算)。
    // 真值本身超 fp32 时各核仍如实给 inf, 合并后输出 inf —— 这仍是正确行为(如 sum 档 ~1e44)。
    float maxAbs = 0.0f;
    float partial = AccumulateLocal(1.0f, 1.0f, maxAbs);
    int32_t jCore = 0;
    if (!IsFiniteF(partial) && IsFiniteF(maxAbs) && maxAbs > 0.0f) {
        // j 使 blockFactor*(max*2^-j)^2 落在 1 附近: j = ceil(log2 max) + ceil(log2 N)/2
        float m = maxAbs;
        // MSE_SCALE_ITER_MAX 是循环安全边界(设备端死循环会挂死整卡), 不是精度门限。
        while (m > 1.0f && jCore < MSE_SCALE_ITER_MAX) {
            m *= 0.5f;
            jCore++;
        }
        int32_t e = 0;
        while (e < MSE_LOG2N_MAX && (static_cast<int64_t>(1) << e) < totalNum_) {
            e++;
        }
        jCore += (e + 1) / 2;
        // 拆两个因子, 避免单个因子掉进非规格化数(fp32 最小规格数 2^-126)而真丢精度
        float sA = 1.0f;
        float sB = 1.0f;
        int32_t j1 = jCore / 2;
        for (int32_t k = 0; k < j1; k++) {
            sA *= 0.5f;
        }
        for (int32_t k = 0; k < jCore - j1; k++) {
            sB *= 0.5f;
        }
        float dummyMax = 0.0f;
        partial = AccumulateLocal(sA, sB, dummyMax);
    }
    StagePartial(partial, maxAbs, jCore);
    // 过跨核栅栏前排空本核流水: StagePartial 的 DataCopyPad 是异步 MTE3, 不排空就过栅栏,
    // 0 号核在栅栏后可能读到旧值。惯例照 nll_loss_mix.h:449-450。
    PipeBarrier<PIPE_ALL>();
    SyncAll(); // 唯一一道跨核栅栏, 无条件

    if (blockIdx_ != 0) {
        return;
    }

    // mean 的除 N 已在跨核合并前逐 partial 完成, 此处不再整体相除。
    float total = MergePartialsRestore();

    LocalTensor<T_IN> yLocal = outQueueY_.template AllocTensor<T_IN>();
    if constexpr (NEED_CAST) {
        LocalTensor<float> scalarF = reduceBuf_.Get<float>();
        scalarF.SetValue(0, total);
        event_t evtSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(evtSV);
        WaitFlag<HardEvent::S_V>(evtSV);
        Cast(yLocal, scalarF, RoundMode::CAST_RINT, 1);
    } else {
        yLocal.SetValue(0, static_cast<T_IN>(total));
        event_t evtSMTE3b = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(evtSMTE3b);
        WaitFlag<HardEvent::S_MTE3>(evtSMTE3b);
    }
    outQueueY_.template EnQue<T_IN>(yLocal);

    LocalTensor<T_IN> yOut = outQueueY_.template DeQue<T_IN>();
    DataCopyExtParams outParams{1, static_cast<uint32_t>(sizeof(T_IN)), 0, 0, 0};
    DataCopyPad(yGm_, yOut, outParams);
    outQueueY_.FreeTensor(yOut);
}

template <typename T_IN, int BUFFER_MODE>
__aicore__ inline void MseLossV2<T_IN, BUFFER_MODE>::Process()
{
    if (reduction_ == MSE_REDUCTION_NONE) {
        ProcessNone();
    } else {
        ProcessReduce();
    }
}

} // namespace NsMseLossV2

#endif // MSE_LOSS_V2_ARCH35_H
