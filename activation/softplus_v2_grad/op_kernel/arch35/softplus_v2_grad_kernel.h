/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 *
 * SoftplusV2Grad Broadcast Kernel — scheme3 四模式选型 (TQue<DB=2>)
 *
 * 基于 ascendc-performance-best-practices/reference/broadcast/code/broadcast_add_kernel.cpp
 * 模板结构适配: LoadBroadcastInput 按 brcMode 分发到 BRC_NONE/NDDMA/DATACOPYPAD/UB.
 *
 * scheme3 优化项:
 *   - 四模式选型: Host 侧 PickBroadcastMode → Kernel 侧 LoadBroadcastInput 分发
 *   - BRC_NONE: DataCopyPadCompact 紧凑搬入 (无广播)
 *   - BRC_NDDMA: NDDMA 多维 DMA 广播 (保持 scheme1 的预计算优化)
 *   - BRC_DATACOPYPAD: DataCopyPadCompact + GM offset 寻址 (外层广播)
 *   - BRC_UB: DataCopyPadCompact(紧凑源) + UbBroadcast (UB 内 Broadcast 指令)
 *   - TQue<DB=2> 双缓冲, SoftplusV2GradVF (Reg API) 原样保留
 *   - FP16/BF16: Cast 到 fp32 计算 + cast 回, 广播路径同样处理
 */

#pragma once
#include "kernel_operator.h"
#include "softplus_v2_grad_tiling_struct.h"
#include "softplus_v2_grad_struct.h"
#include "softplus_v2_grad_vf.h"
#include "broadcast_common.h"  // 模板 helper: DataCopyPadCompact, UbBroadcast, UbSrcLen, FillUbShape

// ============================================================
// Adapter: RANK-sized array → BROADCAST_MAX_DIMS-sized (供模板 helper 使用)
// ============================================================
template <int64_t R>
__aicore__ inline void CopyToBrcMax(int64_t (&dst)[BrcDemo::BROADCAST_MAX_DIMS], const int64_t (&src)[R])
{
    for (int64_t i = 0; i < R; i++) dst[i] = src[i];
    for (int64_t i = R; i < BrcDemo::BROADCAST_MAX_DIMS; i++) dst[i] = 1;
}

__aicore__ inline void GetCoreRange(int64_t core_id, int64_t tiles_main, int64_t cores_tail, int64_t& start,
                                    int64_t& end)
{
    if (core_id < cores_tail) {
        start = core_id * (tiles_main + 1);
        end = start + tiles_main + 1;
    } else {
        start = cores_tail * (tiles_main + 1) + (core_id - cores_tail) * tiles_main;
        end = start + tiles_main;
    }
}

__aicore__ inline int64_t GetUBSplitRange(int64_t a_o_off, int64_t a_o, int64_t a_i, int64_t a_i_tail)
{
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

__aicore__ inline bool FlatToEffectiveCoord(int64_t flat, const int64_t* max_bro_shape, int64_t rank,
                                             int64_t split_axis, int64_t a_i, int64_t a_o, int64_t* eff_coord)
{
    for (int64_t d = 0; d < rank; d++)
        eff_coord[d] = 0;
    a_o = (a_o == 0) ? 1 : a_o;
    int64_t a_o_off = flat % a_o;
    int64_t outer = flat / a_o;
    for (int64_t d = split_axis - 1; d >= 0; d--) {
        eff_coord[d] = outer % max_bro_shape[d];
        outer /= max_bro_shape[d];
    }
    eff_coord[split_axis] = a_o_off * a_i;
    return true;
}

__aicore__ inline int64_t CalcOffset(const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t CalcTransferCount(const int64_t* normal_shape, int64_t rank, int64_t split_axis,
                                             int64_t a_i_seg)
{
    int64_t split_elems = (normal_shape[split_axis] == 1) ? 1 : a_i_seg;
    int64_t inner_elems = 1;
    for (int64_t d = split_axis + 1; d < rank; d++)
        inner_elems *= normal_shape[d];
    return split_elems * inner_elems;
}

// ============================================================
// SoftplusV2GradKernel — scheme3 四模式广播路径 Kernel 类
// 模板参数: T (dtype), RANK (padded rank: 4 or 8)
// ============================================================
template <typename T, int64_t RANK>
class SoftplusV2GradKernel {
    static constexpr int64_t ND = (RANK <= kMaxNdDmaDims) ? RANK : kMaxNdDmaDims;
    static constexpr uint32_t VL_F = AscendC::GetVecLen() / sizeof(float);

    AscendC::TPipe pipe_;
    const SoftplusV2GradTilingData<RANK>* td_;

    AscendC::GlobalTensor<T> gmIn_[kMaxInputSlots];
    AscendC::GlobalTensor<T> gmOut_[kMaxOutputSlots];

    // FP32 路径: TQue<DB=2>
    AscendC::TQue<AscendC::TPosition::VECIN, 2> qGrad_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> qSelf_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> qResult_;

    // FP16/BF16 路径: fp32 中间 TBuf
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufGradFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufSelfFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufResultFp32_;

    // scheme3: BRC_UB 紧凑源 TQue<DB=2> (广播前紧凑源, dtype T)
    // 用 TQue 替代 TBuf 以获得自动 MTE2→V 同步和 WAR hazard 保护
    AscendC::TQue<AscendC::TPosition::VECIN, 2> qSrc_;

    // P9: NDDMA 参数预计算 (Init 中完成, BRC_NDDMA 热循环仅更新变化字段)
    AscendC::MultiCopyParams<T, ND> nddmaParams_[kMaxInputSlots];
    int64_t nddmaOuterIters_[kMaxInputSlots];
    int64_t nddma_dims_;

    // scheme3: brcMode 缓存
    int32_t brcMode_[kMaxInputSlots];

    // P4: 标量参数缓存
    float beta_;
    float threshold_;
    bool isFp32_;

public:
    __aicore__ inline void Init(GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
                                const SoftplusV2GradTilingData<RANK>* td)
    {
        td_ = td;
        for (int i = 0; i < kMaxInputSlots; i++)
            gmIn_[i].SetGlobalBuffer((__gm__ T*)inputs[i]);
        for (int i = 0; i < kMaxOutputSlots; i++)
            gmOut_[i].SetGlobalBuffer((__gm__ T*)outputs[i]);

        // P4: 标量参数提前拷贝到局部成员
        beta_ = td_->beta;
        threshold_ = td_->threshold;
        isFp32_ = std::is_same_v<T, float>;

        // scheme3: 缓存 brcMode
        for (int i = 0; i < kMaxInputSlots; i++)
            brcMode_[i] = td_->brc_mode[i];

        // 检查是否有输入选了 BRC_UB → 决定是否分配 qSrc buffer
        bool anyUb = false;
        for (int i = 0; i < kMaxInputSlots; i++)
            if (brcMode_[i] == kBrcUb) anyUb = true;

        int64_t perBufBytes = td_->per_buf_bytes;

        if (isFp32_) {
            // FP32: 3 TQue<DB=2> + (anyUb ? 1 TQue<DB=2>(qSrc) : 0)
            pipe_.InitBuffer(qGrad_, 2, perBufBytes);
            pipe_.InitBuffer(qSelf_, 2, perBufBytes);
            pipe_.InitBuffer(qResult_, 2, perBufBytes);
            if (anyUb) pipe_.InitBuffer(qSrc_, 2, perBufBytes);
        } else {
            // FP16/BF16: 3 TQue<DB=2> (fp16) + 3 TBuf (fp32) + (anyUb ? 1 TQue<DB=2> (fp16 src) : 0)
            int64_t dtypeRatio = sizeof(float) / sizeof(T);  // fp16: 2, bf16: 2
            int64_t queBufBytes = perBufBytes / dtypeRatio;
            queBufBytes = queBufBytes & ~(kUbAlignBytes - 1);
            if (queBufBytes < kUbAlignBytes) queBufBytes = kUbAlignBytes;
            pipe_.InitBuffer(qGrad_, 2, queBufBytes);
            pipe_.InitBuffer(qSelf_, 2, queBufBytes);
            pipe_.InitBuffer(qResult_, 2, queBufBytes);
            pipe_.InitBuffer(bufGradFp32_, perBufBytes);
            pipe_.InitBuffer(bufSelfFp32_, perBufBytes);
            pipe_.InitBuffer(bufResultFp32_, perBufBytes);
            if (anyUb) pipe_.InitBuffer(qSrc_, 2, queBufBytes);
        }

        // P9: NDDMA 参数预计算 (仅 BRC_NDDMA 使用, 其他模式不调用)
        const int64_t* dstShape = td_->max_bro_shape;
        int64_t k = td_->split.axis;
        nddma_dims_ = (RANK - k <= ND) ? (RANK - k) : ND;
        for (int inp = 0; inp < kMaxInputSlots; inp++) {
            int64_t inner = 1;
            int64_t nd = 0;
            for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {
                nddmaParams_[inp].loopInfo.loopSize[nd] = (d == k) ? 0 : dstShape[d];
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = td_->input_strides[inp][d];
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                nddmaParams_[inp].loopInfo.loopLpSize[nd] = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd] = 0;
                inner *= (d == k) ? td_->split.a_i : dstShape[d];
                nd++;
            }
            for (; nd < ND; nd++) {
                nddmaParams_[inp].loopInfo.loopSize[nd] = 1;
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = 0;
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                nddmaParams_[inp].loopInfo.loopLpSize[nd] = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd] = 0;
            }
            nddmaOuterIters_[inp] = 1;
            for (int64_t d = k; d < RANK - nddma_dims_; d++)
                nddmaOuterIters_[inp] *= (d == k) ? td_->split.a_i : dstShape[d];
        }
    }

    __aicore__ inline void Process()
    {
        // P4: 热循环参数缓存为局部变量
        int64_t tiles_main  = td_->multicore.tiles_main;
        int64_t cores_tail  = td_->multicore.cores_tail;
        int64_t split_axis  = td_->split.axis;
        int64_t a_i_val     = td_->split.a_i;
        int64_t a_o_val     = td_->split.a_o;
        int64_t a_i_tail_val = td_->split.a_i_tail;

        int64_t start, end;
        GetCoreRange(AscendC::GetBlockIdx(), tiles_main, cores_tail, start, end);

        int64_t inner_count = 1;
        for (int64_t d = split_axis + 1; d < RANK; d++)
            inner_count *= td_->max_bro_shape[d];

        int64_t coord[RANK] = {};

        if constexpr (std::is_same_v<T, float>) {
            ProcessFP32(start, end, inner_count, coord,
                        split_axis, a_i_val, a_o_val, a_i_tail_val);
        } else {
            ProcessFP16BF16(start, end, inner_count, coord,
                            split_axis, a_i_val, a_o_val, a_i_tail_val);
        }
    }

private:
    // ============================================================
    // FP32 Process: TQue<DB=2> 自动双缓冲流水
    // ============================================================
    __aicore__ inline void ProcessFP32(int64_t start, int64_t end, int64_t inner_count, int64_t* coord,
                                        int64_t split_axis, int64_t a_i_val, int64_t a_o_val, int64_t a_i_tail_val)
    {
        for (int64_t flat = start; flat < end; flat++) {
            int64_t a_i_seg = GetUBSplitRange(flat % a_o_val, a_o_val, a_i_val, a_i_tail_val);
            int64_t count = a_i_seg * inner_count;
            FlatToEffectiveCoord(flat, td_->max_bro_shape, RANK, split_axis, a_i_val, a_o_val, coord);

            // CopyIn grad (MTE2) — LoadBroadcastInput 按 brcMode 分发
            auto gl = qGrad_.template AllocTensor<T>();
            LoadBroadcastInput(coord, 0, gl, a_i_seg);
            qGrad_.EnQue(gl);

            // CopyIn self (MTE2)
            auto sl = qSelf_.template AllocTensor<T>();
            LoadBroadcastInput(coord, 1, sl, a_i_seg);
            qSelf_.EnQue(sl);

            // DeQue → VF (V) — TQue 自动处理 MTE2→V 同步
            auto gv = qGrad_.template DeQue<T>();
            auto sv = qSelf_.template DeQue<T>();
            auto rv = qResult_.template AllocTensor<T>();

            uint16_t rep = AscendC::CeilDivision(count, VL_F);
            asc_vf_call<SoftplusV2GradVF<float>>(
                (__ubuf__ float*)rv.GetPhyAddr(),
                (__ubuf__ float*)sv.GetPhyAddr(),
                (__ubuf__ float*)gv.GetPhyAddr(),
                count, VL_F, rep, beta_, threshold_);

            qResult_.EnQue(rv);
            qGrad_.FreeTensor(gv);
            qSelf_.FreeTensor(sv);

            // CopyOut (MTE3) — TQue 自动处理 V→MTE3 同步
            auto ro = qResult_.template DeQue<T>();
            CopyOutOne(coord, 0, ro, a_i_seg);
            qResult_.FreeTensor(ro);
        }
    }

    // ============================================================
    // FP16/BF16 Process: TQue<DB=2> + Cast 中间 TBuf
    // ============================================================
    __aicore__ inline void ProcessFP16BF16(int64_t start, int64_t end, int64_t inner_count, int64_t* coord,
                                            int64_t split_axis, int64_t a_i_val, int64_t a_o_val, int64_t a_i_tail_val)
    {
        for (int64_t flat = start; flat < end; flat++) {
            int64_t a_i_seg = GetUBSplitRange(flat % a_o_val, a_o_val, a_i_val, a_i_tail_val);
            int64_t count = a_i_seg * inner_count;
            FlatToEffectiveCoord(flat, td_->max_bro_shape, RANK, split_axis, a_i_val, a_o_val, coord);

            // CopyIn grad (MTE2) — LoadBroadcastInput 按 brcMode 分发
            auto gl = qGrad_.template AllocTensor<T>();
            LoadBroadcastInput(coord, 0, gl, a_i_seg);
            qGrad_.EnQue(gl);

            // CopyIn self (MTE2)
            auto sl = qSelf_.template AllocTensor<T>();
            LoadBroadcastInput(coord, 1, sl, a_i_seg);
            qSelf_.EnQue(sl);

            // DeQue + Cast fp16→fp32 (V)
            auto gv = qGrad_.template DeQue<T>();
            auto sv = qSelf_.template DeQue<T>();

            AscendC::Cast(bufGradFp32_.template Get<float>(), gv,
                          AscendC::RoundMode::CAST_NONE, count);
            AscendC::Cast(bufSelfFp32_.template Get<float>(), sv,
                          AscendC::RoundMode::CAST_NONE, count);
            qGrad_.FreeTensor(gv);
            qSelf_.FreeTensor(sv);

            // VF (V) — Reg API 原样保留
            uint16_t rep = AscendC::CeilDivision(count, VL_F);
            asc_vf_call<SoftplusV2GradVF<float>>(
                (__ubuf__ float*)bufResultFp32_.Get<float>().GetPhyAddr(),
                (__ubuf__ float*)bufSelfFp32_.Get<float>().GetPhyAddr(),
                (__ubuf__ float*)bufGradFp32_.Get<float>().GetPhyAddr(),
                count, VL_F, rep, beta_, threshold_);

            // Cast fp32→fp16 (V) + EnQue
            auto rv = qResult_.template AllocTensor<T>();
            AscendC::Cast(rv, bufResultFp32_.template Get<float>(),
                          AscendC::RoundMode::CAST_RINT, count);
            qResult_.EnQue(rv);

            // CopyOut (MTE3)
            auto ro = qResult_.template DeQue<T>();
            CopyOutOne(coord, 0, ro, a_i_seg);
            qResult_.FreeTensor(ro);
        }
    }

    // ============================================================
    // LoadBroadcastInput — scheme3 四模式分发
    // 参考 broadcast_add_kernel.cpp LoadBroadcastInput 结构
    // ============================================================
    template <typename LocalTensorT>
    __aicore__ inline void LoadBroadcastInput(const int64_t* coord, int inputIdx, LocalTensorT& dst,
                                               int64_t a_i_seg)
    {
        int32_t mode = brcMode_[inputIdx];
        int64_t off = CalcOffset(coord, td_->input_strides[inputIdx], RANK);

        if (mode == kBrcNone) {
            // BRC_NONE: 非广播输入, 普通紧凑搬入
            int64_t len = CalcTransferCount(td_->input_shapes[inputIdx], RANK, td_->split.axis, a_i_seg);
            BrcDemo::DataCopyPadCompact<T>(gmIn_[inputIdx][off], dst, len);
        } else if (mode == kBrcDataCopyPad) {
            // BRC_DATACOPYPAD: 广播轴全在外层, DataCopyPadCompact + GM offset 寻址
            // 广播由 CalcOffset 的 stride=0 寻址实现: 外层广播轴推进时 off 不变 → 取到同一段 GM
            int64_t len = CalcTransferCount(td_->input_shapes[inputIdx], RANK, td_->split.axis, a_i_seg);
            BrcDemo::DataCopyPadCompact<T>(gmIn_[inputIdx][off], dst, len);
        } else if (mode == kBrcNddma) {
            // BRC_NDDMA: NDDMA 多维 DMA 广播 (保持 scheme1 的预计算优化)
            CopyInBrcNddma(coord, inputIdx, dst, a_i_seg);
        } else {
            // BRC_UB: DataCopyPadCompact(紧凑源) + UbBroadcast (UB 内 Broadcast 指令)
            // 用 TQue<VECIN,2> 管理紧凑源: 自动 MTE2→V 同步 + WAR hazard 保护
            AscendC::LocalTensor<T> src = qSrc_.template AllocTensor<T>();
            int64_t srcLen = CalcTransferCount(td_->input_shapes[inputIdx], RANK, td_->split.axis, a_i_seg);
            BrcDemo::DataCopyPadCompact<T>(gmIn_[inputIdx][off], src, srcLen);
            qSrc_.EnQue(src);
            AscendC::LocalTensor<T> srcV = qSrc_.template DeQue<T>();
            // UbBroadcast: 拷贝 RANK-sized 数组到 BROADCAST_MAX_DIMS-sized 供模板 helper 使用
            int64_t outDims[BrcDemo::BROADCAST_MAX_DIMS], inDims[BrcDemo::BROADCAST_MAX_DIMS];
            CopyToBrcMax<RANK>(outDims, td_->max_bro_shape);
            CopyToBrcMax<RANK>(inDims, td_->input_shapes[inputIdx]);
            BrcDemo::UbBroadcast<T>(dst, srcV, outDims, inDims, td_->split.axis, RANK, a_i_seg);
            qSrc_.FreeTensor(srcV);
        }
    }

    // ============================================================
    // CopyInBrcNddma — NDDMA 多维广播搬运 (保持 scheme1 预计算优化)
    // ============================================================
    template <typename LocalTensorT>
    __aicore__ inline void CopyInBrcNddma(const int64_t* coord, int inputIdx, LocalTensorT& dst, int64_t a_i_seg)
    {
        int64_t k = td_->split.axis;
        int64_t off = CalcOffset(coord, td_->input_strides[inputIdx], RANK);
        const int64_t* dstShape = td_->max_bro_shape;

        auto params = nddmaParams_[inputIdx];
        int64_t k_nd = RANK - 1 - k;
        int64_t inner = 1;
        for (int64_t nd = 0; nd < ND; nd++) {
            if (nd == k_nd)
                params.loopInfo.loopSize[nd] = a_i_seg;
            params.loopInfo.loopDstStride[nd] = inner;
            inner *= params.loopInfo.loopSize[nd];
        }

        static constexpr AscendC::NdDmaConfig cfg = {false, AscendC::NdDmaConfig::unsetPad,
                                                      AscendC::NdDmaConfig::unsetPad, false};

        if constexpr (RANK <= kMaxNdDmaDims) {
            AscendC::DataCopy<T, ND, cfg>(dst, gmIn_[inputIdx][off], params);
        } else {
            int64_t elem_base = off;
            for (int64_t oi = 0; oi < nddmaOuterIters_[inputIdx]; oi++) {
                int64_t elem_adj = 0, tmp = oi;
                for (int64_t d = RANK - nddma_dims_ - 1; d >= k; d--) {
                    int64_t sz = (d == k) ? a_i_seg : dstShape[d];
                    elem_adj += (tmp % sz) * td_->input_strides[inputIdx][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<T, ND, cfg>(dst[oi * inner], gmIn_[inputIdx][elem_base + elem_adj], params);
            }
        }
    }

    // ============================================================
    // CopyOutOne — DataCopyPad 低维搬出 (从 LocalTensor)
    // ============================================================
    template <typename LocalTensorT>
    __aicore__ inline void CopyOutOne(const int64_t* coord, int outputIdx, LocalTensorT& src, int64_t a_i_seg)
    {
        int64_t off = CalcOffset(coord, td_->output_strides[outputIdx], RANK);
        int64_t cnt = CalcTransferCount(td_->output_shapes[outputIdx], RANK, td_->split.axis, a_i_seg);
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = cnt * sizeof(T);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        AscendC::DataCopyPad(gmOut_[outputIdx][off], src, extParams);
    }
};
