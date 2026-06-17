/**
 * soft_margin_loss_grad Kernel — SoftMarginLossGradKernel<T, RANK>
 * Broadcast 范式：TBuf + 手动事件同步，禁止 TQue
 *
 * Copy strategy:
 *   NdDma (DataCopy<T,ND,cfg>) for all inputs.
 *   Broadcast on split axis: NdDma copies 1 row, V-pipeline Adds replicates.
 *   Broadcast on outer dims: handled by tile loop (stride=0 in offset calc).
 *
 * Sigmoid: σ(-xy) = 1 / (1 + exp(xy))
 */
#pragma once
#include "kernel_operator.h"
#include "soft_margin_loss_grad_tiling_struct.h"
#include "soft_margin_loss_grad_struct.h"

// ============================================================
// Kernel 侧辅助函数
// ============================================================

__aicore__ inline void GetCoreRange(int64_t core_id, int64_t tiles_main, int64_t cores_tail,
    int64_t& start, int64_t& end)
{
    if (core_id < cores_tail) {
        start = core_id * (tiles_main + 1);
        end = start + tiles_main + 1;
    } else {
        start = cores_tail * (tiles_main + 1) + (core_id - cores_tail) * tiles_main;
        end = start + tiles_main;
    }
}

__aicore__ inline int64_t GetUBSplitRange(
    int64_t a_o_off, int64_t a_o, int64_t a_i, int64_t a_i_tail)
{
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

__aicore__ inline bool FlatToEffectiveCoord(int64_t flat, const int64_t* max_bro_shape,
    int64_t rank, int64_t split_axis, int64_t a_i, int64_t a_o, int64_t* eff_coord)
{
    for (int64_t d = 0; d < rank; d++)
        eff_coord[d] = 0;
    int64_t a_o_off = flat % a_o;
    int64_t outer = flat / a_o;
    for (int64_t d = split_axis - 1; d >= 0; d--) {
        eff_coord[d] = outer % max_bro_shape[d];
        outer /= max_bro_shape[d];
    }
    eff_coord[split_axis] = a_o_off * a_i;
    return true;
}

__aicore__ inline int64_t CalcOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t CalcOutputTransferCount(
    const int64_t* normal_shape, int64_t rank, int64_t split_axis, int64_t a_i_seg)
{
    int64_t split_elems = (normal_shape[split_axis] == 1) ? 1 : a_i_seg;
    int64_t inner_elems = 1;
    for (int64_t d = split_axis + 1; d < rank; d++)
        inner_elems *= normal_shape[d];
    return split_elems * inner_elems;
}

// ============================================================
// Kernel 类
// ============================================================
template <typename T, int64_t RANK>
class SoftMarginLossGradKernel {
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;

    AscendC::TPipe pipe_;
    const SoftMarginLossGradTilingData<RANK>* td_;
    AscendC::GlobalTensor<T> gmIn_[kMaxInputSlots];
    AscendC::GlobalTensor<T> gmOut_[kMaxOutputSlots];
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[kPhysNodes];
    AscendC::MultiCopyParams<T, ND> nddmaParams_[kMaxInputSlots];
    int64_t nddmaOuterIters_[kMaxInputSlots];
    int64_t nddma_dims_;
    // Split-axis broadcast flag
    bool splitAxisBrc_[kMaxInputSlots];
    int64_t inner_count_;

public:
    __aicore__ inline void Init(GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
                                const SoftMarginLossGradTilingData<RANK>* td);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInBrc(
        const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg);
    __aicore__ inline void CopyOutOne(
        const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg);
};

// ============================================================
// Init
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void SoftMarginLossGradKernel<T, RANK>::Init(
    GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
    const SoftMarginLossGradTilingData<RANK>* td)
{
    td_ = td;
    for (int i = 0; i < kMaxInputSlots; i++)
        gmIn_[i].SetGlobalBuffer((__gm__ T*)inputs[i]);
    for (int i = 0; i < kMaxOutputSlots; i++)
        gmOut_[i].SetGlobalBuffer((__gm__ T*)outputs[i]);
    for (int i = 0; i < kPhysNodes; i++)
        pipe_.InitBuffer(buf_[i], td_->per_buf_bytes);

    const int64_t* dstShape = td_->max_bro_shape;
    int64_t k = td_->split.axis;
    nddma_dims_ = (RANK - k <= ND) ? (RANK - k) : ND;

    inner_count_ = 1;
    for (int64_t d = k + 1; d < RANK; d++)
        inner_count_ *= dstShape[d];

    for (int inp = 0; inp < kMaxInputSlots; inp++) {
        // Detect split-axis broadcast (unused for now, kept for future)
        splitAxisBrc_[inp] = (td_->input_strides[inp][k] == 0 && dstShape[k] > 1);

        int64_t inner = 1;
        int64_t nd = 0;
        for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {
            nddmaParams_[inp].loopInfo.loopSize[nd]      = (d == k) ? 0 : dstShape[d];
            nddmaParams_[inp].loopInfo.loopSrcStride[nd] = td_->input_strides[inp][d];
            nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
            nddmaParams_[inp].loopInfo.loopLpSize[nd]     = 0;
            nddmaParams_[inp].loopInfo.loopRpSize[nd]     = 0;
            inner *= (d == k) ? td_->split.a_i : dstShape[d];
            nd++;
        }
        for (; nd < ND; nd++) {
            nddmaParams_[inp].loopInfo.loopSize[nd]      = 1;
            nddmaParams_[inp].loopInfo.loopSrcStride[nd] = 0;
            nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
            nddmaParams_[inp].loopInfo.loopLpSize[nd]     = 0;
            nddmaParams_[inp].loopInfo.loopRpSize[nd]     = 0;
        }
        nddmaOuterIters_[inp] = 1;
        for (int64_t d = k; d < RANK - nddma_dims_; d++)
            nddmaOuterIters_[inp] *= (d == k) ? td_->split.a_i : dstShape[d];
    }
}

// ============================================================
// Process
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void SoftMarginLossGradKernel<T, RANK>::Process()
{
    int32_t evMTE2toV    = static_cast<int32_t>(
        GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
    int32_t evVtoMTE2    = static_cast<int32_t>(
        GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
    int32_t evVtoMTE3    = static_cast<int32_t>(
        GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
    int32_t evMTE3toMTE2 = static_cast<int32_t>(
        GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));

    int64_t start, end;
    GetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tiles_main,
                 td_->multicore.cores_tail, start, end);

    constexpr int UB0 = 0, UB1 = 1, UB2 = 2, UB3 = 3;
    constexpr int IN_GRAD = 0, IN_X = 1, IN_Y = 2;
    constexpr int OUT0 = 0;

    static constexpr bool NEED_CAST = !std::is_same_v<T, float>;

    int64_t inner_count = inner_count_;
    float cof = td_->cof;

    static_assert(RANK <= 8, "RANK exceeds coord array size");
    int64_t coord[8] = {};
    for (int64_t flat = start; flat < end; flat++) {
        int64_t a_i_seg = GetUBSplitRange(flat % td_->split.a_o, td_->split.a_o,
                                          td_->split.a_i, td_->split.a_i_tail);
        int64_t count = a_i_seg * inner_count;
        FlatToEffectiveCoord(flat, td_->max_bro_shape, RANK,
                             td_->split.axis, td_->split.a_i, td_->split.a_o, coord);

        if (flat != start) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);

        if constexpr (!NEED_CAST) {
            // ─── FP32 路径 ───
            CopyInBrc(coord, IN_X, UB0, a_i_seg);
            CopyInBrc(coord, IN_Y, UB1, a_i_seg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // Replicate split-axis broadcast inputs (V pipeline, after MTE2_V sync)
            if (td_->input_strides[IN_X][td_->split.axis] == 0)
                AscendC::Duplicate<float>(buf_[UB0].template Get<float>(),
                    buf_[UB0].template Get<float>()[0], count);
            if (td_->input_strides[IN_Y][td_->split.axis] == 0)
                AscendC::Duplicate<float>(buf_[UB1].template Get<float>(),
                    buf_[UB1].template Get<float>()[0], count);

            // xy = x * y → UB2
            AscendC::Mul(buf_[UB2].template Get<float>(), buf_[UB0].template Get<float>(),
                         buf_[UB1].template Get<float>(), count);
            // Saturate xy into [-88, 88] so Exp never overflows to +inf (target-aligned).
            // exp(88)≈1.6e38 (≈fp32 max), exp(-88)≈0; sigmoid 1/(1+exp) stays finite.
            AscendC::Mins(buf_[UB2].template Get<float>(), buf_[UB2].template Get<float>(),
                          float(88.0), count);
            AscendC::Maxs(buf_[UB2].template Get<float>(), buf_[UB2].template Get<float>(),
                          float(-88.0), count);
            // exp_xy = exp(xy) → UB3
            AscendC::Exp(buf_[UB3].template Get<float>(), buf_[UB2].template Get<float>(), count);
            // denom = 1 + exp(xy) → UB2
            AscendC::Adds(buf_[UB2].template Get<float>(), buf_[UB3].template Get<float>(),
                          float(1.0), count);
            // sigmoid = 1.0 / denom → UB3
            AscendC::Duplicate<float>(buf_[UB3].template Get<float>(), float(1.0), count);
            AscendC::Div(buf_[UB3].template Get<float>(), buf_[UB3].template Get<float>(),
                         buf_[UB2].template Get<float>(), count);
            // neg_y = -y → UB0
            AscendC::Muls(buf_[UB0].template Get<float>(), buf_[UB1].template Get<float>(),
                          float(-1.0), count);
            // result = sigmoid * (-y) → UB2
            AscendC::Mul(buf_[UB2].template Get<float>(), buf_[UB3].template Get<float>(),
                         buf_[UB0].template Get<float>(), count);
            // result *= cof → UB2
            AscendC::Muls(buf_[UB2].template Get<float>(), buf_[UB2].template Get<float>(),
                          cof, count);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

            CopyInBrc(coord, IN_GRAD, UB0, a_i_seg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // Replicate broadcast grad (V pipeline, after MTE2_V sync)
            if (td_->input_strides[IN_GRAD][td_->split.axis] == 0)
                AscendC::Duplicate<float>(buf_[UB0].template Get<float>(),
                    buf_[UB0].template Get<float>()[0], count);

            // final = result * grad_out → UB2
            AscendC::Mul(buf_[UB2].template Get<float>(), buf_[UB2].template Get<float>(),
                         buf_[UB0].template Get<float>(), count);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);

            CopyOutOne(coord, OUT0, UB2, a_i_seg);
        } else {
            // ─── FP16/BF16 路径 ───
            CopyInBrc(coord, IN_X, UB0, a_i_seg);
            CopyInBrc(coord, IN_Y, UB1, a_i_seg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // Replicate split-axis broadcast inputs (V pipeline, after MTE2_V sync)
            if (td_->input_strides[IN_X][td_->split.axis] == 0)
                AscendC::Duplicate<T>(buf_[UB0].template Get<T>(),
                    buf_[UB0].template Get<T>()[0], count);
            if (td_->input_strides[IN_Y][td_->split.axis] == 0)
                AscendC::Duplicate<T>(buf_[UB1].template Get<T>(),
                    buf_[UB1].template Get<T>()[0], count);

            // Cast to float: x_f→UB2, y_f→UB3
            AscendC::Cast(buf_[UB2].template Get<float>(), buf_[UB0].template Get<T>(),
                         AscendC::RoundMode::CAST_NONE, count);
            AscendC::Cast(buf_[UB3].template Get<float>(), buf_[UB1].template Get<T>(),
                         AscendC::RoundMode::CAST_NONE, count);

            // xy = x * y → UB0(float)
            AscendC::Mul(buf_[UB0].template Get<float>(), buf_[UB2].template Get<float>(),
                         buf_[UB3].template Get<float>(), count);
            // Saturate xy into [-88, 88] so Exp never overflows to +inf (target-aligned).
            // exp(88)≈1.6e38 (≈fp32 max), exp(-88)≈0; sigmoid 1/(1+exp) stays finite.
            AscendC::Mins(buf_[UB0].template Get<float>(), buf_[UB0].template Get<float>(),
                          float(88.0), count);
            AscendC::Maxs(buf_[UB0].template Get<float>(), buf_[UB0].template Get<float>(),
                          float(-88.0), count);
            // exp_xy = exp(xy) → UB0 in-place
            AscendC::Exp(buf_[UB0].template Get<float>(), buf_[UB0].template Get<float>(), count);
            // denom = 1 + exp(xy) → UB2
            AscendC::Adds(buf_[UB2].template Get<float>(), buf_[UB0].template Get<float>(),
                          float(1.0), count);
            // sigmoid = 1.0 / denom → UB0
            AscendC::Duplicate<float>(buf_[UB0].template Get<float>(), float(1.0), count);
            AscendC::Div(buf_[UB0].template Get<float>(), buf_[UB0].template Get<float>(),
                         buf_[UB2].template Get<float>(), count);
            // Re-cast y(T)→float → UB3
            AscendC::Cast(buf_[UB3].template Get<float>(), buf_[UB1].template Get<T>(),
                         AscendC::RoundMode::CAST_NONE, count);
            // neg_y = -y → UB3
            AscendC::Muls(buf_[UB3].template Get<float>(), buf_[UB3].template Get<float>(),
                          float(-1.0), count);
            // result = sigmoid * (-y) → UB2
            AscendC::Mul(buf_[UB2].template Get<float>(), buf_[UB0].template Get<float>(),
                         buf_[UB3].template Get<float>(), count);
            // result *= cof → UB2
            AscendC::Muls(buf_[UB2].template Get<float>(), buf_[UB2].template Get<float>(),
                          cof, count);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

            CopyInBrc(coord, IN_GRAD, UB0, a_i_seg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // Replicate broadcast grad (V pipeline, after MTE2_V sync)
            if (td_->input_strides[IN_GRAD][td_->split.axis] == 0)
                AscendC::Duplicate<T>(buf_[UB0].template Get<T>(),
                    buf_[UB0].template Get<T>()[0], count);

            // Cast grad(T)→float → UB3
            AscendC::Cast(buf_[UB3].template Get<float>(), buf_[UB0].template Get<T>(),
                         AscendC::RoundMode::CAST_NONE, count);
            // final = result * grad → UB2
            AscendC::Mul(buf_[UB2].template Get<float>(), buf_[UB2].template Get<float>(),
                         buf_[UB3].template Get<float>(), count);
            // Cast float→T → UB0
            AscendC::Cast(buf_[UB0].template Get<T>(), buf_[UB2].template Get<float>(),
                         AscendC::RoundMode::CAST_RINT, count);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);

            CopyOutOne(coord, OUT0, UB0, a_i_seg);
        }

        if (flat != end - 1)
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
    }
}

// ============================================================
// CopyInBrc — NdDma GM→UB copy
// For split-axis broadcast: copies 1 row (inner_count elements)
// For normal: copies a_i_seg rows
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void SoftMarginLossGradKernel<T, RANK>::CopyInBrc(
    const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg)
{
    int64_t k = td_->split.axis;
    int64_t off = CalcOffset(coord, td_->input_strides[inputIdx], RANK);

    // Split axis is always the innermost dim (inner_count==1, see FindSplitAxis),
    // so a tile is a_i_seg contiguous elements along the split axis. When the
    // input is broadcast on that axis (stride==0), copy a single element; the
    // Process() V-pipeline Duplicate replicates it to fill the tile.
    bool splitAxisBroadcast = (td_->input_strides[inputIdx][k] == 0);
    int64_t cnt = splitAxisBroadcast ? 1 : a_i_seg;

    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen   = static_cast<uint32_t>(cnt * sizeof(T));
    extParams.srcStride  = 0;
    extParams.dstStride  = 0;
    AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    AscendC::DataCopyPad(buf_[slot].template Get<T>(), gmIn_[inputIdx][off], extParams, padParams);

    // Note: split-axis broadcast replication is handled in Process()
    // after MTE2_V sync (Duplicate is a V-pipeline operation).
}

// ============================================================
// CopyOutOne
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void SoftMarginLossGradKernel<T, RANK>::CopyOutOne(
    const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg)
{
    int64_t off = CalcOffset(coord, td_->output_strides[outputIdx], RANK);
    int64_t cnt = CalcOutputTransferCount(td_->output_shapes[outputIdx], RANK,
                                          td_->split.axis, a_i_seg);
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen   = cnt * sizeof(T);
    extParams.srcStride  = 0;
    extParams.dstStride  = 0;
    AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[slot].template Get<T>(), extParams);
}
