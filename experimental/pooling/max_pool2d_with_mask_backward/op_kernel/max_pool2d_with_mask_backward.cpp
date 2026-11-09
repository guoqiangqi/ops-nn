/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
#if __CCE_AICORE__ < 220
#include "max_pool2d_with_mask_backward_m200.h"
#include "max_pool2d_with_mask_backward_m200_general.h"
#include "max_pool2d_with_mask_backward_m200_periodic.h"
#include "max_pool2d_with_mask_backward_m200_global_rank.h"
#include "max_pool2d_with_mask_backward_m200_six_rank.h"
#include "max_pool2d_with_mask_backward_m200_global_scatter.h"
#include "max_pool2d_with_mask_backward_m200_aligned_windows.h"
#include "max_pool2d_with_mask_backward_m200_ordered_scatter.h"
#include "max_pool2d_with_mask_backward_m200_compressed_scatter.h"
#include "max_pool2d_with_mask_backward_m200_plane_groups.h"
#endif
#if __CCE_AICORE__ >= 220
#include "max_pool2d_with_mask_backward_vector.h"
#include "max_pool2d_with_mask_backward_channels.h"
#include "max_pool2d_with_mask_backward_channel_tiles.h"
#include "max_pool2d_with_mask_backward_non_overlap.h"
#else
#include "max_pool2d_with_mask_backward_m200_non_overlap.h"
#endif
using namespace AscendC;
namespace {
constexpr int64_t TILE = 2048;
constexpr int64_t CHUNK = 1024;
template<class T> class Backward {
public:
    __aicore__ inline void Run(GM_ADDR gradOutput, GM_ADDR indices, GM_ADDR gradInput,
        const MaxPool2dWithMaskBackwardTilingData& data)
    {
        t = data;
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradOutput));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradInput));
        idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        pipe.InitBuffer(accBuf, TILE * sizeof(float));
        pipe.InitBuffer(outBuf, TILE * sizeof(T));
        pipe.InitBuffer(goBuf, (CHUNK + 32) * sizeof(T));
        pipe.InitBuffer(floatBuf, (CHUNK + 32) * sizeof(float));
        pipe.InitBuffer(idxBuf, (CHUNK + 32) * sizeof(int32_t));
        auto acc = accBuf.Get<float>();
        const int64_t total = t.planes * t.inputSpatial;
        const int64_t tasks = (total + t.tileElements - 1) / t.tileElements;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t start = task * t.tileElements;
            const int64_t size = Min(t.tileElements, total - start);
            Duplicate(acc, 0.0f, TILE);
            Sync<HardEvent::V_S>();
            // Global aligned tiles can straddle channels; no two cores share an output cache line.
            for (int64_t begin = start; begin < start + size;) {
                const int64_t plane = begin / t.inputSpatial;
                const int64_t lo = begin % t.inputSpatial;
                const int64_t hi = Min(t.inputSpatial, start + size - plane * t.inputSpatial);
                const int64_t row0 = lo / t.inputWidth;
                const int64_t row1 = (hi - 1) / t.inputWidth;
                const int64_t numer = row0 + t.padH - t.kernelH;
                const int64_t oh0 = numer < 0 ? 0 : numer / t.strideH + 1;
                const int64_t oh1 = Min(t.outputHeight, (row1 + t.padH) / t.strideH + 1);
                const int64_t end = plane * t.outputSpatial + oh1 * t.outputWidth;
                for (int64_t q = plane * t.outputSpatial + oh0 * t.outputWidth; q < end; q += CHUNK) {
                    const int64_t count = Min(CHUNK, end - q);
                    auto g = goBuf.Get<T>();
                    auto f = floatBuf.Get<float>();
                    auto index = idxBuf.Get<int32_t>();
                    const int64_t gShift = Load(g, go, q, count, t.planes * t.outputSpatial);
                    const int64_t iShift = Load(index, idx, q, count, t.planes * t.outputSpatial);
                    if constexpr (sizeof(T) == 2) {
                        Sync<HardEvent::MTE2_V>();
                        Sync<HardEvent::S_V>();
                        Cast(f, g, RoundMode::CAST_NONE, (count + gShift + 7) / 8 * 8);
                        Sync<HardEvent::V_S>();
                    } else {
                        Sync<HardEvent::MTE2_S>();
                        f = g.template ReinterpretCast<float>();
                    }
                    // Each output location receives additions in ascending flattened q order.
                    for (int64_t j = 0; j < count; ++j) {
                        const int64_t dest = index.GetValue(j + iShift);
                        if (dest >= lo && dest < hi) {
                            const int64_t offset = plane * t.inputSpatial + dest - start;
                            acc.SetValue(offset, acc.GetValue(offset) + f.GetValue(j + gShift));
                        }
                    }
                    Sync<HardEvent::S_MTE2>();
                }
                begin = plane * t.inputSpatial + hi;
            }
            auto output = outBuf.Get<T>();
            if constexpr (sizeof(T) == 2) {
                Sync<HardEvent::S_V>();
#if __CCE_AICORE__ < 220
                // M200 supports CAST_NONE (round to nearest even), not CAST_RINT, for float -> half.
                Cast(output, acc, RoundMode::CAST_NONE, TILE);
#else
                Cast(output, acc, RoundMode::CAST_RINT, TILE);
#endif
                Sync<HardEvent::V_MTE3>();
            } else {
                output = acc.template ReinterpretCast<T>();
                Sync<HardEvent::S_MTE3>();
            }
#if __CCE_AICORE__ >= 220
            DataCopyExtParams cp{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
            DataCopyPad(gi[start], output, cp);
#else
            const int64_t aligned = size / (32 / sizeof(T)) * (32 / sizeof(T));
            if (aligned) DataCopy(gi[start], output, aligned);
            Sync<HardEvent::MTE3_S>();
            if constexpr (sizeof(T) == 2) Sync<HardEvent::V_S>();
            for (int64_t j = aligned; j < size; ++j) gi.SetValue(start + j, output.GetValue(j));
#endif
            Sync<HardEvent::MTE3_V>();
            Sync<HardEvent::MTE3_S>();
        }
    }
private:
    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    template<HardEvent E> __aicore__ inline void Sync()
    {
        auto id = static_cast<event_t>(pipe.FetchEventID(E));
        SetFlag<E>(id); WaitFlag<E>(id);
    }
    template<class U> __aicore__ inline int64_t Load(LocalTensor<U> local, GlobalTensor<U> global,
        int64_t offset, int64_t count, int64_t total)
    {
        constexpr int64_t align = 32 / sizeof(U);
        const int64_t base = offset / align * align;
        const int64_t shift = offset - base;
        int64_t n = (shift + count + align - 1) / align * align;
        if (base + n > total) n = (total - base) / align * align;
        if (n) DataCopy(local, global[base], n);
        Sync<HardEvent::MTE2_S>();
        for (int64_t j = n; j < shift + count; ++j) local.SetValue(j, global.GetValue(base + j));
        return shift;
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> accBuf, outBuf, goBuf, floatBuf, idxBuf;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> idx;
    MaxPool2dWithMaskBackwardTilingData t;
};
}
extern "C" __global__ __aicore__ void max_pool2d_with_mask_backward(
    GM_ADDR gradOutput, GM_ADDR self, GM_ADDR indices, GM_ADDR gradInput, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MaxPool2dWithMaskBackwardTilingData);
    GET_TILING_DATA_WITH_STRUCT(MaxPool2dWithMaskBackwardTilingData, data, tiling);
#if __CCE_AICORE__ >= 220
    if (TILING_KEY_IS(1)) {
        MaxPoolBackwardVector<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
    if (TILING_KEY_IS(7)) {
        if constexpr (sizeof(DTYPE_GRADOUTPUT) == 2) {
            MaxPoolBackwardVector<DTYPE_GRADOUTPUT, true, 4096> op;
            op.Run(gradOutput, indices, gradInput, data);
        }
    }
    if (TILING_KEY_IS(3)) {
        MaxPoolBackwardChannels<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
    if (TILING_KEY_IS(2)) {
        MaxPoolBackwardVector<DTYPE_GRADOUTPUT, false> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
    if (TILING_KEY_IS(4)) {
        MaxPoolBackwardChannelTiles<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
    if (TILING_KEY_IS(5)) {
        MaxPoolBackwardNonOverlap<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
    if (TILING_KEY_IS(6)) {
        MaxPoolBackwardNonOverlap<DTYPE_GRADOUTPUT, true> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
#else
    if (TILING_KEY_IS(23)) {
        if constexpr (sizeof(DTYPE_GRADOUTPUT) == 4) {
            MaxPoolBackwardM200CompressedScatter<DTYPE_GRADOUTPUT> op;
            op.Run(gradOutput, indices, gradInput, data);
        }
    }
    if (TILING_KEY_IS(8)) {
        MaxPoolBackwardM200NonOverlap<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
#endif
#if __CCE_AICORE__ < 220
    if (TILING_KEY_IS(24)) {
        MaxPoolBackwardM200AlignedWindows op;
        op.Run(gradOutput, indices, gradInput, data);
        return;
    }
    if (TILING_KEY_IS(11)) {
        MaxPoolBackwardM200General<DTYPE_GRADOUTPUT, true> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
    if (TILING_KEY_IS(10)) {
        MaxPoolBackwardM200General<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
    if (TILING_KEY_IS(12)) {
        MaxPoolBackwardM200Periodic<DTYPE_GRADOUTPUT> kernel;
        kernel.Run(gradOutput, indices, gradInput, data);
        return;
    }

    if (TILING_KEY_IS(21)) {
        MaxPoolBackwardM200GlobalScatter<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
        return;
    }
    if (TILING_KEY_IS(19)) {
        MaxPoolBackwardM200SixRank<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
        return;
    }
    if (TILING_KEY_IS(16)) {
        MaxPoolBackwardM200GlobalRank<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }

    if (TILING_KEY_IS(15)) {
        MaxPoolBackwardM200PlaneGroups<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
    if (TILING_KEY_IS(14)) {
        MaxPoolBackwardM200OrderedScatter<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
    if (TILING_KEY_IS(9)) {
        MaxPoolBackwardM200<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
#endif
    if (TILING_KEY_IS(0)) {
        Backward<DTYPE_GRADOUTPUT> op;
        op.Run(gradOutput, indices, gradInput, data);
    }
}
