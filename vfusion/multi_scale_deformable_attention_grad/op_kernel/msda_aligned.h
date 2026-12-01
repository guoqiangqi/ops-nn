/**
 * Copyright (c) 2026 ops-nn contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

// 每块处理一个查询头。半精度特征只搬运实际命中的邻点，系数、通道归约及原子加使用 FP32。
template <bool Backward, uint32_t C, uint32_t K, typename Feature>
class AlignedMsda {
    static constexpr uint32_t N = K * C;
    TBuf<TPosition::VECCALC> work, halfStorage;
    enum Offset : uint32_t {
        Pixels = 0,
        Temporary = 4 * N,
        Factors = Temporary + 2 * N + C,
        Broadcast = Factors + 7 * K,
        Shape = Broadcast + 7 * 8 * K,
        Reductions = Shape + 2 * K,
        Addresses = Reductions + 3 * K,
        StorageSize = Addresses + K
    };
    __aicore__ inline LocalTensor<float> At(Offset offset) { return work.Get<float>()[offset]; }
    GlobalTensor<Feature> value, upstream, result, lowWeight;
    GlobalTensor<float> geometry, weight, gv, gl, gw, upstreamFloat;
    uint32_t storeTypes;
    int64_t partitionOffset;
    bool ordered;
    uint32_t width[K], count, stride, total;

    __aicore__ inline void Read(const LocalTensor<float>& dst, const GlobalTensor<float>& src)
    {
        DataCopyPad(dst, src, {1, count * 4, 0, 0, 0}, {true, 0, uint8_t((8 - count % 8) % 8), 0.f});
    }

    template <bool Store>
    __aicore__ inline void Neighbors()
    {
        auto codes = At(Addresses).template ReinterpretCast<int32_t>();
        auto raw = halfStorage.template Get<Feature>();
        auto pixel = At(Pixels);
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t code = codes.GetValue(i);
            const uint32_t mask = code & 15;
            const int64_t base = code & ~15;
            const uint64_t row = uint64_t(width[i]) * stride;
            constexpr uint16_t blocks = Store ? C / 8 : C * sizeof(Feature) / 32;
            const uint64_t pitch = row / (Store ? 8 : 32 / sizeof(Feature));
            if (mask == 15 && pitch - blocks <= UINT16_MAX) {
                DataCopyParams dma{2, blocks, 0, 0};
                if constexpr (Store) {
                    dma.srcStride = (2 * K - 1) * blocks;
                    dma.dstStride = uint16_t(pitch - blocks);
                    DataCopy(gv[base], pixel[i * C], dma);
                    DataCopy(gv[base + stride], pixel[N + i * C], dma);
                } else {
                    dma.srcStride = uint16_t(pitch - blocks);
                    dma.dstStride = (2 * K - 1) * blocks;
                    DataCopy(raw[i * C], value[base], dma);
                    DataCopy(raw[N + i * C], value[base + stride], dma);
                }
            } else {
                for (uint32_t k = 0; k < 4; ++k) {
                    if (mask & (1U << k)) {
                        const int64_t at = base + (k / 2) * int64_t(row) + (k % 2) * stride;
                        if constexpr (Store)
                            DataCopy(gv[at], pixel[k * N + i * C], C);
                        else
                            DataCopy(raw[k * N + i * C], value[at], C);
                    }
                }
            }
        }
    }

    __aicore__ inline void AccumulateOrdered()
    {
        auto codes = At(Addresses).template ReinterpretCast<int32_t>();
        auto pixel = At(Pixels);
        SetAtomicAdd<float>();
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t code = codes.GetValue(i);
            const int64_t base = code & ~15;
            for (uint32_t k = 0; k < 4; ++k) {
                if (!(code & (1U << k)))
                    continue;
                const int64_t off = base + int64_t(k / 2) * width[i] * stride + (k % 2) * stride;
                DataCopy(gv[partitionOffset + off], pixel[k * N + i * C], C);
                PipeBarrier<PIPE_MTE3>();
            }
        }
        SetAtomicNone();
    }

    template <typename Out>
    __aicore__ inline void StoreLow(GM_ADDR dst, uint32_t offset, LocalTensor<float> src, uint32_t n)
    {
        GlobalTensor<Out> gm;
        gm.SetGlobalBuffer((__gm__ Out*)dst);
        auto converted = halfStorage.template Get<Out>();
        PipeBarrier<PIPE_V>();
        Cast(converted, src, RoundMode::CAST_RINT, n);
        SyncMsdaPipe<HardEvent::V_MTE3>();
        DataCopyPad(gm[offset], converted, {1, n * uint32_t(sizeof(Out)), 0, 0, 0});
    }

    __aicore__ inline void StoreGradient(const GlobalTensor<float>& asFloat, uint32_t offset, LocalTensor<float> src,
                                         uint32_t n, uint32_t type)
    {
        if (type == 1)
            StoreLow<half>((GM_ADDR)asFloat.GetPhyAddr(), offset, src, n);
        else if (type == 2)
            StoreLow<bfloat16_t>((GM_ADDR)asFloat.GetPhyAddr(), offset, src, n);
        else
            DataCopyPad(asFloat[offset], src, {1, n * uint32_t(sizeof(float)), 0, 0, 0});
    }

    __aicore__ inline void Scale(LocalTensor<float> dst, LocalTensor<float> src, uint32_t k)
    {
        Mul(dst, src, At(Broadcast)[k * K * 8], C, K, {1, 1, 0, C / 8, C / 8, 1});
    }

    __aicore__ inline void Interpolate(uint32_t head, bool fp32Grad)
    {
        auto raw = halfStorage.template Get<Feature>();
        auto pixel = At(Pixels), tmp = At(Temporary), reductions = At(Reductions), shape = At(Shape);
        // 四个邻点先作双线性插值。反向保留原像素以求采样坐标的梯度。
        for (uint32_t k = 0; k < 4; ++k) {
            Scale(k == 0 ? tmp : tmp[N], pixel[k * N], k);
            PipeBarrier<PIPE_V>();
            if (k != 0) {
                Add(tmp, tmp, tmp[N], N);
                PipeBarrier<PIPE_V>();
            }
        }
        if constexpr (Backward) {
            if constexpr (sizeof(Feature) == 2) {
                if (!fp32Grad)
                    Cast(tmp[2 * N], raw[4 * N], RoundMode::CAST_NONE, C);
            }
            PipeBarrier<PIPE_V>();
            Copy(tmp[N], tmp[2 * N], C, K, {1, 1, C / 8, 0});
            PipeBarrier<PIPE_V>();
            Mul(tmp, tmp, tmp[N], N);
            PipeBarrier<PIPE_V>();
            Scale(tmp[N], tmp[N], 6);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(reductions, tmp, C, K, 1, 1, C / 8);
            // 共享混合差分，分别计算 x/y 导数。
            Sub(pixel[N], pixel[N], pixel, N);
            Sub(pixel[3 * N], pixel[3 * N], pixel[2 * N], N);
            PipeBarrier<PIPE_V>();
            Sub(pixel[2 * N], pixel[2 * N], pixel, N);
            Sub(pixel[3 * N], pixel[3 * N], pixel[N], N);
            PipeBarrier<PIPE_V>();
            for (uint32_t axis = 0; axis < 2; ++axis) {
                Scale(tmp, pixel[3 * N], 5 - axis);
                PipeBarrier<PIPE_V>();
                Add(tmp, tmp, pixel[(axis + 1) * N], N);
                PipeBarrier<PIPE_V>();
                Mul(tmp, tmp, tmp[N], N);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(reductions[K + axis], tmp, C, K, 2, 1, C / 8);
                PipeBarrier<PIPE_V>();
            }
            Mul(reductions[K], reductions[K], shape, 2 * K);
            for (uint32_t k = 0; k < 4; ++k)
                Scale(pixel[k * N], tmp[N], k);
            const uint32_t weightType = storeTypes >> 2, locationType = storeTypes & 3;
            if (weightType == 0)
                SyncMsdaPipe<HardEvent::V_MTE3>();
            StoreGradient(gw, head * count, reductions, count, weightType);
            // 只有两个低精度输出共用转换缓冲区，第二次 Cast 才需等待第一次写回。
            if (weightType != 0 && locationType != 0)
                SyncMsdaPipe<HardEvent::MTE3_V>();
            StoreGradient(gl, 2 * head * count, reductions[K], 2 * count, locationType);
            if (ordered) {
                AccumulateOrdered();
            } else {
                SetAtomicAdd<float>();
                Neighbors<true>();
                SetAtomicNone();
            }
        } else {
            Scale(tmp, tmp, 6);
            PipeBarrier<PIPE_V>();
            for (uint32_t step = K / 2; step != 0; step /= 2) {
                Add(tmp, tmp, tmp[step * C], step * C);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (sizeof(Feature) == sizeof(float)) {
                SyncMsdaPipe<HardEvent::V_MTE3>();
                DataCopy(result[head * C], tmp, C);
            } else {
                Cast(raw, tmp, RoundMode::CAST_RINT, C);
                SyncMsdaPipe<HardEvent::V_MTE3>();
                DataCopy(result[head * C], raw, C);
            }
        }
    }
    __aicore__ inline void Query(uint32_t head, bool lowGeometry, bool fp32Grad)
    {
        auto raw = halfStorage.template Get<Feature>();
        auto pixel = At(Pixels), coeff = At(Factors), broadcast = At(Broadcast);
        Duplicate(raw.template ReinterpretCast<uint16_t>(), uint16_t(0), 4 * N * sizeof(Feature) / sizeof(uint16_t));
        SyncMsdaPipe<HardEvent::S_MTE2>();
        SyncMsdaPipe<HardEvent::V_MTE2>();
        Read(At(Addresses), geometry[head * count]);
        Read(coeff[4 * K], geometry[total + head * count]);
        Read(coeff[5 * K], geometry[2 * total + head * count]);
        if constexpr (sizeof(Feature) == sizeof(float)) {
            Read(coeff[6 * K], weight[head * count]);
        } else if (lowGeometry) {
            auto src = raw[4 * N + C];
            DataCopyPad(src, lowWeight[head * count], {1, count * 2, 0, 0, 0}, {false, 0, 0, Feature(0)});
            SyncMsdaPipe<HardEvent::MTE2_V>();
            Cast(coeff[6 * K], src, RoundMode::CAST_NONE, count);
        } else {
            Read(coeff[6 * K], weight[head * count]);
        }
        if constexpr (Backward) {
            if (fp32Grad)
                DataCopy(At(Temporary)[2 * N], upstreamFloat[head * C], C);
            else
                DataCopy(raw[4 * N], upstream[head * C], C);
        }
        SyncMsdaPipe<HardEvent::MTE2_S>();
        SyncMsdaPipe<HardEvent::MTE2_V>();
        Neighbors<false>();
        Muls(coeff, coeff[4 * K], -1.f, 2 * K);
        PipeBarrier<PIPE_V>();
        Adds(coeff, coeff, 1.f, 2 * K);
        PipeBarrier<PIPE_V>();
        Mul(coeff[2 * K], coeff, coeff[5 * K], K);
        Mul(coeff[3 * K], coeff[4 * K], coeff[5 * K], K);
        PipeBarrier<PIPE_V>();
        Mul(coeff, coeff, coeff[K], K);
        PipeBarrier<PIPE_V>();
        Mul(coeff[K], coeff[K], coeff[4 * K], K);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, coeff, 7 * K / 8, {1, 8});
        SyncMsdaPipe<HardEvent::MTE2_V>();
        if constexpr (sizeof(Feature) == sizeof(float))
            DataCopy(pixel, raw, 4 * N);
        else
            Cast(pixel, raw, RoundMode::CAST_NONE, 4 * N);
        PipeBarrier<PIPE_V>();
        Interpolate(head, fp32Grad);
        SyncMsdaPipe<HardEvent::MTE3_V>();
    }

public:
    __aicore__ inline void Run(TPipe& pipe, MsdaDimensions d, GM_ADDR v, GM_ADDR sizes, GM_ADDR geo, GM_ADDR weights,
                               GM_ADDR dy, GM_ADDR out, GM_ADDR locGrad, GM_ADDR weightGrad, bool wide,
                               bool lowGeometry, bool fp32Grad, uint32_t orderedParts, uint32_t outputTypes)
    {
        ordered = orderedParts != 0;
        storeTypes = outputTypes;
        count = d.levels * d.points;
        stride = d.heads * C;
        const uint32_t heads = d.batch * d.queries * d.heads;
        total = heads * count;
        pipe.InitBuffer(work, StorageSize * sizeof(float));
        pipe.InitBuffer(halfStorage, (4 * N + C + K + 16) * sizeof(Feature));
        auto coeff = At(Factors), shape = At(Shape);
        // 未搬入的尾点一直保持零权重。
        Duplicate(coeff[4 * K], 0.f, 3 * K);
        SyncMsdaPipe<HardEvent::V_MTE2>();
        value.SetGlobalBuffer((__gm__ Feature*)v);
        lowWeight.SetGlobalBuffer((__gm__ Feature*)weights);
        weight.SetGlobalBuffer((__gm__ float*)weights);
        geometry.SetGlobalBuffer((__gm__ float*)geo);
        if constexpr (Backward) {
            upstreamFloat.SetGlobalBuffer((__gm__ float*)dy);
            upstream.SetGlobalBuffer((__gm__ Feature*)dy);
            gv.SetGlobalBuffer((__gm__ float*)out);
            gl.SetGlobalBuffer((__gm__ float*)locGrad);
            gw.SetGlobalBuffer((__gm__ float*)weightGrad);
        } else {
            result.SetGlobalBuffer((__gm__ Feature*)out);
        }
        for (uint32_t i = 0; i < K; ++i) {
            const uint32_t level = i < count ? i / d.points : 0;
            width[i] = ReadIndex(sizes, 2 * level + 1, wide);
            shape.SetValue(2 * i, float(int64_t(width[i])));
            shape.SetValue(2 * i + 1, float(ReadIndex(sizes, 2 * level, wide)));
        }
        SyncMsdaPipe<HardEvent::S_V>();
        if (Backward && orderedParts) {
            // 一个核依次处理同一批次、头、分区内的查询，特征梯度在分区之间无共享写。
            const uint32_t tasks = d.batch * d.heads * orderedParts;
            const int64_t elements = d.batch * d.keys * stride;
            for (uint32_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
                const uint32_t part = task % orderedParts, bh = task / orderedParts;
                const uint32_t begin = d.queries * part / orderedParts;
                const uint32_t end = d.queries * (part + 1) / orderedParts;
                partitionOffset = part * elements;
                for (uint32_t q = begin; q < end; ++q)
                    Query((bh / d.heads * d.queries + q) * d.heads + bh % d.heads, lowGeometry, fp32Grad);
            }
        } else {
            const uint32_t chunk = (heads + GetBlockNum() - 1) / GetBlockNum();
            const uint32_t end = (GetBlockIdx() + 1) * chunk;
            for (uint32_t head = GetBlockIdx() * chunk; head < end && head < heads; ++head)
                Query(head, lowGeometry, fp32Grad);
        }
        ResetMask();
    }
};

template <bool Backward, typename Coordinate>
__global__ __vector__ void msda_aligned_geometry(GM_ADDR loc, GM_ADDR geo, GM_ADDR sizes, GM_ADDR starts,
                                                 MsdaDimensions d, bool wide)
{
    SamplingGeometry<0, false, Backward, Coordinate> op;
    op.Run(loc, geo, sizes, starts, d.batch, d.queries, d.keys, wide, d.heads, d.channels, d.levels, d.points);
}

template <bool Backward, uint32_t C, uint32_t K, typename Feature>
__global__ __vector__ void msda_aligned(GM_ADDR v, GM_ADDR sizes, GM_ADDR geo, GM_ADDR a, GM_ADDR dy, GM_ADDR out,
                                        GM_ADDR gl, GM_ADDR gw, MsdaDimensions d, bool wide, bool lowGeometry,
                                        bool fp32Grad, uint32_t orderedParts, uint32_t outputTypes)
{
    TPipe pipe;
    AlignedMsda<Backward, C, K, Feature> op{};
    op.Run(pipe, d, v, sizes, geo, a, dy, out, gl, gw, wide, lowGeometry, fp32Grad, orderedParts, outputTypes);
}

template <bool Backward, uint32_t C, uint32_t K, typename Feature>
static void LaunchAlignedValues(void* stream, uint32_t cores, const MsdaDimensions& d, GM_ADDR v, GM_ADDR s,
                                GM_ADDR geo, GM_ADDR a, GM_ADDR dy, GM_ADDR out, GM_ADDR gl, GM_ADDR gw, bool wide,
                                bool lowGeometry, bool fp32Grad, uint32_t orderedParts, uint32_t outputTypes)
{
    msda_aligned<Backward, C, K, Feature><<<cores, nullptr, stream>>>(v, s, geo, a, dy, out, gl, gw, d, wide,
                                                                      lowGeometry, fp32Grad, orderedParts, outputTypes);
}

template <bool Backward, uint32_t C, typename Feature>
static auto AlignedLauncher(int64_t points)
{
    if (points <= 8)
        return LaunchAlignedValues<Backward, C, 8, Feature>;
    if (points <= 16)
        return LaunchAlignedValues<Backward, C, 16, Feature>;
    return points > 32 ? LaunchAlignedValues<Backward, C, 64, Feature> : LaunchAlignedValues<Backward, C, 32, Feature>;
}

template <bool Backward, typename Feature>
static auto AlignedLauncher(int64_t channels, int64_t points)
{
    switch (channels) {
        case 16:
            return AlignedLauncher<Backward, 16, Feature>(points);
        case 32:
            return AlignedLauncher<Backward, 32, Feature>(points);
        case 48:
            return AlignedLauncher<Backward, 48, Feature>(points);
        default:
            return AlignedLauncher<Backward, 64, Feature>(points);
    }
}

template <bool Backward>
static int LaunchAligned(void* stream, const MsdaDimensions& d, uint32_t cores, bool bf16, void* v, void* s, void* st,
                         void* loc, void* a, void* dy, void* out, void* gl, void* gw, void* geo, bool wide,
                         bool lowGeometry, bool fp32Feature, bool fp32Grad, uint32_t orderedParts = 0,
                         uint32_t outputTypes = 0)
{
    if (!lowGeometry) {
        msda_aligned_geometry<Backward, float>
            <<<cores, nullptr, stream>>>((uint8_t*)loc, (uint8_t*)geo, (uint8_t*)s, (uint8_t*)st, d, wide);
    } else if (bf16) {
        msda_aligned_geometry<Backward, bfloat16_t>
            <<<cores, nullptr, stream>>>((uint8_t*)loc, (uint8_t*)geo, (uint8_t*)s, (uint8_t*)st, d, wide);
    } else {
        msda_aligned_geometry<Backward, half>
            <<<cores, nullptr, stream>>>((uint8_t*)loc, (uint8_t*)geo, (uint8_t*)s, (uint8_t*)st, d, wide);
    }
    const int64_t points = d.levels * d.points;
    const auto launch = fp32Feature ? AlignedLauncher<Backward, float>(d.channels, points) :
                        bf16        ? AlignedLauncher<Backward, bfloat16_t>(d.channels, points) :
                                      AlignedLauncher<Backward, half>(d.channels, points);
    launch(stream, cores, d, (uint8_t*)v, (uint8_t*)s, (uint8_t*)geo, (uint8_t*)a, (uint8_t*)dy, (uint8_t*)out,
           (uint8_t*)gl, (uint8_t*)gw, wide, lowGeometry, fp32Grad, orderedParts, outputTypes);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
