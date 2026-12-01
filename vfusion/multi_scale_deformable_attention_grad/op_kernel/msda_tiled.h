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

// 按连续采样点和通道分块。每个查询头的各尺度和各点在 GM 中顺序相邻，
// 分块可跨越尺度边界；缓冲区大小与输入的头数、尺度、采样点和头维度无关。
template <bool Backward, typename Index>
class TiledMsda {
    static constexpr uint32_t Rows = 16, Channels = 64, Tile = Rows * Channels;

    GlobalTensor<float> value, loc, weight, upstream, output, gradLoc, gradWeight;
    GlobalTensor<Index> sizes, starts;
    TBuf<TPosition::VECCALC> data;
    enum Offset : uint32_t {
        Pixels = 0,
        Sample = 4 * Tile,
        Dx = Sample + Tile,
        Dy = Dx + Tile,
        Mixed = Dy + Tile,
        VectorGrad = Mixed + Tile,
        Accum = VectorGrad + Channels,
        Factors = Accum + Channels,
        Broadcast = Factors + 9 * Rows,
        Coords = Broadcast + 7 * Rows * 8,
        Weights = Coords + 2 * Rows,
        Sums = Weights + Rows,
        Reduced = Sums + 3 * Rows,
        LocationGrad = Reduced + 3 * Rows,
        StorageSize = LocationGrad + 2 * Rows
    };
    __aicore__ inline LocalTensor<float> At(Offset offset) { return data.Get<float>()[offset]; }
    int64_t address[Rows][4];
    MsdaDimensions d;
    bool ordered;

    __aicore__ inline void Read(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n)
    {
        DataCopyPad(dst, src, {1, n * uint32_t(sizeof(float)), 0, 0, 0}, {false, 0, 0, 0.f});
    }
    __aicore__ inline void Write(GlobalTensor<float> dst, LocalTensor<float> src, uint32_t n)
    {
        DataCopyPad(dst, src, {1, n * uint32_t(sizeof(float)), 0, 0, 0});
    }
    __aicore__ inline void Geometry(int64_t b, int64_t head, int64_t first, int64_t pos, uint32_t n)
    {
        auto factors = At(Factors), broadcast = At(Broadcast), coords = At(Coords);
        auto weights = At(Weights);
        Read(coords, loc[2 * (first + pos)], n * 2);
        Read(weights, weight[first + pos], n);
        SyncMsdaPipe<HardEvent::MTE2_S>();
        int64_t prev = -1, h = 0, w = 0, start = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const int64_t level = (pos + i) / d.points;
            if (level != prev) {
                h = sizes.GetValue(2 * level);
                w = sizes.GetValue(2 * level + 1);
                start = starts.GetValue(level);
                // 除法判界避免 INT64 元数据乘法溢出。空层沿用前向的零贡献约定。
                if (InvalidLevel<Backward>(h, w, start, d.keys)) {
                    AscendC::Trap();
                    return;
                }
                prev = level;
            }
            const float x = coords.GetValue(2 * i) * float(w) - 0.5f;
            const float y = coords.GetValue(2 * i + 1) * float(h) - 0.5f;
            const bool active = h > 0 && w > 0 && x > -1.f && x < float(w) && y > -1.f && y < float(h);
            const int64_t ix = active ? (x < 0.f ? -1 : int64_t(x)) : 0;
            const int64_t iy = active ? (y < 0.f ? -1 : int64_t(y)) : 0;
            const float fx = active ? x - float(ix) : 0.f, fy = active ? y - float(iy) : 0.f;
            const float a = weights.GetValue(i);
            for (uint32_t k = 0; k < 4; ++k) {
                const int64_t col = ix + k % 2, row = iy + k / 2;
                address[i][k] = active && col >= 0 && col < w && row >= 0 && row < h ?
                                    (((b * d.keys + start + row * w + col) * d.heads + head) * d.channels) :
                                    -1;
                const float coeff = (k % 2 ? fx : 1.f - fx) * (k / 2 ? fy : 1.f - fy);
                factors.SetValue(k * Rows + i, Backward ? coeff : coeff * a);
            }
            if constexpr (Backward) {
                factors.SetValue(4 * Rows + i, fx);
                factors.SetValue(5 * Rows + i, fy);
                factors.SetValue(6 * Rows + i, a);
                factors.SetValue(7 * Rows + i, float(w));
                factors.SetValue(8 * Rows + i, float(h));
            }
        }
        SyncMsdaPipe<HardEvent::S_V>();
        Brcb(broadcast, factors, (Backward ? 7 : 4) * Rows / 8, {1, 8});
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void LoadPixels(int64_t c, uint32_t nc, uint32_t n)
    {
        auto pixels = At(Pixels);
        Duplicate(pixels, 0.f, 4 * Tile);
        SyncMsdaPipe<HardEvent::V_MTE2>();
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t k = 0; k < 4; ++k)
                if (address[i][k] >= 0)
                    Read(pixels[k * Tile + i * Channels], value[address[i][k] + c], nc);
        SyncMsdaPipe<HardEvent::MTE2_V>();
    }
    __aicore__ inline void Scale(LocalTensor<float> dst, LocalTensor<float> src, int k, uint32_t n)
    {
        auto broadcast = At(Broadcast);
        Mul(dst, src, broadcast[k * Rows * 8], Channels, n, {1, 1, 0, 8, 8, 1});
    }
    __aicore__ inline void Interpolate(uint32_t n)
    {
        auto pixels = At(Pixels), sample = At(Sample), mixed = At(Mixed);
        Scale(sample, pixels, 0, n);
        for (int k = 1; k < 4; ++k) {
            Scale(mixed, pixels[k * Tile], k, n);
            PipeBarrier<PIPE_V>();
            Add(sample, sample, mixed, n * Channels);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void Forward(int64_t outRow, int64_t b, int64_t head, int64_t first, int64_t c, int64_t begin,
                                   int64_t end)
    {
        auto sample = At(Sample), accum = At(Accum);
        const uint32_t nc = d.channels - c < Channels ? uint32_t(d.channels - c) : Channels;
        Duplicate(accum, 0.f, Channels);
        for (int64_t pos = begin; pos < end; pos += Rows) {
            const uint32_t n = end - pos < Rows ? uint32_t(end - pos) : Rows;
            Geometry(b, head, first, pos, n);
            LoadPixels(c, nc, n);
            Interpolate(n);
            for (uint32_t stride = 1; stride < n; stride *= 2) {
                for (uint32_t i = 0; i + stride < n; i += 2 * stride)
                    Add(sample[i * Channels], sample[i * Channels], sample[(i + stride) * Channels], nc);
                PipeBarrier<PIPE_V>();
            }
            Add(accum, accum, sample, nc);
            PipeBarrier<PIPE_V>();
        }
        SyncMsdaPipe<HardEvent::V_MTE3>();
        Write(output[outRow * d.channels + c], accum, nc);
        SyncMsdaPipe<HardEvent::MTE3_V>();
    }
    __aicore__ inline void BackwardTile(int64_t row, int64_t c, uint32_t nc, uint32_t n)
    {
        auto pixels = At(Pixels), sample = At(Sample), dx = At(Dx);
        auto dy = At(Dy), mixed = At(Mixed), vectorGrad = At(VectorGrad);
        auto accum = At(Accum), broadcast = At(Broadcast), sums = At(Sums);
        auto reduced = At(Reduced);
        const uint32_t size = n * Channels;
        Duplicate(vectorGrad, 0.f, Channels);
        SyncMsdaPipe<HardEvent::V_MTE2>();
        Read(vectorGrad, upstream[row * d.channels + c], nc);
        SyncMsdaPipe<HardEvent::MTE2_V>();
        // 先求邻点差，再乘上游梯度，常量区域的位置梯度可精确为零。
        Sub(dx, pixels[Tile], pixels, size);
        Sub(dy, pixels[2 * Tile], pixels, size);
        Sub(mixed, pixels[3 * Tile], pixels[2 * Tile], size);
        PipeBarrier<PIPE_V>();
        Sub(mixed, mixed, dx, size);
        PipeBarrier<PIPE_V>();
        Scale(pixels, mixed, 5, n);
        Scale(pixels[Tile], mixed, 4, n);
        PipeBarrier<PIPE_V>();
        Add(dx, dx, pixels, size);
        Add(dy, dy, pixels[Tile], size);
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 0; k < 3; ++k) {
            auto v = k == 0 ? sample : (k == 1 ? dx : dy);
            Mul(v, v, vectorGrad, Channels, n, {1, 1, 1, 8, 8, 0});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(reduced[k * Rows], v, nc, n, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        Add(sums, sums, reduced, 3 * Rows);
        // 特征梯度使用 FP32 原子加，确保不同查询命中同一邻点时不丢失更新。
        Mul(mixed, vectorGrad, broadcast[6 * Rows * 8], Channels, n, {1, 1, 0, 8, 0, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 0; k < 4; ++k)
            Scale(pixels[k * Tile], mixed, k, n);
        if (ordered) {
            PipeBarrier<PIPE_V>();
        } else {
            SyncMsdaPipe<HardEvent::V_MTE3>();
            SetAtomicAdd<float>();
        }
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t k = 0; k < 4; ++k)
                if (address[i][k] >= 0) {
                    auto part = pixels[k * Tile + i * Channels];
                    auto dest = output[address[i][k] + c];
                    if (ordered) {
                        // 每个头只有一个写者。按点与邻点顺序完成读、加、写。
                        Read(accum, dest, nc);
                        SyncMsdaPipe<HardEvent::MTE2_V>();
                        Add(accum, accum, part, nc);
                        SyncMsdaPipe<HardEvent::V_MTE3>();
                        Write(dest, accum, nc);
                        SyncMsdaPipe<HardEvent::MTE3_MTE2>();
                    } else {
                        Write(dest, part, nc);
                    }
                }
        SyncMsdaPipe<HardEvent::MTE3_V>();
        if (!ordered)
            SetAtomicNone();
    }
    __aicore__ inline void Gradient(int64_t row, int64_t b, int64_t head, int64_t first, int64_t begin, int64_t end)
    {
        auto factors = At(Factors), sums = At(Sums), reduced = At(Reduced);
        auto locationGrad = At(LocationGrad);
        for (int64_t pos = begin; pos < end; pos += Rows) {
            const uint32_t n = end - pos < Rows ? uint32_t(end - pos) : Rows;
            Geometry(b, head, first, pos, n);
            Duplicate(sums, 0.f, 3 * Rows);
            Duplicate(reduced, 0.f, 3 * Rows);
            for (int64_t c = 0; c < d.channels; c += Channels) {
                const uint32_t nc = d.channels - c < Channels ? uint32_t(d.channels - c) : Channels;
                LoadPixels(c, nc, n);
                Interpolate(n);
                BackwardTile(row, c, nc, n);
            }
            SyncMsdaPipe<HardEvent::V_S>();
            for (uint32_t i = 0; i < n; ++i) {
                const float a = factors.GetValue(6 * Rows + i);
                locationGrad.SetValue(2 * i, sums.GetValue(Rows + i) * a * factors.GetValue(7 * Rows + i));
                locationGrad.SetValue(2 * i + 1, sums.GetValue(2 * Rows + i) * a * factors.GetValue(8 * Rows + i));
            }
            SyncMsdaPipe<HardEvent::S_MTE3>();
            Write(gradLoc[2 * (first + pos)], locationGrad, 2 * n);
            Write(gradWeight[first + pos], sums, n);
            SyncMsdaPipe<HardEvent::MTE3_S>();
            SyncMsdaPipe<HardEvent::MTE3_V>();
        }
    }

public:
    __aicore__ inline void Run(TPipe& pipe, int64_t batch, int64_t keys, int64_t heads, int64_t channels,
                               int64_t queries, int64_t levels, int64_t points, GM_ADDR v, GM_ADDR s, GM_ADDR st,
                               GM_ADDR l, GM_ADDR a, GM_ADDR g, GM_ADDR out, GM_ADDR gl, GM_ADDR gw, bool deterministic,
                               uint32_t partitions)
    {
        d.batch = batch;
        d.keys = keys;
        d.heads = heads;
        d.channels = channels;
        d.queries = queries;
        d.levels = levels;
        d.points = points;
        ordered = deterministic;
        // 将所有向量缓冲区置零一次，包括尾块向量指令可能读取的填充。
        pipe.InitBuffer(data, StorageSize * sizeof(float));
        Duplicate(At(Pixels), 0.f, StorageSize);
        SyncMsdaPipe<HardEvent::V_S>();
        SyncMsdaPipe<HardEvent::V_MTE2>();
        value.SetGlobalBuffer((__gm__ float*)v);
        loc.SetGlobalBuffer((__gm__ float*)l);
        weight.SetGlobalBuffer((__gm__ float*)a);
        sizes.SetGlobalBuffer((__gm__ Index*)s);
        starts.SetGlobalBuffer((__gm__ Index*)st);
        output.SetGlobalBuffer((__gm__ float*)out);
        if constexpr (Backward) {
            upstream.SetGlobalBuffer((__gm__ float*)g);
            gradLoc.SetGlobalBuffer((__gm__ float*)gl);
            gradWeight.SetGlobalBuffer((__gm__ float*)gw);
        }
        const int64_t rows = d.batch * d.queries * d.heads;
        if (Backward && deterministic) {
            // 每个批次与头由一个核负责，查询和采样点按固定顺序累加。
            for (int64_t bh = GetBlockIdx(); bh < d.batch * d.heads; bh += GetBlockNum())
                for (int64_t q = 0; q < d.queries; ++q) {
                    const int64_t row = (bh / d.heads * d.queries + q) * d.heads + bh % d.heads;
                    Gradient(row, bh / d.heads, bh % d.heads, row * d.levels * d.points, 0, d.levels * d.points);
                }
        } else {
            const int64_t count = d.levels * d.points;
            const int64_t tiles = 1 + (count - 1) / Rows;
            const int64_t lanes = Backward ? 1 : 1 + (d.channels - 1) / Channels;
            for (int64_t task = GetBlockIdx(); task < rows * lanes * partitions; task += GetBlockNum()) {
                const int64_t row = task / lanes / partitions, part = task / lanes % partitions;
                const int64_t per = tiles / partitions, extra = tiles % partitions;
                const int64_t begin = (part * per + (part < extra ? part : extra)) * Rows;
                const int64_t tilesHere = per + (part < extra);
                const int64_t end = tilesHere >= (count - begin + Rows - 1) / Rows ? count : begin + tilesHere * Rows;
                const int64_t head = row % d.heads, b = row / (d.queries * d.heads), first = row * count;
                if constexpr (Backward)
                    Gradient(row, b, head, first, begin, end);
                else
                    Forward(part * rows + row, b, head, first, task % lanes * Channels, begin, end);
            }
        }
        ResetMask();
    }
};
