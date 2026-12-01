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

// 同一批次和注意力头的多个查询复用片上的小特征图。每次向量化 64 个采样位置。
// 无效邻点指向额外的全零行，确保不会读取相邻头或越界空间。
template <uint32_t C, typename Feature, typename Coordinate, bool Backward>
__global__ __vector__ void msda_cached(GM_ADDR v, GM_ADDR sizes, GM_ADDR starts, GM_ADDR xy, GM_ADDR attn, GM_ADDR out,
                                       MsdaDimensions d, bool wide, GM_ADDR dy, GM_ADDR gl, GM_ADDR gw)
{
    constexpr uint32_t R = 64, N = R * C;
    const uint32_t keys = d.keys, queries = d.queries, heads = d.heads, points = d.levels * d.points;
    const uint32_t pitch = C == 8 ? 1 :
                                    (points == 4 || points == 8 ? points :
                                     points <= 16               ? 16 :
                                     points <= 32               ? 32 :
                                                                  64);
    const uint32_t rows = R / pitch;
    const uint32_t dmaPitch = pitch < 16 ? 16 : pitch;
    const uint32_t dmaPoints = rows * dmaPitch;
    TPipe pipe;
    TBuf<TPosition::VECCALC> featureBuffer, inputBuffer, work, maskBuffer;
    pipe.InitBuffer(featureBuffer, (keys + 1) * C * (C == 8 ? sizeof(float) : sizeof(Feature)));
    const uint32_t scratch = C == 8 && keys * C > N ? keys * C : N;
    pipe.InitBuffer(inputBuffer, (scratch + 16) * sizeof(Feature));
    pipe.InitBuffer(work, (23 * R + 2 * N + R * 8) * sizeof(float));
    pipe.InitBuffer(maskBuffer, 6 * 32);
    TBuf<TPosition::VECCALC> backwardWork, gradInput;
    if constexpr (Backward) {
        pipe.InitBuffer(backwardWork, (2 * N + 11 * R) * sizeof(float));
        pipe.InitBuffer(gradInput, N * sizeof(Feature));
    }
    auto raw = inputBuffer.Get<Feature>();
    auto coords = work.Get<float>();
    auto x = coords[2 * R], y = x[R], col = y[R], row = col[R], fx = row[R], fy = fx[R];
    auto weight = fy[R], base = weight[R], address = base[R], factor = address[R], tx = factor[R], ty = tx[R];
    auto indices = ty[R].template ReinterpretCast<int32_t>();
    auto width = coords[15 * R], height = width[R], origin = height[R];
    auto blockOffset = origin[R].template ReinterpretCast<int32_t>();
    auto pixels = coords[20 * R], sum = pixels[N], scales = sum[N];
    auto gatherXY = scales[8 * R].template ReinterpretCast<uint32_t>();
    auto gatherW = gatherXY[2 * R];
    if constexpr (Backward) {
        // 坐标梯度分成两个向量计算，写回前用向量 Gather 交错排列 x 和 y。
        for (uint32_t i = 0; i < R; ++i) {
            gatherXY.SetValue(2 * i, i * sizeof(float));
            gatherXY.SetValue(2 * i + 1, (R + i) * sizeof(float));
        }
    } else if (C != 8 && pitch < 16) {
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t off = (i / pitch * dmaPitch + i % pitch) * sizeof(float);
            gatherXY.SetValue(2 * i, 2 * off);
            gatherXY.SetValue(2 * i + 1, 2 * off + sizeof(float));
            gatherW.SetValue(i, off);
        }
    }
    auto masks = maskBuffer.Get<uint8_t>();
    GlobalTensor<Feature> value, output, gradient;
    GlobalTensor<float> gv, locGrad, weightGrad;
    if constexpr (Backward) {
        static_assert(C == 8);
        gv.SetGlobalBuffer((__gm__ float*)out);
        locGrad.SetGlobalBuffer((__gm__ float*)gl);
        weightGrad.SetGlobalBuffer((__gm__ float*)gw);
        gradient.SetGlobalBuffer((__gm__ Feature*)dy);
    }
    GlobalTensor<Coordinate> locations, weights;
    value.SetGlobalBuffer((__gm__ Feature*)v);
    output.SetGlobalBuffer((__gm__ Feature*)out);
    locations.SetGlobalBuffer((__gm__ Coordinate*)xy);
    weights.SetGlobalBuffer((__gm__ Coordinate*)attn);
    for (uint32_t level = 0; level < d.levels; ++level) {
        int64_t h = ReadIndex(sizes, 2 * level, wide), w = ReadIndex(sizes, 2 * level + 1, wide);
        int64_t start = ReadIndex(starts, level, wide);
        if (InvalidLevel<Backward>(h, w, start, keys)) {
            Trap();
            return;
        }
        if (h <= 0 || w <= 0)
            h = w = start = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t point = 0; point < d.points; ++point) {
                const uint32_t i = r * pitch + level * d.points + point;
                width.SetValue(i, float(w));
                height.SetValue(i, float(h));
                origin.SetValue(i, float(start));
            }
            if (level + 1 == d.levels) {
                for (uint32_t point = points; point < pitch; ++point) {
                    const uint32_t i = r * pitch + point;
                    width.SetValue(i, 0.f);
                    height.SetValue(i, 0.f);
                    origin.SetValue(i, 0.f);
                }
            }
        }
    }
    Duplicate(masks.template ReinterpretCast<uint16_t>(), uint16_t(0), 96);
    SyncMsdaPipe<HardEvent::S_V>();
    const uint32_t bh = d.batch * heads;
    const uint32_t tiles = (queries + rows - 1) / rows;
    // 按查询块均分全部批次和头，避免批次与头的乘积略小于核数时出现第二个短波次。
    const uint64_t totalTiles = uint64_t(bh) * tiles;
    const uint64_t beginTile = totalTiles * GetBlockIdx() / GetBlockNum();
    const uint64_t endTile = totalTiles * (GetBlockIdx() + 1) / GetBlockNum();
    for (uint64_t tile = beginTile; tile < endTile;) {
        const bool reuseCache = tile != beginTile;
        const uint32_t batchHead = tile / tiles, head = batchHead % heads, b = batchHead / heads;
        const uint32_t first = (tile % tiles) * rows;
        const uint64_t nextHead = uint64_t(batchHead + 1) * tiles;
        tile = endTile < nextHead ? endTile : nextHead;
        const uint32_t stop = tile == nextHead ? queries : uint32_t(tile % tiles) * rows;
        // 第一次搬入前，这两个缓冲区还没有交给向量流水使用。
        if (reuseCache)
            SyncMsdaPipe<HardEvent::V_MTE2>();
        if constexpr (C == 8) {
            auto cache = featureBuffer.Get<float>();
            DataCopyPad(raw, value[b * keys * C], {1, keys * C * 2, 0, 0, 0}, {false, 0, 0, Feature(0)});
            SyncMsdaPipe<HardEvent::MTE2_V>();
            Cast(cache, raw, RoundMode::CAST_NONE, keys * C);
            Duplicate(cache[keys * C], 0.f, C);
        } else {
            auto cache = featureBuffer.Get<Feature>();
            DataCopyPad(cache, value[(b * keys * heads + head) * C], {uint16_t(keys), C * 2, (heads - 1) * C * 2, 0, 0},
                        {false, 0, 0, Feature(0)});
            Duplicate(cache.template ReinterpretCast<uint16_t>()[keys * C], uint16_t(0), C);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = first; q < stop; q += rows) {
            const uint16_t n = stop - q < rows ? stop - q : rows;
            const uint32_t pos = (b * queries + q) * heads + head;
            const uint32_t bytes = points * sizeof(Coordinate);
            const uint32_t gap = (heads - 1) * bytes;
            if constexpr (C == 8) {
                if (n != R) {
                    Duplicate(coords, 0.f, 2 * R);
                    Duplicate(weight, 0.f, R);
                    if constexpr (Backward)
                        Duplicate(gradInput.Get<uint16_t>(), uint16_t(0), N);
                }
                SyncMsdaPipe<HardEvent::V_MTE2>();
                if constexpr (sizeof(Coordinate) == 2) {
                    DataCopyPad(raw, locations[2 * pos], {1, uint32_t(n * 4), 0, 0, 0}, {false, 0, 0, Feature(0)});
                    DataCopyPad(raw[2 * R], weights[pos], {1, uint32_t(n * 2), 0, 0, 0}, {false, 0, 0, Feature(0)});
                } else {
                    DataCopyPad(coords, locations[2 * pos], {1, uint32_t(n * 8), 0, 0, 0}, {false, 0, 0, 0.f});
                    DataCopyPad(weight, weights[pos], {1, uint32_t(n * 4), 0, 0, 0}, {false, 0, 0, 0.f});
                }
                // 上游梯度使用独立暂存，可和坐标、权重一起搬入，只等待一次 MTE2。
                if constexpr (Backward) {
                    DataCopyPad(gradInput.Get<Feature>(), gradient[pos * C],
                                {1, uint32_t(n * C * sizeof(Feature)), 0, 0, 0}, {false, 0, 0, Feature(0)});
                }
                SyncMsdaPipe<HardEvent::MTE2_V>();
                if constexpr (sizeof(Coordinate) == 2) {
                    Cast(coords, raw, RoundMode::CAST_NONE, 2 * n);
                    Cast(weight, raw[2 * R], RoundMode::CAST_NONE, n);
                }
                if constexpr (Backward)
                    Cast(backwardWork.Get<float>(), gradInput.Get<Feature>(), RoundMode::CAST_NONE, N);
                if constexpr (sizeof(Coordinate) == 2 || Backward)
                    PipeBarrier<PIPE_V>();
            } else {
                const DataCopyExtParams xyCopy{
                    n, 2 * bytes, 2 * gap, uint32_t(2 * dmaPitch * sizeof(Coordinate) / 32 - (2 * bytes + 31) / 32), 0};
                const DataCopyExtParams wCopy{n, bytes, gap,
                                              uint32_t(dmaPitch * sizeof(Coordinate) / 32 - (bytes + 31) / 32), 0};
                const bool compact = pitch < 16;
                auto sourceXY = compact ? pixels : coords;
                auto sourceW = compact ? pixels[2 * dmaPoints] : weight;
                if constexpr (sizeof(Coordinate) == 2) {
                    Duplicate(raw.template ReinterpretCast<uint16_t>(), uint16_t(0), 3 * dmaPoints);
                    SyncMsdaPipe<HardEvent::V_MTE2>();
                    DataCopyPad(raw, locations[2 * pos * points], xyCopy,
                                {true, 0, uint8_t((-2 * points) % 16), Feature(0)});
                    DataCopyPad(raw[2 * dmaPoints], weights[pos * points], wCopy,
                                {true, 0, uint8_t((-points) % 16), Feature(0)});
                    SyncMsdaPipe<HardEvent::MTE2_V>();
                    Cast(sourceXY, raw, RoundMode::CAST_NONE, 2 * dmaPoints);
                    Cast(sourceW, raw[2 * dmaPoints], RoundMode::CAST_NONE, dmaPoints);
                } else {
                    Duplicate(sourceXY, 0.f, 2 * dmaPoints);
                    Duplicate(sourceW, 0.f, dmaPoints);
                    SyncMsdaPipe<HardEvent::V_MTE2>();
                    DataCopyPad(sourceXY, locations[2 * pos * points], xyCopy,
                                {true, 0, uint8_t((-2 * points) % 8), 0.f});
                    DataCopyPad(sourceW, weights[pos * points], wCopy, {true, 0, uint8_t((-points) % 8), 0.f});
                }
                if constexpr (sizeof(Coordinate) == 2)
                    PipeBarrier<PIPE_V>();
                else
                    SyncMsdaPipe<HardEvent::MTE2_V>();
                if (compact) {
                    Gather(coords, sourceXY, gatherXY, uint32_t(0), 2 * R);
                    Gather(weight, sourceW, gatherW, uint32_t(0), R);
                    PipeBarrier<PIPE_V>();
                }
            }
            uint64_t ignored = 0;
            GatherMask(x, coords, 1, false, 0, {1, R / 32, 8, 8}, ignored);
            GatherMask(y, coords, 2, false, 0, {1, R / 32, 8, 8}, ignored);
            PipeBarrier<PIPE_V>();
            Mul(x, x, width, R);
            Mul(y, y, height, R);
            PipeBarrier<PIPE_V>();
            Adds(x, x, -0.5f, R);
            Adds(y, y, -0.5f, R);
            PipeBarrier<PIPE_V>();
            // 将非活动的行或列移到两个邻点均越界的位置，再向下取整。
            for (uint32_t axis = 0; axis < 2; ++axis) {
                auto a = axis ? y : x;
                auto limit = axis ? height : width;
                CompareScalar(masks, a, -1.f, CMPMODE::GT, R);
                PipeBarrier<PIPE_V>();
                Compare(masks[32], a, limit, CMPMODE::LT, R);
                PipeBarrier<PIPE_V>();
                And(masks.template ReinterpretCast<uint16_t>(), masks.template ReinterpretCast<uint16_t>(),
                    masks[32].template ReinterpretCast<uint16_t>(), R / 16);
                PipeBarrier<PIPE_V>();
                Select(a, masks, a, -2.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, R);
                PipeBarrier<PIPE_V>();
                Cast(indices, a, RoundMode::CAST_FLOOR, R);
                PipeBarrier<PIPE_V>();
                Cast(axis ? row : col, indices, RoundMode::CAST_NONE, R);
                PipeBarrier<PIPE_V>();
            }
            Sub(fx, x, col, R);
            Sub(fy, y, row, R);
            Mul(base, row, width, R);
            PipeBarrier<PIPE_V>();
            Add(base, base, col, R);
            PipeBarrier<PIPE_V>();
            Add(base, base, origin, R);
            Muls(x, fx, -1.f, R);
            Muls(y, fy, -1.f, R);
            PipeBarrier<PIPE_V>();
            Adds(x, x, 1.f, R);
            Adds(y, y, 1.f, R);
            PipeBarrier<PIPE_V>();
            for (uint32_t k = 0; k < 4; ++k) {
                Adds(tx, col, (k % 2 ? 1.f : 0.f), R);
                Adds(ty, row, (k / 2 ? 1.f : 0.f), R);
                if (k / 2)
                    Add(address, base, width, R);
                else
                    Adds(address, base, 0.f, R);
                PipeBarrier<PIPE_V>();
                Adds(address, address, (k % 2 ? 1.f : 0.f), R);
                Mul(factor, k % 2 ? fx : x, k / 2 ? fy : y, R);
                PipeBarrier<PIPE_V>();
                CompareScalar(masks, tx, 0.f, CMPMODE::GE, R);
                PipeBarrier<PIPE_V>();
                Compare(masks[32], tx, width, CMPMODE::LT, R);
                PipeBarrier<PIPE_V>();
                CompareScalar(masks[64], ty, 0.f, CMPMODE::GE, R);
                PipeBarrier<PIPE_V>();
                Compare(masks[96], ty, height, CMPMODE::LT, R);
                PipeBarrier<PIPE_V>();
                for (uint32_t m = 1; m < 4; ++m) {
                    And(masks.template ReinterpretCast<uint16_t>(), masks.template ReinterpretCast<uint16_t>(),
                        masks[m * 32].template ReinterpretCast<uint16_t>(), R / 16);
                    PipeBarrier<PIPE_V>();
                }
                Select(address, masks, address, float(int32_t(keys)), SELMODE::VSEL_TENSOR_SCALAR_MODE, R);
                PipeBarrier<PIPE_V>();
                Muls(address, address, float(int32_t(C * (C == 8 ? sizeof(float) : sizeof(Feature)))), R);
                PipeBarrier<PIPE_V>();
                Cast(indices, address, RoundMode::CAST_TRUNC, R);
                // 地址一完成就通知标量流水，后续的像素 Gather 和通道归约仍可并行。
                if constexpr (Backward)
                    SetFlag<HardEvent::V_S>(EVENT_ID3);
                Brcb(scales, factor, R / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                if constexpr (C == 8) {
                    Gatherb(pixels.template ReinterpretCast<uint32_t>(), featureBuffer.Get<uint32_t>(),
                            indices.template ReinterpretCast<uint32_t>(), R / 8, {1, 8});
                } else {
                    for (uint32_t group = 0; group < C / 16; ++group) {
                        Adds(blockOffset, indices, int32_t(32 * group), R);
                        PipeBarrier<PIPE_V>();
                        Gatherb(raw.template ReinterpretCast<uint16_t>()[16 * group], featureBuffer.Get<uint16_t>(),
                                blockOffset.template ReinterpretCast<uint32_t>(), R / 8, {C / 16, C / 2});
                        PipeBarrier<PIPE_V>();
                    }
                    Cast(pixels, raw, RoundMode::CAST_NONE, N);
                }
                PipeBarrier<PIPE_V>();
                if constexpr (Backward) {
                    auto upstream = backwardWork.Get<float>(), transfer = upstream[N];
                    auto dots = transfer[N], coeff = dots[4 * R];
                    Mul(transfer, pixels, upstream, N);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(dots[k * R], transfer, C, R, 1, 1, 1);
                    DataCopy(coeff[k * R], factor, R);
                    Mul(address, factor, weight, R);
                    PipeBarrier<PIPE_V>();
                    Brcb(scales, address, R / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    Mul(transfer, upstream, scales, N);
                    SyncMsdaPipe<HardEvent::V_MTE3>();
                    WaitFlag<HardEvent::V_S>(EVENT_ID3);
                    SetAtomicAdd<float>();
                    for (uint32_t lane = 0; lane < n; ++lane) {
                        const uint32_t off = indices.GetValue(lane) / sizeof(float);
                        if (off != keys * C)
                            DataCopy(gv[b * keys * C + off], transfer[lane * C], C);
                    }
                    // 下一邻点的向量排序复用 indices，须等标量完成地址读取。
                    SyncMsdaPipe<HardEvent::S_V>();
                    SyncMsdaPipe<HardEvent::MTE3_V>();
                    SetAtomicNone();
                } else {
                    Mul(k == 0 ? sum : pixels, pixels, scales, C, R, {1, 1, 0, C / 8, C / 8, 1});
                    PipeBarrier<PIPE_V>();
                    if (k != 0) {
                        Add(sum, sum, pixels, N);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            if constexpr (Backward) {
                // 点积同时用于注意力权重和两个坐标梯度，每点只读一次上游梯度。
                auto dots = backwardWork.Get<float>()[2 * N], coeff = dots[4 * R];
                auto gradients = coeff[4 * R], reduction = gradients[2 * R];
                Mul(coeff, dots, coeff, 4 * R);
                PipeBarrier<PIPE_V>();
                Add(coeff, coeff, coeff[2 * R], 2 * R);
                PipeBarrier<PIPE_V>();
                Add(reduction, coeff, coeff[R], R);
                Sub(sum, dots[R], dots, R);
                Sub(sum[R], dots[3 * R], dots[2 * R], R);
                Sub(sum[2 * R], dots[2 * R], dots, R);
                Sub(sum[3 * R], dots[3 * R], dots[R], R);
                PipeBarrier<PIPE_V>();
                Mul(sum, sum, y, R);
                Mul(sum[R], sum[R], fy, R);
                Mul(sum[2 * R], sum[2 * R], x, R);
                Mul(sum[3 * R], sum[3 * R], fx, R);
                PipeBarrier<PIPE_V>();
                Add(dots, sum, sum[R], R);
                Add(dots[R], sum[2 * R], sum[3 * R], R);
                PipeBarrier<PIPE_V>();
                Mul(dots, dots, width, R);
                Mul(dots[R], dots[R], height, R);
                PipeBarrier<PIPE_V>();
                Mul(dots, dots, weight, R);
                Mul(dots[R], dots[R], weight, R);
                PipeBarrier<PIPE_V>();
                Gather(gradients, dots, gatherXY, uint32_t(0), 2 * R);
                SyncMsdaPipe<HardEvent::V_MTE3>();
                DataCopyPad(weightGrad[pos], reduction, {1, uint32_t(n * 4), 0, 0, 0});
                DataCopyPad(locGrad[2 * pos], gradients, {1, uint32_t(n * 8), 0, 0, 0});
            } else {
                Brcb(scales, weight, R / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Mul(sum, sum, scales, C, R, {1, 1, 0, C / 8, C / 8, 1});
                PipeBarrier<PIPE_V>();
                if constexpr (C == 8) {
                    Cast(raw, sum, RoundMode::CAST_RINT, n * C);
                } else {
                    for (uint32_t step = pitch / 2; step; step /= 2) {
                        for (uint32_t r = 0; r < n; ++r)
                            Add(sum[r * pitch * C], sum[r * pitch * C], sum[(r * pitch + step) * C], step * C);
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t r = 0; r < n; ++r)
                        Cast(raw[r * C], sum[r * pitch * C], RoundMode::CAST_RINT, C);
                }
                SyncMsdaPipe<HardEvent::V_MTE3>();
                if constexpr (C == 8)
                    DataCopyPad(output[pos * C], raw, {1, uint32_t(n * C * 2), 0, 0, 0});
                else
                    DataCopyPad(output[pos * C], raw, {n, C * 2, 0, (heads - 1) * C * 2, 0});
            }
            SyncMsdaPipe<HardEvent::MTE3_V>();
        }
    }
    ResetMask();
}

template <uint32_t C, typename Feature, bool Backward>
static void LaunchCached(void* stream, uint32_t cores, const MsdaDimensions& d, GM_ADDR v, GM_ADDR s, GM_ADDR st,
                         GM_ADDR xy, GM_ADDR a, GM_ADDR out, bool wide, bool lowGeometry, GM_ADDR dy, GM_ADDR gl,
                         GM_ADDR gw)
{
    if (lowGeometry)
        msda_cached<C, Feature, Feature, Backward>
            <<<cores, nullptr, stream>>>(v, s, st, xy, a, out, d, wide, dy, gl, gw);
    else
        msda_cached<C, Feature, float, Backward><<<cores, nullptr, stream>>>(v, s, st, xy, a, out, d, wide, dy, gl, gw);
}

template <typename Feature>
static auto CachedLauncher(int64_t channels)
{
    switch (channels) {
        case 8:
            return LaunchCached<8, Feature, false>;
        case 16:
            return LaunchCached<16, Feature, false>;
        case 32:
            return LaunchCached<32, Feature, false>;
        case 48:
            return LaunchCached<48, Feature, false>;
        default:
            return LaunchCached<64, Feature, false>;
    }
}
