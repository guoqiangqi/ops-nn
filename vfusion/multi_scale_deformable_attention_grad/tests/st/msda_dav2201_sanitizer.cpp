/**
 * Copyright (c) 2026 ops-nn contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 直接启动设备核，供 msSanitizer 在真机上检查边界、竞争和初始化。
#include "msda_launch.h"
#include "acl/acl.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void Check(int status)
{
    if (status != 0) {
        std::fprintf(stderr, "设备调用失败，状态码 %d\n", status);
        std::exit(1);
    }
}

class Buffers {
public:
    template <class T>
    void* Make(const std::vector<T>& host)
    {
        void* ptr = nullptr;
        const size_t bytes = host.size() * sizeof(T);
        Check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        Check(aclrtMemcpy(ptr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        allocations.push_back(ptr);
        return ptr;
    }
    ~Buffers()
    {
        for (auto ptr : allocations)
            Check(aclrtFree(ptr));
    }

private:
    std::vector<void*> allocations;
};

// 插桩运行可能超过运行时默认的 1 秒，同步超时按毫秒设置。
static void Run(aclrtStream stream, uint32_t vectorCores, int levels, bool packed, bool bf16, bool general,
                int queries = 17, int heads = 8, int channels = 32, int points = 4)
{
    const int side[][2] = {{7, 9}, {3, 4}, {1, 2}, {1, 3}, {2, 3}};
    std::vector<int32_t> shapes, offsets;
    int keys = 0;
    for (int i = 0; i < levels; ++i) {
        offsets.push_back(keys);
        shapes.push_back(side[i][0]);
        shapes.push_back(side[i][1]);
        keys += side[i][0] * side[i][1];
    }
    const bool wide = levels % 2 == 0;
    const int count = queries * heads * levels * points;
    const MsdaDimensions shape{1, keys, heads, channels, queries, levels, points};
    Buffers buffers;
    auto sizes = wide ? buffers.Make(std::vector<int64_t>(shapes.begin(), shapes.end())) : buffers.Make(shapes);
    auto starts = wide ? buffers.Make(std::vector<int64_t>(offsets.begin(), offsets.end())) : buffers.Make(offsets);
    std::vector<float> coords(2 * count);
    for (size_t i = 0; i < coords.size(); ++i)
        coords[i] = i % 9 == 0 ? -1.f : static_cast<float>(i % 7) * 0.16f;
    auto xy = buffers.Make(coords);
    auto w = buffers.Make(std::vector<float>(count, .75f));
    auto gv = buffers.Make(std::vector<float>(keys * heads * channels, 47.f));
    auto gl = buffers.Make(std::vector<float>(count * 2, 47.f));
    auto gw = buffers.Make(std::vector<float>(count, 47.f));
    if (general) {
        auto v = buffers.Make(std::vector<float>(keys * heads * channels, 1.f));
        auto g = buffers.Make(std::vector<float>(queries * heads * channels, .5f));
        auto y = buffers.Make(std::vector<float>(queries * heads * channels, 47.f));
        Check(LaunchMsdaGeneral(stream, shape, vectorCores, false, v, sizes, starts, xy, w, nullptr, y, nullptr,
                                nullptr));
        Check(LaunchMsdaGeneral(stream, shape, vectorCores, true, v, sizes, starts, xy, w, g, gv, gl, gw));
    } else {
        auto v = buffers.Make(std::vector<uint16_t>(keys * heads * channels, bf16 ? 0x3f80 : 0x3c00));
        auto g = buffers.Make(std::vector<uint16_t>(queries * heads * channels, bf16 ? 0x3f00 : 0x3800));
        auto y = buffers.Make(std::vector<uint16_t>(queries * heads * channels, 0));
        auto geometry = buffers.Make(std::vector<float>(3 * count, 47.f));
        if (!packed)
            Check(
                LaunchMsdaSparseForward(stream, shape, vectorCores, bf16, v, sizes, starts, xy, w, y, geometry, wide));
        Check(LaunchMsdaGrad(stream, shape, vectorCores, packed, bf16, v, sizes, starts, xy, w, g, gv, gl, gw, geometry,
                             wide));
    }
    Check(aclrtSynchronizeStreamWithTimeout(stream, 60000));
}

// 跨越采样点和通道块，输出含非对齐的相邻头，并包含重复命中。
static void RunTiled(aclrtStream stream, uint32_t cores)
{
    const MsdaDimensions d{1, 17, 3, 71, 3, 17, 3};
    Buffers buffers;
    std::vector<int64_t> starts(d.levels);
    for (int i = 0; i < d.levels; ++i)
        starts[i] = i;
    auto spatial = buffers.Make(std::vector<int64_t>(2 * d.levels, 1));
    auto offsets = buffers.Make(starts);
    const int count = d.queries * d.heads * d.levels * d.points;
    const int features = d.keys * d.heads * d.channels, predictions = d.queries * d.heads * d.channels;
    auto loc = buffers.Make(std::vector<float>(2 * count, .5f));
    auto weight = buffers.Make(std::vector<float>(count, .75f));
    auto value = buffers.Make(std::vector<float>(features, 2.f));
    auto grad = buffers.Make(std::vector<float>(predictions, .25f));
    auto out = buffers.Make(std::vector<float>(predictions, 0.f));
    auto partial = buffers.Make(std::vector<float>(2 * predictions, 0.f));
    Check(LaunchMsdaGeneral(stream, d, cores, false, value, spatial, offsets, loc, weight, nullptr, out, nullptr,
                            nullptr, false, true, 2, partial));
    for (bool ordered : {false, true}) {
        auto gv = buffers.Make(std::vector<float>(features, 0.f));
        auto gl = buffers.Make(std::vector<float>(2 * count, 0.f));
        auto gw = buffers.Make(std::vector<float>(count, 0.f));
        Check(LaunchMsdaGeneral(stream, d, cores, true, value, spatial, offsets, loc, weight, grad, gv, gl, gw, ordered,
                                true, ordered ? 1 : 2));
    }
    Check(aclrtSynchronizeStreamWithTimeout(stream, 60000));
}

// 低精度坐标直接进入片上缓存，反向使用与特征独立的 FP32 上游梯度。
static void RunCached(aclrtStream stream, uint32_t cores, bool bf16, bool singlePoint)
{
    const MsdaDimensions shape = singlePoint ? MsdaDimensions{1, 21, 1, 8, 4097, 1, 1} :
                                               MsdaDimensions{2, 21, 3, 16, 35, 1, 4};
    const size_t values = shape.batch * shape.keys * shape.heads * shape.channels;
    const size_t output = shape.batch * shape.queries * shape.heads * shape.channels;
    const size_t samples = shape.batch * shape.queries * shape.heads * shape.points;
    Buffers buffers;
    auto sizes = buffers.Make(std::vector<int32_t>{3, 7});
    auto starts = buffers.Make(std::vector<int32_t>{0});
    const uint16_t half = bf16 ? 0x3f00 : 0x3800;
    auto v = buffers.Make(std::vector<uint16_t>(values, half));
    auto xy = buffers.Make(std::vector<uint16_t>(2 * samples, half));
    auto w = buffers.Make(std::vector<uint16_t>(samples, half));
    auto y = buffers.Make(std::vector<uint16_t>(output, 0));
    auto g = buffers.Make(std::vector<float>(output, 0.125f));
    auto gv = buffers.Make(std::vector<float>(values, 0.f));
    auto gl = buffers.Make(std::vector<float>(2 * samples, 0.f));
    auto gw = buffers.Make(std::vector<float>(samples, 0.f));
    auto geometry = buffers.Make(std::vector<float>(3 * samples, 0.f));
    Check(LaunchMsdaSparseForward(stream, shape, cores, bf16, v, sizes, starts, xy, w, y, nullptr, false, true));
    if (singlePoint) {
        auto lowGrad = buffers.Make(std::vector<uint16_t>(output, half));
        Check(LaunchMsdaGrad(stream, shape, cores, false, bf16, v, sizes, starts, xy, w, lowGrad, gv, gl, gw, nullptr,
                             false, true));
        Check(aclrtSynchronizeStreamWithTimeout(stream, 60000));
        return;
    }
    Check(LaunchMsdaGrad(stream, shape, cores, false, bf16, v, sizes, starts, xy, w, g, gv, gl, gw, geometry, false,
                         true, false, true));
    constexpr size_t guard = 8;
    std::vector<float> guarded(2 * values + 2 * guard, 73.f);
    auto allocation = static_cast<float*>(buffers.Make(guarded));
    auto partial = allocation + guard;
    auto lowLoc = buffers.Make(std::vector<uint16_t>(2 * samples, 0));
    auto lowWeight = buffers.Make(std::vector<uint16_t>(samples, 0));
    Check(LaunchMsdaGrad(stream, shape, cores, false, bf16, v, sizes, starts, xy, w, g, gv, lowLoc, lowWeight, geometry,
                         false, true, false, true, 2, partial, 1 | (2 << 2)));
    Check(aclrtSynchronizeStreamWithTimeout(stream, 60000));
    Check(aclrtMemcpy(guarded.data(), guarded.size() * sizeof(float), allocation, guarded.size() * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < guard; ++i)
        if (guarded[i] != 73.f || guarded[guarded.size() - 1 - i] != 73.f)
            std::abort();
    // 坐标 (0.5, 0.5) 精确命中 3×7 特征图的中心，每个分区的预期梯度可逐元素解析计算。
    for (size_t i = 0; i < 2 * values; ++i) {
        const size_t key = (i % values) / (shape.heads * shape.channels) % shape.keys;
        const size_t part = i / values;
        const size_t queries = shape.queries * (part + 1) / 2 - shape.queries * part / 2;
        const float expected = key == 10 ? 0.0625f * queries * shape.points : 0.f;
        if (guarded[i + guard] != expected)
            std::abort();
    }
}

int main(int argc, char** argv)
{
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    Check(aclInit(nullptr));
    Check(aclrtSetDevice(device));
    int64_t vectorCores = 0;
    Check(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vectorCores));
    if (vectorCores <= 0 || vectorCores > UINT32_MAX)
        return 1;
    aclrtStream stream;
    Check(aclrtCreateStream(&stream));
    for (bool bf16 : {false, true}) {
        RunCached(stream, static_cast<uint32_t>(vectorCores), bf16, false);
        RunCached(stream, static_cast<uint32_t>(vectorCores), bf16, true);
        Run(stream, static_cast<uint32_t>(vectorCores), 5, false, bf16, false, 3, 6, 48, 6);
        Run(stream, static_cast<uint32_t>(vectorCores), 4, false, bf16, false, 3, 12, 64, 8);
        for (int levels : {1, 2, 3, 4}) {
            for (bool packed : {false, true})
                Run(stream, static_cast<uint32_t>(vectorCores), levels, packed, bf16, false);
        }
    }
    // 固定两个核并跨越每核 16 个查询的边界，保留复用和尾块，控制插桩记录量。
    const uint32_t boundaryCores = vectorCores >= 2 ? 2 : 1;
    Run(stream, boundaryCores, 3, false, false, false, boundaryCores * 16 + 7);
    Run(stream, static_cast<uint32_t>(vectorCores), 3, false, false, true);
    RunTiled(stream, static_cast<uint32_t>(vectorCores));
    Check(aclrtDestroyStream(stream));
    Check(aclrtResetDevice(device));
    Check(aclFinalize());
    std::puts("所有设备检查用例已执行完成");
}
