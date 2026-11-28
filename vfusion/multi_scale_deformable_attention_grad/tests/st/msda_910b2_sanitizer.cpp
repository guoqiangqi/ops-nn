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

static void Run(aclrtStream stream, int levels, bool packed, bool bf16, bool general, int queries = 17)
{
    const int keys = levels == 1 ? 63 : 77;
    const int count = queries * 8 * levels * 4;
    const MsdaDimensions shape{1, keys, 8, 32, queries, levels, 4};
    Buffers buffers;
    auto sizes = buffers.Make(levels == 1 ? std::vector<int32_t>{7, 9} : std::vector<int32_t>{7, 9, 3, 4, 1, 2});
    auto starts = buffers.Make(levels == 1 ? std::vector<int32_t>{0} : std::vector<int32_t>{0, 63, 75});
    std::vector<float> coords(2 * count);
    for (size_t i = 0; i < coords.size(); ++i)
        coords[i] = i % 9 == 0 ? -1.f : static_cast<float>(i % 7) * 0.16f;
    auto xy = buffers.Make(coords);
    auto w = buffers.Make(std::vector<float>(count, .75f));
    auto gv = buffers.Make(std::vector<float>(keys * 256, 47.f));
    auto gl = buffers.Make(std::vector<float>(count * 2, 47.f));
    auto gw = buffers.Make(std::vector<float>(count, 47.f));
    if (general) {
        auto v = buffers.Make(std::vector<float>(keys * 256, 1.f));
        auto g = buffers.Make(std::vector<float>(queries * 256, .5f));
        auto y = buffers.Make(std::vector<float>(queries * 256, 47.f));
        Check(LaunchMsdaGeneral(stream, shape, false, v, sizes, starts, xy, w, nullptr, y, nullptr, nullptr));
        Check(LaunchMsdaGeneral(stream, shape, true, v, sizes, starts, xy, w, g, gv, gl, gw));
    } else {
        auto v = buffers.Make(std::vector<uint16_t>(keys * 256, bf16 ? 0x3f80 : 0x3c00));
        auto g = buffers.Make(std::vector<uint16_t>(queries * 256, bf16 ? 0x3f00 : 0x3800));
        auto y = buffers.Make(std::vector<uint16_t>(queries * 256, 0));
        auto geometry = buffers.Make(std::vector<float>(3 * count, 47.f));
        if (levels == 3 && !packed)
            Check(LaunchMsdaSparseForward(stream, shape, bf16, v, sizes, starts, xy, w, y, geometry));
        Check(LaunchMsdaGrad(stream, shape, packed, bf16, v, sizes, starts, xy, w, g, gv, gl, gw, geometry));
    }
    Check(aclrtSynchronizeStream(stream));
}

int main(int argc, char** argv)
{
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    Check(aclInit(nullptr));
    Check(aclrtSetDevice(device));
    aclrtStream stream;
    Check(aclrtCreateStream(&stream));
    for (bool bf16 : {false, true}) {
        for (int levels : {1, 3}) {
            for (bool packed : {false, true})
                Run(stream, levels, packed, bf16, false);
        }
    }
    // 48 个核各完成 16 个查询后再次分配，覆盖跨块复用和最后一个不完整块。
    Run(stream, 3, false, false, false, 48 * 16 + 7);
    Run(stream, 3, false, false, true);
    Check(aclrtDestroyStream(stream));
    Check(aclrtResetDevice(device));
    Check(aclFinalize());
    std::puts("所有设备检查用例已执行完成");
}
