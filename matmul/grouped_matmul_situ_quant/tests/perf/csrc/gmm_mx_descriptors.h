// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>
#include <vector>

namespace gmsq_reference {
struct MxDescriptors {
    std::vector<int64_t> weightView, weightStrides, weightStorage;
    std::vector<int64_t> scaleBView, scaleBStrides, scaleBStorage;
};

inline MxDescriptors MakeMxDescriptors(int64_t e, int64_t k, int64_t n)
{
    // CANN MX A8W4 WeightNz requires transposeWeight=true. View [E,K,N]
    // is the transpose of dense [E,N,K]; the physical NZ bytes are unchanged.
    // scaleB likewise exposes [E,K/64,N,2] over [E,N,K/64,2] storage.
    return {{e, k, n}, {k * n, 1, k}, {e, k / 32, n / 16, 16, 32},
            {e, k / 64, n, 2}, {n * k / 32, 2, k / 32, 1}, {e, n, k / 64, 2}};
}
} // namespace gmsq_reference
