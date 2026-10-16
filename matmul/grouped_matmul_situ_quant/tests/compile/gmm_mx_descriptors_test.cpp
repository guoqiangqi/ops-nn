// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#include "../perf/csrc/gmm_mx_descriptors.h"
#include <cassert>
#include <iostream>

int main()
{
    unsigned cases = 0;
    for (int64_t e : {1, 2, 14, 28}) {
        for (int64_t k : {256, 512, 3584}) {
            for (int64_t n : {64, 128, 256, 6144}) {
                const auto d = gmsq_reference::MakeMxDescriptors(e, k, n);
                assert(d.weightView == std::vector<int64_t>({e, k, n}));
                // Actual CANN IsTransposeLastTwoDims detection.
                assert(d.weightStrides[1] == 1 && d.weightStrides[2] == k);
                assert(d.weightStrides[0] == k * n);
                int64_t weightElements = 1;
                for (auto value : d.weightStorage) {
                    weightElements *= value;
                }
                assert(weightElements == e * k * n);
                assert(d.scaleBView == std::vector<int64_t>({e, k / 64, n, 2}));
                // Actual CANN IsTransposeForMxShape detection.
                assert(d.scaleBStrides[3] == 1 && d.scaleBStrides[1] == 2);
                assert(d.scaleBStrides[2] == d.scaleBView[1] * 2);
                for (int64_t group : {int64_t(0), k / 64 - 1}) {
                    for (int64_t col : {int64_t(0), n - 1}) {
                        for (int64_t lane : {0, 1}) {
                            const auto viewOffset = group * d.scaleBStrides[1] +
                                                    col * d.scaleBStrides[2] + lane;
                            const auto storageOffset = (col * (k / 64) + group) * 2 + lane;
                            assert(viewOffset == storageOffset);
                        }
                    }
                }
                ++cases;
            }
        }
    }
    std::cout << "PASS: " << cases << " reference MX descriptors, transpose and byte offsets\n";
}
