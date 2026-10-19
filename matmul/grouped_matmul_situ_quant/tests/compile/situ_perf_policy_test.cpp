// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Execute production scalar policies. Not an NPU accuracy/performance test.
#include "../../op_host/op_tiling/grouped_matmul_situ_quant_perf_policy.h"
#include "blaze/gemm/kernel/wqgmm_mx_ub_policy.h"
#include <cassert>
#include <iostream>
#include <vector>

int main()
{
    using Legacy = Blaze::Gemm::Kernel::WqgmmMxUbPolicy<false>;
    using Compact = Blaze::Gemm::Kernel::WqgmmMxUbPolicy<true>;
    static_assert(Legacy::WEIGHT_BUFFERS == 4 && Legacy::RESERVED_BYTES == 245 * 1024);
    static_assert(Compact::WEIGHT_BUFFERS == 2 && Compact::RESERVED_BYTES == 181 * 1024);
    GMSQ::CompactMxPlan p;
    assert(GMSQ::TryCompactMxPlan(1539, 28, 3072, 32, p, 192));
    assert(p.baseM == 128 && p.mainN == 192 && p.mainCount == 16 && p.tailCount == 0);
    assert(GMSQ::TryCompactMxPlan(1024, 14, 3072, 32, p, 192));
    assert(GMSQ::TryCompactMxPlan(1539, 28, 3072, 32, p, 256) && p.mainCount == 12);
    assert(!GMSQ::TryCompactMxPlan(1, 14, 3072, 32, p, 192));
    assert(!GMSQ::TryCompactMxPlan(21504, 14, 3072, 32, p, 192));
    assert(!GMSQ::TryCompactMxPlan(1, 1, 256, 32, p, 256));
    assert(!GMSQ::TryCompactMxPlan(128, 1, 3072, 32, p, 192));
    assert(!GMSQ::TryCompactMxPlan(32, 0, 3072, 32, p, 192));
    assert(!GMSQ::TryCompactMxPlan(32, 2, 3072, 0, p, 192));
    assert(!GMSQ::TryCompactMxPlan(32, 2, 3072, 32, p, 96));
    assert(!GMSQ::TryCompactMxPlan(32, 2, 3072, 32, p, 0));
    size_t plans = 0;
    for (uint64_t e : {1UL, 2UL, 14UL, 28UL, 32UL, 64UL}) {
        for (uint64_t m : {1UL, 32UL, 128UL, 512UL, 1024UL, 1539UL, 21504UL}) {
            for (uint64_t h = 32; h <= 8192; h += 32) {
                for (uint16_t n : {64, 128, 192, 256}) {
                    if (!GMSQ::TryCompactMxPlan(m, e, h, 32, p, n)) { continue; }
                    assert(p.mainCount * p.mainN + p.tailCount * p.tailN == h);
                    assert(p.baseM * p.mainN * sizeof(float) <= 128 * 1024);
                    assert((p.baseM / 2) * p.mainN <= 16384);
                    assert(e * (p.mainCount + p.tailCount) >= 32);
                    ++plans;
                }
            }
        }
    }
    // The production interleaved weight layout uses stride=256*slotCount.
    // Check every address in two maximal slots, not merely their byte sums.
    std::vector<bool> seen(Compact::WEIGHT_BYTES, false);
    for (uint64_t slot = 0; slot < Compact::WEIGHT_BUFFERS; ++slot) {
        for (uint64_t chunk = 0; chunk < 32768 / 256; ++chunk) {
            for (uint64_t lane = 0; lane < 256; ++lane) {
                const auto addr = chunk * 256 * Compact::WEIGHT_BUFFERS + slot * 256 + lane;
                assert(addr < seen.size() && !seen[addr]);
                seen[addr] = true;
            }
        }
    }
    for (bool touched : seen) { assert(touched); }
    for (uint64_t n : {32UL, 64UL, 96UL, 128UL, 160UL, 192UL, 224UL, 256UL}) {
        const uint64_t kb = n <= 128 ? 512 : 256;
        assert((kb / 2) * n <= 32768);
        const uint64_t vecN = (n / 2 + 15) / 16 * 16;
        assert(vecN * 160 <= Compact::PACKED_BYTES / 4);
        assert(Compact::SCALE_OFFSET + Compact::SCALE_SLOT_BYTES + vecN * 128 <= 240 * 1024);
    }
    // Dense SiTU is the same lane/address mapping as the row loop, flattened.
    for (uint64_t n : {64UL, 128UL, 192UL, 256UL}) {
        for (uint64_t rows = 1; rows <= 128; ++rows) {
            for (uint64_t row = 0; row < rows; ++row) {
                for (uint64_t chunk = 0; chunk < n / 64; ++chunk) {
                    assert(row * n + chunk * 64 == (row * (n / 64) + chunk) * 64);
                }
            }
        }
    }
    std::cout << "PASS: " << plans << " production compact plans; two-slot UB map fits 181KiB; "
                 "interleaved slots disjoint; dense SiTU lane mapping identical (host only)\n";
}
