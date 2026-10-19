// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Instantiates the PRODUCTION store helper; checks descriptors/row ownership
// with host arrays and an instrumented Tensor API, not device execution.
#include "blaze/gemm/tile/arch35/situ_l0c_to_ub.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>

int main()
{
    using namespace asc::te;
    constexpr uint64_t HALF_FLOATS = 128 * 1024 / sizeof(float);
    constexpr uint64_t HALF_BF16 = 32 * 1024 / sizeof(uint16_t);
    constexpr uint16_t POISON = 0x7fc1;
    // Independent bit-level explanation of the prologue's 1/64 factor.
    const float fp4[] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0.0f, -.5, -1, -1.5, -2, -3, -4, -6};
    auto decodeFp8 = [](uint8_t code) {
        const int exponent = (code >> 3) & 15;
        const int mantissa = code & 7;
        const float magnitude = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -9) :
            std::ldexp(1.0f + mantissa / 8.0f, exponent - 7);
        return (code & 128) ? -magnitude : magnitude;
    };
    for (uint16_t packed = 0; packed < 256; ++packed) {
        for (unsigned shift : {0U, 4U}) {
            const uint8_t nibble = (packed >> shift) & 15;
            const uint8_t expanded = ((nibble & 8) << 4) | ((nibble & 7) << 2);
            assert(decodeFp8(expanded) * 64.0f == fp4[nibble]);
        }
    }
    uint64_t configurations = 0;
    for (uint64_t m = 1; m <= 256; ++m) {
        for (uint64_t n : {32UL, 64UL, 96UL, 128UL, 160UL, 192UL, 224UL, 256UL}) {
            if (n > 128 && m > 128) {
                continue; // Wide tiles are selected only with baseM=128.
            }
            std::vector<float> l0c(2 * HALF_FLOATS, -999.0f);
            std::array<std::vector<uint16_t>, 2> ub = {
                std::vector<uint16_t>(2 * HALF_BF16, POISON),
                std::vector<uint16_t>(2 * HALF_BF16, POISON)};
            const uint64_t strideM = (m + 15) / 16 * 16;
            stores.clear();
            for (uint64_t half = 0; half != 2; ++half) {
                Tensor<float> src{{l0c.data(), nullptr}, m, n, 0, strideM, half * HALF_FLOATS, true};
                Tensor<uint16_t> dst{{ub[0].data(), ub[1].data()}, m, n, n, 0, half * HALF_BF16, false};
                for (uint64_t row = 0; row < m; ++row) {
                    for (uint64_t col = 0; col < n; ++col) {
                        l0c[src.index(row, col)] = static_cast<float>(half * 70001 + row * 137 + col) / 37.0f - 500.0f;
                    }
                }
                Blaze::Gemm::Tile::CopySituL0cToUb(dst, src, m, n);
                const uint64_t firstRows = (m + 1) / 2;
                for (uint8_t sub = 0; sub != 2; ++sub) {
                    const uint64_t rows = sub == 0 ? firstRows : m / 2;
                    for (uint64_t row = 0; row < rows; ++row) {
                        for (uint64_t col = 0; col < n; ++col) {
                            const auto expected = bf16_rne(l0c[src.index(row + sub * firstRows, col)] * 64.0f);
                            assert(ub[sub][half * HALF_BF16 + row * n + col] == expected);
                        }
                    }
                    // No even-M padding, empty-AIV writes, or row-tail stores.
                    assert(std::all_of(ub[sub].begin() + half * HALF_BF16 + rows * n,
                                       ub[sub].begin() + (half + 1) * HALF_BF16,
                                       [](uint16_t value) { return value == POISON; }));
                }
            }
            assert(stores.size() == (m == 1 ? 2 : 4));
            for (const auto& store : stores) {
                assert(store.srcStrideM == strideM);
                assert(store.quantBits == 0x42800000ULL);
                assert(store.rows == (store.sub == 0 ? (m + 1) / 2 : m / 2));
                assert(store.srcOffset % HALF_FLOATS == (store.sub == 0 ? 0 : (m + 1) / 2 * 16));
                assert(store.srcOffset * sizeof(float) % 64 == 0);
            }
            ++configurations;
        }
    }
    // Negative regression: the former instruction combination is rejected.
    float source[256] = {};
    uint16_t output[32] = {};
    Tensor<float> src{{source, nullptr}, 1, 32, 0, 16, 0, true};
    Tensor<uint16_t> dst{{output, output}, 1, 32, 32, 0, 0, false};
    CopyAtom old;
    old.dual_dst_ctl = 1;
    bool rejected = false;
    try { copy(old, dst, src); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    std::cout << "PASS: " << configurations << " production single-target store configurations; "
                 "both L0C halves, odd-M/empty AIV, N96/N192/N256, parent stride and x64-before-BF16 mapping; "
                 "512 FP4 nibble mappings; old dual-target conversion rejected "
                 "(host contract, NOT NPU execution)\n";
}
