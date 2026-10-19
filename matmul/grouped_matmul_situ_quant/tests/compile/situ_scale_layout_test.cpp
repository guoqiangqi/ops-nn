// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Execute the production scalar layout helper on the host. No SIMD emulation.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

#include "blaze/epilogue/tile/arch35/situ_mx_scale_layout.h"

static bool CheckCoverage(uint32_t fullWidth, const std::vector<uint32_t>& pattern)
{
    const uint32_t storageColumns = (fullWidth + 63U) / 64U * 2U;
    std::vector<uint32_t> writers(storageColumns, 0);
    uint32_t offset = 0;
    size_t tile = 0;
    while (offset < fullWidth) {
        const uint32_t width = std::min(pattern[tile++ % pattern.size()], fullWidth - offset);
        const uint32_t scaleOffset = offset / 32U;
        const uint32_t count = Blaze::Epilogue::Tile::SituMxScaleCopyColumns(fullWidth, width, scaleOffset);
        const uint32_t ubColumns = (width + 63U) / 64U * 2U;
        // The production epilogue explicitly initializes the extra final pad
        // byte when it is not already present in the quantized UB row.
        if (count > ubColumns + 1U || scaleOffset + count > storageColumns) {
            return false;
        }
        for (uint32_t col = scaleOffset; col < scaleOffset + count; ++col) {
            ++writers[col];
        }
        offset += width;
    }
    return std::all_of(writers.begin(), writers.end(), [](uint32_t count) { return count == 1U; });
}

int main()
{
    // Demonstrate the former error: the first A5 N96 tile padded its three
    // scales to four, overlapping the next tile whose scale offset is three.
    const uint32_t formerCopyCount = (96U + 63U) / 64U * 2U;
    if (formerCopyCount <= 96U / 32U ||
        Blaze::Epilogue::Tile::SituMxScaleCopyColumns(3072U, 96U, 0U) != 3U ||
        Blaze::Epilogue::Tile::SituMxScaleCopyColumns(32U, 32U, 0U) != 2U) {
        return 1;
    }
    size_t layouts = 0;
    const std::vector<std::vector<uint32_t>> patterns = {
        {32}, {64}, {96}, {128}, {192}, {256}, {96, 32, 128, 64}, {256, 224, 192, 160, 32}};
    for (uint32_t fullWidth = 32; fullWidth <= 6144; fullWidth += 32) {
        for (const auto& pattern : patterns) {
            if (!CheckCoverage(fullWidth, pattern)) {
                std::cerr << "FAIL: scale ownership for output width=" << fullWidth << '\n';
                return 1;
            }
            ++layouts;
        }
    }
    std::cout << "PASS: " << layouts
              << " scale layouts have exactly one writer per output byte, including A5 N96 tiles and row padding.\n";
}
