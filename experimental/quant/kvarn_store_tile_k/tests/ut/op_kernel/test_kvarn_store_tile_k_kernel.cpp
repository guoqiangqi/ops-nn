#include <cstddef>
#include <cstdint>
#include <cstring>

#include "gtest/gtest.h"
#include "kernel_operator.h"
#include "tikicpulib.h"

#include "../../../op_kernel/kvarn_store_tile_k_kernel.cpp"

namespace {

constexpr int32_t kD128 = 128;
constexpr int32_t kD256 = 256;
constexpr int32_t kGroupWidth = 128;
constexpr uint32_t kBlockDim = 64;
constexpr size_t kWorkspaceBytes = 16 * 1024 * 1024;

size_t CountChanged(const uint8_t* data, size_t size, uint8_t sentinel)
{
    size_t changed = 0;
    for (size_t index = 0; index < size; ++index) {
        changed += data[index] != sentinel;
    }
    return changed;
}

template <uint32_t widthMode>
void RunKernelCase(int32_t width, int32_t bits, int32_t tile_count, int32_t sinkhorn_iters)
{
    const int32_t packed_group = bits == 2 ? 32 : 64;
    const size_t input_bytes = static_cast<size_t>(tile_count) * width * kGroupWidth * sizeof(half);
    const size_t packed_bytes = static_cast<size_t>(tile_count) * width * packed_group;
    const size_t matrix_bytes = static_cast<size_t>(tile_count) * width * sizeof(half);
    const size_t row_output_bytes = static_cast<size_t>(tile_count) * kGroupWidth * sizeof(half);

    auto* input = static_cast<uint8_t*>(AscendC::GmAlloc(input_bytes));
    auto* packed = static_cast<uint8_t*>(AscendC::GmAlloc(packed_bytes));
    auto* s_col = static_cast<uint8_t*>(AscendC::GmAlloc(matrix_bytes));
    auto* zp = static_cast<uint8_t*>(AscendC::GmAlloc(matrix_bytes));
    auto* s_row = static_cast<uint8_t*>(AscendC::GmAlloc(row_output_bytes));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(kWorkspaceBytes));
    auto* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(KvarnStoreTileKKernelTilingData)));

    ASSERT_NE(input, nullptr);
    ASSERT_NE(packed, nullptr);
    ASSERT_NE(s_col, nullptr);
    ASSERT_NE(zp, nullptr);
    ASSERT_NE(s_row, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    auto* input_values = reinterpret_cast<half*>(input);
    for (size_t index = 0; index < static_cast<size_t>(tile_count) * width * kGroupWidth; ++index) {
        input_values[index] = static_cast<half>(static_cast<float>(index % 31) * 0.0625f - 1.0f);
    }
    constexpr uint8_t kSentinel = 0xA5;
    std::memset(packed, kSentinel, packed_bytes);
    std::memset(s_col, kSentinel, matrix_bytes);
    std::memset(zp, kSentinel, matrix_bytes);
    std::memset(s_row, kSentinel, row_output_bytes);
    std::memset(workspace, 0, kWorkspaceBytes);

    auto* tiling_data = reinterpret_cast<KvarnStoreTileKKernelTilingData*>(tiling);
    tiling_data->bits = bits;
    tiling_data->sinkhorn_iters = sinkhorn_iters;
    tiling_data->tile_count = tile_count;
    tiling_data->packed_group = packed_group;

    auto kernel = [](GM_ADDR k_tile_rotated, GM_ADDR q_packed, GM_ADDR s_col_k, GM_ADDR zp_k, GM_ADDR s_row_k,
                     GM_ADDR workspace_addr, GM_ADDR tiling_addr) {
        ::kvarn_store_tile_k_kernel<widthMode>(k_tile_rotated, q_packed, s_col_k, zp_k, s_row_k, workspace_addr,
                                              tiling_addr);
    };

    ICPU_SET_TILING_KEY(widthMode);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, kBlockDim, input, packed, s_col, zp, s_row, workspace, tiling);

    EXPECT_GT(CountChanged(packed, packed_bytes, kSentinel), 0U);
    EXPECT_GT(CountChanged(s_col, matrix_bytes, kSentinel), 0U);
    EXPECT_GT(CountChanged(zp, matrix_bytes, kSentinel), 0U);
    EXPECT_GT(CountChanged(s_row, row_output_bytes, kSentinel), 0U);

    AscendC::GmFree(input);
    AscendC::GmFree(packed);
    AscendC::GmFree(s_col);
    AscendC::GmFree(zp);
    AscendC::GmFree(s_row);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

void RunKernelCaseForWidth(int32_t width, int32_t bits, int32_t tile_count, int32_t sinkhorn_iters)
{
    if (width == kD128) {
        RunKernelCase<KVARN_STORE_TILE_K_D128>(width, bits, tile_count, sinkhorn_iters);
    } else {
        RunKernelCase<KVARN_STORE_TILE_K_D256>(width, bits, tile_count, sinkhorn_iters);
    }
}

}  // namespace

class KvarnStoreTileKKernelTest : public testing::Test {};

TEST_F(KvarnStoreTileKKernelTest, LaunchesForBothWidthsAndBitWidths)
{
    for (const int32_t width : {kD128, kD256}) {
        for (const int32_t bits : {2, 4}) {
            RunKernelCaseForWidth(width, bits, 1, 0);
        }
    }
}

TEST_F(KvarnStoreTileKKernelTest, LaunchesAcrossMultipleTilesWithSinkhorn)
{
    for (const int32_t width : {kD128, kD256}) {
        RunKernelCaseForWidth(width, 2, 65, 1);
    }
}
