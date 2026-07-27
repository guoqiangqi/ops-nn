#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "kvarn_store_tile_k_kernel_tiling_data.h"
#include "tiling_case_executor.h"

namespace {

constexpr int64_t kD128 = 128;
constexpr int64_t kD256 = 256;
constexpr int64_t kGroupWidth = 128;

struct KvarnStoreTileKCompileInfo {};
KvarnStoreTileKCompileInfo g_compile_info;

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t index = 0; index < dims.size(); ++index) {
        shape.MutableOriginShape().SetDim(index, dims[index]);
        shape.MutableStorageShape().SetDim(index, dims[index]);
    }
    return shape;
}

gert::TilingContextPara MakeParams(const std::vector<int64_t>& input_dims, int64_t bits, int64_t sinkhorn_iters)
{
    const gert::StorageShape input_shape = MakeStorageShape(input_dims);
    const int64_t packed_group = bits == 2 ? 32 : 64;
    const int64_t width = input_dims[1];
    const gert::StorageShape q_shape = MakeStorageShape({input_dims[0], width, packed_group});
    const gert::StorageShape matrix_shape = MakeStorageShape({input_dims[0], width});
    const gert::StorageShape row_shape = MakeStorageShape({input_dims[0], kGroupWidth});
    return gert::TilingContextPara(
        "KvarnStoreTileKKernel",
        {{input_shape, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {{q_shape, ge::DT_UINT8, ge::FORMAT_ND},
         {matrix_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
         {matrix_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
         {row_shape, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {{"bits", Ops::NN::AnyValue::CreateFrom<int64_t>(bits)},
         {"sinkhorn_iters", Ops::NN::AnyValue::CreateFrom<int64_t>(sinkhorn_iters)}},
        &g_compile_info,
        64,
        262144,
        4096);
}

template <typename TilingData>
void CheckTiling(const gert::TilingContextPara& params, int64_t bits, int64_t sinkhorn_iters, int64_t tile_count,
                 uint64_t expected_key)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(params, info));
    EXPECT_EQ(info.tilingKey, expected_key);
    EXPECT_EQ(info.blockNum, 64U);
    ASSERT_GE(info.tilingDataSize, sizeof(TilingData));

    const auto* data = reinterpret_cast<const TilingData*>(info.tilingData.get());
    EXPECT_EQ(data->bits, bits);
    EXPECT_EQ(data->sinkhorn_iters, sinkhorn_iters);
    EXPECT_EQ(data->tile_count, tile_count);
    EXPECT_EQ(data->packed_group, bits == 2 ? 32 : 64);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
}

void ExpectTilingFailure(const gert::TilingContextPara& params)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(params, info));
}

uint64_t ExpectedKey(int64_t width)
{
    return width == kD128 ? 0 : 1;
}

}  // namespace

class KvarnStoreTileKTiling : public testing::Test {};

TEST_F(KvarnStoreTileKTiling, SelectsKeyForBothWidthsAndBitWidths)
{
    for (const int64_t width : {kD128, kD256}) {
        for (const int64_t tile_count : {1, 64, 65}) {
            for (const int64_t bits : {2, 4}) {
                auto params = MakeParams({tile_count, width, kGroupWidth}, bits, 16);
                CheckTiling<KvarnStoreTileKKernelTilingData>(params, bits, 16, tile_count, ExpectedKey(width));
            }
        }
    }
}

TEST_F(KvarnStoreTileKTiling, SelectsKeyForZeroAndOneSinkhornIteration)
{
    for (const int64_t width : {kD128, kD256}) {
        for (const int64_t sinkhorn_iters : {0, 1}) {
            auto params = MakeParams({1, width, kGroupWidth}, 2, sinkhorn_iters);
            CheckTiling<KvarnStoreTileKKernelTilingData>(params, 2, sinkhorn_iters, 1, ExpectedKey(width));
        }
    }
}

TEST_F(KvarnStoreTileKTiling, RejectsInvalidShapes)
{
    ExpectTilingFailure(MakeParams({0, kD128, kGroupWidth}, 2, 0));
    ExpectTilingFailure(MakeParams({1, 129, kGroupWidth}, 2, 0));
    ExpectTilingFailure(MakeParams({1, 257, kGroupWidth}, 2, 0));
    ExpectTilingFailure(MakeParams({1, kD128, 127}, 2, 0));
    ExpectTilingFailure(MakeParams({1, kD128}, 2, 0));
    ExpectTilingFailure(MakeParams({static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1,
                                    kD128, kGroupWidth},
                                  2, 0));
}

TEST_F(KvarnStoreTileKTiling, RejectsInvalidAttributes)
{
    for (const int64_t bits : {0, 1, 3, 5}) {
        ExpectTilingFailure(MakeParams({1, kD128, kGroupWidth}, bits, 0));
    }
    ExpectTilingFailure(MakeParams({1, kD256, kGroupWidth}, 4, -1));
    ExpectTilingFailure(MakeParams({1, kD128, kGroupWidth}, 4,
                                   static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1));
}
