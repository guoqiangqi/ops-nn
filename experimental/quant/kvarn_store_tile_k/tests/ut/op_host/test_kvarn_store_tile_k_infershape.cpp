#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "infershape_case_executor.h"

namespace {

using gert::InfershapeContextPara;

constexpr int64_t kD128 = 128;
constexpr int64_t kD256 = 256;
constexpr int64_t kGroupWidth = 128;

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

std::vector<InfershapeContextPara::OpAttr> MakeAttrs(int64_t bits, int64_t sinkhorn_iters)
{
    return {
        {"bits", Ops::NN::AnyValue::CreateFrom<int64_t>(bits)},
        {"sinkhorn_iters", Ops::NN::AnyValue::CreateFrom<int64_t>(sinkhorn_iters)},
    };
}

InfershapeContextPara MakeParams(const std::vector<int64_t>& input_dims, int64_t bits, int64_t sinkhorn_iters)
{
    const gert::StorageShape input_shape = MakeStorageShape(input_dims);
    const gert::StorageShape empty_shape = MakeStorageShape({});
    return InfershapeContextPara(
        "KvarnStoreTileKKernel",
        {{input_shape, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {{empty_shape, ge::DT_UINT8, ge::FORMAT_ND},
         {empty_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
         {empty_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
         {empty_shape, ge::DT_FLOAT16, ge::FORMAT_ND}},
        MakeAttrs(bits, sinkhorn_iters));
}

std::vector<std::vector<int64_t>> ExpectedShapes(int64_t tile_count, int64_t width, int64_t bits)
{
    const int64_t packed_group = bits == 2 ? 32 : 64;
    return {{tile_count, width, packed_group},
            {tile_count, width},
            {tile_count, width},
            {tile_count, kGroupWidth}};
}

}  // namespace

class KvarnStoreTileKInfershape : public testing::Test {};

TEST_F(KvarnStoreTileKInfershape, ValidWidthsTileCountsAndBitWidths)
{
    for (const int64_t width : {kD128, kD256}) {
        for (const int64_t tile_count : {1, 64, 65}) {
            for (const int64_t bits : {2, 4}) {
                auto params = MakeParams({tile_count, width, kGroupWidth}, bits, 16);
                ExecuteTestCase(params, ge::GRAPH_SUCCESS, ExpectedShapes(tile_count, width, bits));
            }
        }
    }
}

TEST_F(KvarnStoreTileKInfershape, DynamicTileCountIsPreserved)
{
    for (const int64_t width : {kD128, kD256}) {
        auto params = MakeParams({-1, width, kGroupWidth}, 2, 0);
        ExecuteTestCase(params, ge::GRAPH_SUCCESS, ExpectedShapes(-1, width, 2));
    }
}

TEST_F(KvarnStoreTileKInfershape, AcceptsZeroAndOneSinkhornIteration)
{
    for (const int64_t width : {kD128, kD256}) {
        for (const int64_t sinkhorn_iters : {0, 1}) {
            auto params = MakeParams({1, width, kGroupWidth}, 2, sinkhorn_iters);
            ExecuteTestCase(params, ge::GRAPH_SUCCESS, ExpectedShapes(1, width, 2));
        }
    }
}

TEST_F(KvarnStoreTileKInfershape, RejectsInvalidInputShapes)
{
    const std::vector<std::vector<int64_t>> cases = {
        {0, kD128, kGroupWidth},
        {1, 129, kGroupWidth},
        {1, 257, kGroupWidth},
        {1, kD128, 127},
        {1, kD128},
    };
    for (const auto& input_dims : cases) {
        auto params = MakeParams(input_dims, 2, 0);
        ExecuteTestCase(params, ge::GRAPH_FAILED);
    }
}

TEST_F(KvarnStoreTileKInfershape, RejectsInvalidAttributes)
{
    for (const int64_t bits : {0, 1, 3, 5}) {
        auto params = MakeParams({1, kD128, kGroupWidth}, bits, 0);
        ExecuteTestCase(params, ge::GRAPH_FAILED);
    }

    auto negative_iters = MakeParams({1, kD256, kGroupWidth}, 4, -1);
    ExecuteTestCase(negative_iters, ge::GRAPH_FAILED);
}
