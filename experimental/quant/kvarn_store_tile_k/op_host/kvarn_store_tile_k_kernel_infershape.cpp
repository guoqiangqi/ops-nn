#include <cstdint>

#include "register/op_impl_registry.h"

namespace {

constexpr int64_t kGroupCountForTwoBits = 32;
constexpr int64_t kGroupCountForFourBits = 64;
constexpr int64_t kInputGroupWidth = 128;
constexpr int64_t kD128 = 128;
constexpr int64_t kD256 = 256;

bool SetShape(gert::Shape* shape, int64_t tile_count, int64_t width, int64_t packed_group)
{
    if (shape == nullptr) {
        return false;
    }
    shape->SetDimNum(3);
    shape->SetDim(0, tile_count);
    shape->SetDim(1, width);
    shape->SetDim(2, packed_group);
    return true;
}

bool SetMatrixShape(gert::Shape* shape, int64_t tile_count, int64_t width)
{
    if (shape == nullptr) {
        return false;
    }
    shape->SetDimNum(2);
    shape->SetDim(0, tile_count);
    shape->SetDim(1, width);
    return true;
}

}  // namespace

namespace ge {

static graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape* input_shape = context->GetInputShape(0);
    if (input_shape == nullptr) {
        return GRAPH_FAILED;
    }
    const auto& input = *input_shape;
    if (input.GetDimNum() != 3 ||
        (input.GetDim(1) != kD128 && input.GetDim(1) != kD256) ||
        input.GetDim(2) != kInputGroupWidth) {
        return GRAPH_FAILED;
    }
    // -1 is retained for a dynamic tile-count dimension; zero-sized work is
    // not supported by the device kernel.
    const int64_t tile_count = input.GetDim(0);
    if (tile_count == 0 || tile_count < -1) {
        return GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return GRAPH_FAILED;
    }
    const int64_t* bits_ptr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* sinkhorn_iters_ptr = attrs->GetAttrPointer<int64_t>(1);
    if (bits_ptr == nullptr || sinkhorn_iters_ptr == nullptr) {
        return GRAPH_FAILED;
    }
    if ((*bits_ptr != 2 && *bits_ptr != 4) || *sinkhorn_iters_ptr < 0) {
        return GRAPH_FAILED;
    }
    const int64_t width = input.GetDim(1);
    const int64_t packed_group = *bits_ptr == 2 ? kGroupCountForTwoBits : kGroupCountForFourBits;
    return SetShape(context->GetOutputShape(0), tile_count, width, packed_group) &&
                   SetMatrixShape(context->GetOutputShape(1), tile_count, width) &&
                   SetMatrixShape(context->GetOutputShape(2), tile_count, width) &&
                   SetMatrixShape(context->GetOutputShape(3), tile_count, 128)
               ? GRAPH_SUCCESS
               : GRAPH_FAILED;
}

IMPL_OP_INFERSHAPE(KvarnStoreTileKKernel).InferShape(InferShape);

}  // namespace ge
