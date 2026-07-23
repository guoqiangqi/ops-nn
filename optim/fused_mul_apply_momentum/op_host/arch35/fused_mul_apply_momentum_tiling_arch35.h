/**
 * FusedMulApplyMomentum Tiling header for arch35
 */
#pragma once
#include <vector>
#include <cstdint>
#include <string>
#include <sstream>
#include "graph/utils/type_utils.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"
#include "optim/fused_mul_apply_momentum/op_kernel/arch35/fused_mul_apply_momentum_tiling_struct.h"

namespace optiling {

struct FusedMulApplyMomentumCompileInfo {
    uint64_t ubSize = 0;
    uint64_t coreNum = 0;
};

class FusedMulApplyMomentumTiling {
public:
    FusedMulApplyMomentumTiling(gert::TilingContext* ctx);
    ge::graphStatus RunTiling();

private:
    ge::graphStatus GetShapeInfo();
    template<int64_t R>
    ge::graphStatus DoTilingAndSet();

    gert::TilingContext* ctx_;
    std::vector<std::vector<int64_t>> raw_input_shapes_;
    std::vector<std::vector<int64_t>> raw_output_shapes_;
    std::vector<int64_t> max_bro_shape_;
    std::vector<std::vector<int64_t>> normal_input_shapes_;
    std::vector<std::vector<int64_t>> normal_output_shapes_;
    int64_t rank_ = 0;
    int64_t dtype_size_ = 4;
};

} // namespace optiling
