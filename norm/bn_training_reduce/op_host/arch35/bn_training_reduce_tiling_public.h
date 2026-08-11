#ifndef BN_TRAINING_REDUCE_TILING_PUBLIC_H_
#define BN_TRAINING_REDUCE_TILING_PUBLIC_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "../../op_kernel/arch35/bn_training_reduce_tiling_data.h"

namespace optiling {

enum class BNTrainingReducePublicStatus : int32_t {
    SUCCESS = 0,
    SHAPE_MISMATCH,
    DTYPE_NOT_SUPPORTED,
    NULL_INPUT,
    TILING_FAILED,
    UNIMPLEMENTED,
};

enum class BNTrainingReducePublicFormat : int32_t {
    NCHW = 0,
    NHWC,
};

enum class BNTrainingReducePublicDType : int32_t {
    FLOAT16 = 0,
    BFLOAT16,
    FLOAT32,
    INT32,
};

enum class BNTrainingReduceEmptyKind : int32_t {
    NORMAL = 0,
    EMPTY_A,
    EMPTY_R,
};

struct BNTrainingReducePublicInputs {
    bool inputPresent = true;
    int32_t rank = 4;
    std::array<int64_t, 4> shape = {1, 1, 1, 1};
    BNTrainingReducePublicFormat format = BNTrainingReducePublicFormat::NCHW;
    BNTrainingReducePublicDType inputDtype = BNTrainingReducePublicDType::FLOAT32;

    int32_t sumRank = 1;
    int64_t sumDim0 = 1;
    BNTrainingReducePublicDType sumDtype = BNTrainingReducePublicDType::FLOAT32;
    int32_t squareSumRank = 1;
    int64_t squareSumDim0 = 1;
    BNTrainingReducePublicDType squareSumDtype = BNTrainingReducePublicDType::FLOAT32;

    int64_t coreNum = 64;
    int64_t ubSize = 253952;
    int64_t blockSize = 32;
    int64_t cacheLineSize = 256;
    int64_t vectorSize = 256;
    size_t systemWorkspaceSize = 0;
};

struct BNTrainingReducePublicResult {
    BNTrainingReducePublicStatus status =
        BNTrainingReducePublicStatus::UNIMPLEMENTED;
    BNTrainingReduceEmptyKind emptyKind =
        BNTrainingReduceEmptyKind::NORMAL;
    int64_t tilingKey = std::numeric_limits<int64_t>::min();
    uint32_t blockDim = std::numeric_limits<uint32_t>::max();
    size_t workspaceSize = std::numeric_limits<size_t>::max();
    int32_t scheduleMode = -1;
    bool ubGatePassed = false;
    bool cacheGatePassed = false;
    BNTrainingReduceTilingData tilingData = {};
};

// Side-effect-free Host Tiling implementation shared by the runtime glue and
// the public TilingUT.
BNTrainingReducePublicResult ComputeBNTrainingReducePublicTiling(
    const BNTrainingReducePublicInputs& inputs);

// Branch-0 Normal Tail-A implementation seam.
BNTrainingReducePublicResult ComputeBNTrainingReduceBranch0Tiling(
    const BNTrainingReducePublicInputs& inputs);

// Branch-1 Group Tail-A implementation seam.
BNTrainingReducePublicResult ComputeBNTrainingReduceBranch1Tiling(
    const BNTrainingReducePublicInputs& inputs);

// Branch-2 Empty implementation seam.
BNTrainingReducePublicResult ComputeBNTrainingReduceBranch2Tiling(
    const BNTrainingReducePublicInputs& inputs);

// Branch-4 Normal Tail-R implementation seam.
BNTrainingReducePublicResult ComputeBNTrainingReduceBranch4Tiling(
    const BNTrainingReducePublicInputs& inputs);

// Branch-5 Group Tail-R implementation seam.
BNTrainingReducePublicResult ComputeBNTrainingReduceBranch5Tiling(
    const BNTrainingReducePublicInputs& inputs);

} // namespace optiling

#endif // BN_TRAINING_REDUCE_TILING_PUBLIC_H_
