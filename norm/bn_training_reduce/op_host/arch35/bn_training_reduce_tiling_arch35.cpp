#include "bn_training_reduce_tiling_arch35.h"

#include "bn_training_reduce_tiling_public.h"
#include <limits>

#include "op_common/op_host/util/platform_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

#include "../../op_kernel/arch35/bn_training_reduce_struct.h"
#include "../../op_kernel/arch35/bn_training_reduce_tiling_data.h"

namespace optiling {
namespace {

BNTrainingReducePublicDType ConvertDType(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT16:
            return BNTrainingReducePublicDType::FLOAT16;
        case ge::DT_BF16:
            return BNTrainingReducePublicDType::BFLOAT16;
        case ge::DT_FLOAT:
            return BNTrainingReducePublicDType::FLOAT32;
        default:
            return BNTrainingReducePublicDType::INT32;
    }
}

bool NormalizeOutputShape(const gert::Shape& outputShape,
                          int32_t& rank, int64_t& channel)
{
    const size_t outputRank = outputShape.GetDimNum();
    if (outputRank > static_cast<size_t>(
                         std::numeric_limits<int32_t>::max())) {
        return false;
    }

    rank = static_cast<int32_t>(outputRank);
    channel = rank == 1 ? outputShape.GetDim(0) : 0;
    // ACLNN uses an internal NCHW view and squeezes it back to the public
    // one-dimensional (C) output after the AICore launch.
    if (rank == 4 && outputShape.GetDim(0) == 1 &&
        outputShape.GetDim(2) == 1 && outputShape.GetDim(3) == 1) {
        rank = 1;
        channel = outputShape.GetDim(1);
    }
    return true;
}

bool PopulateInterfaceInputs(gert::TilingContext* context,
                             BNTrainingReducePublicInputs& inputs)
{
    const auto* inputShape = context->GetInputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    inputs.inputPresent = inputShape != nullptr && inputDesc != nullptr;
    if (!inputs.inputPresent) {
        return true;
    }

    const auto& xShape = inputShape->GetStorageShape();
    const size_t inputRank = xShape.GetDimNum();
    if (inputRank > static_cast<size_t>(
                        std::numeric_limits<int32_t>::max())) {
        return false;
    }
    inputs.rank = static_cast<int32_t>(inputRank);
    if (inputs.rank == 4) {
        for (size_t i = 0; i < inputs.shape.size(); ++i) {
            inputs.shape[i] = xShape.GetDim(i);
        }
    }
    const ge::Format storageFormat = inputDesc->GetStorageFormat();
    inputs.format =
        storageFormat == ge::FORMAT_NCHW || storageFormat == ge::FORMAT_ND
            ? BNTrainingReducePublicFormat::NCHW
            : BNTrainingReducePublicFormat::NHWC;
    inputs.inputDtype = ConvertDType(inputDesc->GetDataType());

    const auto* sumShape = context->GetOutputShape(0);
    const auto* squareSumShape = context->GetOutputShape(1);
    const auto* sumDesc = context->GetOutputDesc(0);
    const auto* squareSumDesc = context->GetOutputDesc(1);
    if (sumShape == nullptr || squareSumShape == nullptr ||
        sumDesc == nullptr || squareSumDesc == nullptr) {
        return false;
    }

    const auto& sumStorageShape = sumShape->GetStorageShape();
    if (!NormalizeOutputShape(sumStorageShape, inputs.sumRank,
                              inputs.sumDim0)) {
        return false;
    }
    inputs.sumDtype = ConvertDType(sumDesc->GetDataType());
    const auto& squareSumStorageShape = squareSumShape->GetStorageShape();
    if (!NormalizeOutputShape(squareSumStorageShape, inputs.squareSumRank,
                              inputs.squareSumDim0)) {
        return false;
    }
    inputs.squareSumDtype = ConvertDType(squareSumDesc->GetDataType());
    return true;
}

bool PopulatePlatformInputs(gert::TilingContext* context,
                            BNTrainingReducePublicInputs& inputs)
{
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return false;
    }
    const auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    inputs.coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    inputs.ubSize = static_cast<int64_t>(ubSize);
    inputs.blockSize =
        static_cast<int64_t>(Ops::Base::GetUbBlockSize(context));
    inputs.cacheLineSize =
        static_cast<int64_t>(Ops::Base::GetCacheLineSize(context));
    inputs.vectorSize =
        static_cast<int64_t>(Ops::Base::GetVRegSize(context));
    inputs.systemWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    return true;
}

bool IsLegalTilingKey(int64_t tilingKey)
{
    return tilingKey == 0 || tilingKey == 1 || tilingKey == 2 ||
           tilingKey == 4 || tilingKey == 5;
}

} // namespace

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGI(context->GetNodeName(), "Enter TilingFunc");
    BNTrainingReducePublicInputs inputs;
    if (!PopulateInterfaceInputs(context, inputs) ||
        !PopulatePlatformInputs(context, inputs)) {
        return ge::GRAPH_FAILED;
    }
    const BNTrainingReducePublicResult result =
        ComputeBNTrainingReducePublicTiling(inputs);
    if (result.status != BNTrainingReducePublicStatus::SUCCESS ||
        !IsLegalTilingKey(result.tilingKey)) {
        return ge::GRAPH_FAILED;
    }

    auto* tilingData = context->GetTilingData<BNTrainingReduceTilingData>();
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (tilingData == nullptr || workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (result.scheduleMode == 1 &&
        context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(static_cast<uint64_t>(result.tilingKey)) !=
            ge::GRAPH_SUCCESS ||
        context->SetBlockDim(result.blockDim) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    *tilingData = result.tilingData;
    workspaceSizes[0] = result.workspaceSize;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BNTrainingReduce).Tiling(TilingFunc);
} // namespace optiling
