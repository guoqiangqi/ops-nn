#include "log/log.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/sigmoid_cross_entropy_with_logits_grad_v2_tiling_data.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdio>

namespace optiling {

const uint32_t BLOCK_DIM = 8;     // 默认开启 8 个核
const uint32_t UB_SIZE = 248 * 1024; // 假设 UB 大小
struct SigmoidCrossEntropyWithLogitsGradV2CompileInfo {};
static ge::graphStatus TilingParseForSigmoidCrossEntropyWithLogitsGradV2([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus SigmoidCrossEntropyWithLogitsGradV2TilingFunc(gert::TilingContext* context)
{
    OP_LOGE(context, "XXXXXX-SigmoidCrossEntropyWithLogitsGradV2context-XXXXXX\n");
    fprintf(stderr, "XXXXXX-SigmoidCrossEntropyWithLogitsGradV2err-XXXXXX\n");
    fprintf(stdout, "XXXXXX-SigmoidCrossEntropyWithLogitsGradV2output-XXXXXX\n");
    fflush(stdout);

    SigmoidGradTilingData tiling;
    
    // 1. 获取主输入 shape 信息
    const gert::StorageShape* x1_shape = context->GetInputShape(0);
    uint32_t totalLength = x1_shape->GetOriginShape().GetShapeSize();
    
    // 2. 基础切分策略
    context->SetBlockDim(BLOCK_DIM);
    uint32_t dataPerCore = (totalLength + BLOCK_DIM - 1) / BLOCK_DIM;
    uint32_t tileLength = 128;
    uint32_t tileNum = (dataPerCore + tileLength - 1) / tileLength;

    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);
    tiling.set_tileLength(tileLength);

    // 3. 计算 Reduction 系数
    const char* reduction_str = context->GetAttrs()->GetAttrPointer<char>(0);
    float globalScale = 1.0f;
    if (reduction_str != nullptr && std::string(reduction_str) == "mean") {
        globalScale = 1.0f / static_cast<float>(totalLength);
    }
    tiling.set_globalScale(globalScale);

    // 4. 处理可选输入 & 广播模式
    const gert::StorageShape* weight_shape = context->GetOptionalInputShape(3);
    if (weight_shape != nullptr) {
        tiling.set_has_weight(1);
        uint32_t w_size = weight_shape->GetOriginShape().GetShapeSize();
        if (w_size == 1) {
            tiling.set_bcast_mode_weight(1);
            tiling.set_bcast_vec_len_weight(1);
        } else if (w_size < totalLength) {
            tiling.set_bcast_mode_weight(2);
            tiling.set_bcast_vec_len_weight(w_size);
        } else {
            tiling.set_bcast_mode_weight(0);
            tiling.set_bcast_vec_len_weight(totalLength);
        }
    } else {
        tiling.set_has_weight(0);
        tiling.set_bcast_mode_weight(0);
        tiling.set_bcast_vec_len_weight(0);
    }

    const gert::StorageShape* pos_w_shape = context->GetOptionalInputShape(4);
    if (pos_w_shape != nullptr) {
        tiling.set_has_pos_weight(1);
        uint32_t pw_size = pos_w_shape->GetOriginShape().GetShapeSize();
        if (pw_size == 1) {
            tiling.set_bcast_mode_pos(1);
            tiling.set_bcast_vec_len_pos(1);
        } else if (pw_size < totalLength) {
            tiling.set_bcast_mode_pos(2);
            tiling.set_bcast_vec_len_pos(pw_size);
        } else {
            tiling.set_bcast_mode_pos(0);
            tiling.set_bcast_vec_len_pos(totalLength);
        }
    } else {
        tiling.set_has_pos_weight(0);
        tiling.set_bcast_mode_pos(0);
        tiling.set_bcast_vec_len_pos(0);
    }

    // 设置数据类型枚举
    auto input_dtype = context->GetInputDesc(0)->GetDataType();
    if (input_dtype == ge::DT_FLOAT) tiling.set_dtype_enum(1);
    else if (input_dtype == ge::DT_BF16) tiling.set_dtype_enum(2);
    else tiling.set_dtype_enum(0);

        OP_LOGI(context,
            "SigmoidGradV2 tiling: total=%u tileNum=%u tileLen=%u scale=%f has_weight=%u has_pos_weight=%u "
            "bcast_mode_weight=%u bcast_vec_len_weight=%u bcast_mode_pos=%u bcast_vec_len_pos=%u dtype=%u",
            totalLength, tileNum, tileLength, globalScale, tiling.get_has_weight(), tiling.get_has_pos_weight(),
            tiling.get_bcast_mode_weight(), tiling.get_bcast_vec_len_weight(),
            tiling.get_bcast_mode_pos(), tiling.get_bcast_vec_len_pos(), tiling.get_dtype_enum());

    // 5. 序列化
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogitsGradV2)
    .Tiling(SigmoidCrossEntropyWithLogitsGradV2TilingFunc)
    .TilingParse<SigmoidCrossEntropyWithLogitsGradV2CompileInfo>(TilingParseForSigmoidCrossEntropyWithLogitsGradV2);

} // namespace optiling