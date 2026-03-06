#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

static constexpr int64_t IDX_PREDICT = 0;    // predict输入索引
static constexpr int64_t IDX_LABEL = 1;      // label输入索引
static constexpr int64_t IDX_DOUT = 2;       // dout输入索引
static constexpr int64_t IDX_GRADIENT = 0;   // gradient输出索引

static ge::graphStatus InferDataTypeSmoothL1LossGradV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeSmoothL1LossGradV2");

    // 获取predict输入的数据类型
    ge::DataType predictDtype = context->GetInputDataType(IDX_PREDICT);
    
    // 获取label输入的数据类型
    ge::DataType labelDtype = context->GetInputDataType(IDX_LABEL);
    
    // 获取dout输入的数据类型
    ge::DataType doutDtype = context->GetInputDataType(IDX_DOUT);
    
    // 检查三个输入的数据类型是否一致
    if (predictDtype != labelDtype || predictDtype != doutDtype) {
        OP_LOGE(context->GetNodeName(), 
                "All inputs must have the same data type. predict: %d, label: %d, dout: %d",
                static_cast<int>(predictDtype), 
                static_cast<int>(labelDtype), 
                static_cast<int>(doutDtype));
        return GRAPH_FAILED;
    }
    
    // 检查数据类型是否受支持
    if (predictDtype != DT_FLOAT16 && predictDtype != DT_FLOAT && predictDtype != DT_BF16) {
        OP_LOGE(context->GetNodeName(), 
                "Unsupported data type: %d. Supported types are DT_FLOAT16, DT_FLOAT, DT_BF16",
                static_cast<int>(predictDtype));
        return GRAPH_FAILED;
    }
    
    // 设置输出的dtype，与输入一致
    context->SetOutputDataType(IDX_GRADIENT, predictDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeSmoothL1LossGradV2");
    return GRAPH_SUCCESS;
}

IMPL_OP(SmoothL1LossGradV2).InferDataType(InferDataTypeSmoothL1LossGradV2);

} // namespace ops