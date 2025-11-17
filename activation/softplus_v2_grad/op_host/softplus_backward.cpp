#include "softplus_backward_tiling.h"
#include "register/op_def_registry.h"
#include "graph/utils/type_utils.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
    const uint32_t BLOCK_SIZE = 32;
    const uint32_t BUFFER_NUM = 2;
    const uint32_t UB_DATA_NUMBER = 16;

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    SoftplusBackwardTilingData tiling;
    
    uint64_t ubSize;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    auto coreNum = ascendcPlatform.GetCoreNum();
    auto socVersion = ascendcPlatform.GetSocVersion();
    auto dataType = context->GetInputDesc(0)->GetDataType(); // gradOutput数据类型
    
    // BF16仅支持特定芯片
    if (dataType == ge::DT_BF16) {
        bool supportBf16 = (socVersion == platform_ascendc::SocVersion::ASCEND910B || 
                           socVersion == platform_ascendc::SocVersion::ASCEND310B);
        if (!supportBf16) {
            return ge::GRAPH_FAILED;
        }
    }

    uint64_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    if (inputNum == 0) {
        return ge::GRAPH_FAILED;
    }

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    
    // 设置数据类型标识
    uint32_t dataTypeFlag = 0;
    if (dataType == ge::DT_FLOAT16) {
        dataTypeFlag = 0; // float16
    } else if (dataType == ge::DT_FLOAT) {
        dataTypeFlag = 1; // float32
    } else if (dataType == ge::DT_BF16) {
        dataTypeFlag = 2; // bfloat16
    }

    // 计算UB可容纳的元素数
    uint64_t ubElementCapacity = ubSize / sizeof(float);
    uint32_t tileBlockNum = (ubElementCapacity / BLOCK_SIZE / BUFFER_NUM) / UB_DATA_NUMBER;
    uint32_t tileDataNum = tileBlockNum * BLOCK_SIZE;

    // 输入数据按BLOCK_SIZE对齐
    uint64_t inputLengthAlgin32 = ((inputNum + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;

    // 核心数限制
    if (tileDataNum >= inputNum) {
        coreNum = 1;
    } else {
        coreNum = (coreNum < inputLengthAlgin32 / BLOCK_SIZE) ? coreNum : inputLengthAlgin32 / BLOCK_SIZE;
    }

    if (BLOCK_SIZE == 0 || coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    // 计算每个Core的Block分配
    uint64_t everyCoreInputBlockNum = inputLengthAlgin32 / BLOCK_SIZE / coreNum;
    uint64_t tailBlockNum = (inputLengthAlgin32 / BLOCK_SIZE) % coreNum;

    // 小核数据计算
    uint64_t smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE;
    uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint64_t finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    uint64_t smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;
    
    uint32_t smallprocessDataNum_computes = (((tileDataNum * sizeof(float) + 256 - 1) / 256) * 256) / sizeof(float);
    uint32_t tailsmallprocessDataNum_computes = (((smallTailDataNum * sizeof(float) + 256 - 1) / 256) * 256) / sizeof(float);

    // 大核数据计算
    everyCoreInputBlockNum += 1;
    uint64_t bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE;
    uint64_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint64_t finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
    uint64_t bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;
    
    uint32_t bigprocessDataNum_computes = (((tileDataNum * sizeof(float) + 256 - 1) / 256) * 256) / sizeof(float);
    uint32_t tailbigprocessDataNum_computes = (((bigTailDataNum * sizeof(float) + 256 - 1) / 256) * 256) / sizeof(float);

    // 填充Tiling参数
    tiling.set_dataType(dataTypeFlag);
    tiling.set_typeLength(typeLength);
    tiling.set_smallCoreDataNum((uint32_t)smallCoreDataNum);
    tiling.set_bigCoreDataNum((uint32_t)bigCoreDataNum);
    tiling.set_tileDataNum((uint32_t)tileDataNum);
    tiling.set_smallTailDataNum((uint32_t)smallTailDataNum);
    tiling.set_bigTailDataNum((uint32_t)bigTailDataNum);
    tiling.set_finalSmallTileNum((uint32_t)finalSmallTileNum);
    tiling.set_finalBigTileNum((uint32_t)finalBigTileNum);
    tiling.set_tailBlockNum((uint32_t)tailBlockNum);
    tiling.set_bigprocessDataNum_computes(bigprocessDataNum_computes);
    tiling.set_smallprocessDataNum_computes(smallprocessDataNum_computes);
    tiling.set_tailbigprocessDataNum_computes(tailbigprocessDataNum_computes);
    tiling.set_tailsmallprocessDataNum_computes(tailsmallprocessDataNum_computes);
    
    context->SetBlockDim(coreNum);

    // 获取SoftplusBackward算子属性
    float beta = 1.0f;
    float threshold = 20.0f;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* beta_ptr = attrs->GetFloat(0);
        if (beta_ptr != nullptr) beta = *beta_ptr;
        const float* threshold_ptr = attrs->GetFloat(1);
        if (threshold_ptr != nullptr) threshold = *threshold_ptr;
    }
    tiling.set_beta(beta);
    tiling.set_threshold(threshold);
    
    // 保存Tiling数据
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), 
                       context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    
    // 工作区大小
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
const auto inputDataType = context->GetInputDataType(0);
context->SetOutputDataType(0, inputDataType);
return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class SoftplusBackward : public OpDef {
public:
    explicit SoftplusBackward(const char* name) : OpDef(name)
    {
        this->Input("gradOutput")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("gradInput")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("beta").AttrType(OPTIONAL).Float(1.0);
        this->Attr("threshold").AttrType(OPTIONAL).Float(20.0);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(SoftplusBackward);
}
