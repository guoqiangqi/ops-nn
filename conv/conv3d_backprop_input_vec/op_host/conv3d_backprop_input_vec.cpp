#include "conv3d_backprop_input_vec_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/type_utils.h"
#include <vector>
#include <cmath>
#include <cstdint>

using namespace ge;

namespace ops {

class Conv3dBackpropInputVec : public OpDef {
public:
    explicit Conv3dBackpropInputVec(const char* name) : OpDef(name)
    {
        this->Input("input_size")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("filter")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("out_backprop")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("strides")
            .AttrType(REQUIRED)
            .ListInt({1, 1, 1, 1, 1});
        this->Attr("pads")
            .AttrType(REQUIRED)
            .ListInt({0, 0, 0, 0, 0, 0});
        this->Attr("dilations")
            .AttrType(OPTIONAL)
            .ListInt({1, 1, 1, 1, 1});
        this->Attr("groups")
            .AttrType(OPTIONAL)
            .Int(1);
        this->Attr("data_format")
            .AttrType(OPTIONAL)
            .String("NDHWC");

        this->SetInferShapeFunc(ge::InferShape);
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore()
            .AddConfig("ascend910b")
            .AddConfig("ascend310p");
    }
};

OP_ADD(Conv3dBackpropInputVec);
}

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto filterShape = context->GetInputTensor(1)->GetStorageShape();
    auto outBackpropShape = context->GetInputTensor(2)->GetStorageShape();

    // 判断 data_format
    auto dataFormatAttr = context->GetAttrs()->GetAttr(4);
    bool isNcdhw = false;
    if (dataFormatAttr != nullptr && dataFormatAttr->GetString() == "NCDHW") {
        isNcdhw = true;
    }

    uint32_t batch, gradOutC, gradOutD, gradOutH, gradOutW;
    uint32_t gradInC, gradInD, gradInH, gradInW;

    if (isNcdhw) {
        // NCDHW: [N, C, D, H, W]
        batch = outBackpropShape.GetDim(0);
        gradOutC = outBackpropShape.GetDim(1);
        gradOutD = outBackpropShape.GetDim(2);
        gradOutH = outBackpropShape.GetDim(3);
        gradOutW = outBackpropShape.GetDim(4);
    } else {
        // NDHWC: [N, D, H, W, C]
        batch = outBackpropShape.GetDim(0);
        gradOutD = outBackpropShape.GetDim(1);
        gradOutH = outBackpropShape.GetDim(2);
        gradOutW = outBackpropShape.GetDim(3);
        gradOutC = outBackpropShape.GetDim(4);
    }

    // 从 input_size 常量 Tensor 读取
    auto inputSizeDesc = context->GetInputTensor(0);
    const int64_t* inputSizeData =
        reinterpret_cast<const int64_t*>(inputSizeDesc->GetDataBuffer());
    if (inputSizeData == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (isNcdhw) {
        gradInC = static_cast<uint32_t>(inputSizeData[1]);
        gradInD = static_cast<uint32_t>(inputSizeData[2]);
        gradInH = static_cast<uint32_t>(inputSizeData[3]);
        gradInW = static_cast<uint32_t>(inputSizeData[4]);
    } else {
        gradInD = static_cast<uint32_t>(inputSizeData[1]);
        gradInH = static_cast<uint32_t>(inputSizeData[2]);
        gradInW = static_cast<uint32_t>(inputSizeData[3]);
        gradInC = static_cast<uint32_t>(inputSizeData[4]);
    }

    // filter: [Co, Ci, Dk, Hk, Wk]
    uint32_t inputCo = static_cast<uint32_t>(filterShape.GetDim(0));
    uint32_t kernelD = static_cast<uint32_t>(filterShape.GetDim(2));
    uint32_t kernelH = static_cast<uint32_t>(filterShape.GetDim(3));
    uint32_t kernelW = static_cast<uint32_t>(filterShape.GetDim(4));

    // 属性
    auto stridesAttr = context->GetAttrs()->GetListInt(0);
    uint32_t strideD = stridesAttr->GetData()[1];
    uint32_t strideH = stridesAttr->GetData()[2];
    uint32_t strideW = stridesAttr->GetData()[3];

    auto padsAttr = context->GetAttrs()->GetListInt(1);
    uint32_t padFront = padsAttr->GetData()[0];
    uint32_t padBack  = padsAttr->GetData()[1];
    uint32_t padTop   = padsAttr->GetData()[2];
    uint32_t padBottom= padsAttr->GetData()[3];
    uint32_t padLeft  = padsAttr->GetData()[4];
    uint32_t padRight = padsAttr->GetData()[5];

    auto dilationsAttr = context->GetAttrs()->GetListInt(2);
    uint32_t dilationD = dilationsAttr->GetData()[1];
    uint32_t dilationH = dilationsAttr->GetData()[2];
    uint32_t dilationW = dilationsAttr->GetData()[3];

    // 反向 padding
    int32_t padHDx = static_cast<int32_t>((kernelD - 1) * dilationD) - static_cast<int32_t>(padFront);
    int32_t padTDx = static_cast<int32_t>(gradInD) - static_cast<int32_t>(gradOutD * strideD) + static_cast<int32_t>(padFront);
    int32_t padUDx = static_cast<int32_t>((kernelH - 1) * dilationH) - static_cast<int32_t>(padTop);
    int32_t padDDx = static_cast<int32_t>(gradInH) - static_cast<int32_t>(gradOutH * strideH) + static_cast<int32_t>(padTop);
    int32_t padLDx = static_cast<int32_t>((kernelW - 1) * dilationW) - static_cast<int32_t>(padLeft);
    int32_t padRDx = static_cast<int32_t>(gradInW) - static_cast<int32_t>(gradOutW * strideW) + static_cast<int32_t>(padLeft);
    padDDx = (padDDx + abs(padDDx)) / 2;
    padRDx = (padRDx + abs(padRDx)) / 2;

    // workspace 展开尺寸
    uint32_t gradOutPadD = gradOutD * strideD + padHDx + padTDx;
    uint32_t gradOutPadH = gradOutH * strideH + padUDx + padDDx;
    uint32_t gradOutPadW = gradOutW * strideW + padLDx + padRDx;

    uint32_t dilatedHk = (kernelH - 1) * dilationH + 1;
    uint32_t dilatedWk = (kernelW - 1) * dilationW + 1;

    // 对齐参数
    uint32_t dtypeBytes = 2;
    uint32_t dataPerBlock = 32 / dtypeBytes;
    uint32_t alignedWo = ((gradOutW + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
    uint32_t alignedWoStride = ((gradOutW * strideW + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
    uint32_t alignedDilatedW = ((dilatedWk + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;

    // UB 大小判断
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    uint32_t hwWindowSize = dilatedHk * alignedDilatedW;
    uint32_t ubNeeded = hwWindowSize * dtypeBytes * 3;
    uint32_t useWholeWindow = (ubNeeded <= ubSize / 2) ? 1 : 0;

    // 多核切分
    uint32_t aivNum = platform.GetCoreNumAiv();
    uint32_t blockDim = platform.CalcTschBlockDim(aivNum, 0, aivNum);
    uint32_t totalBlocks = blockDim;
    uint32_t totalTasks = batch * gradInC * gradInD * gradInH * gradInW;
    uint32_t blocksPerCore = (totalTasks + blockDim - 1) / blockDim;

    // TilingData
    Conv3dBackpropInputVecTilingData tilingData;
    tilingData.batch = batch;
    tilingData.gradOutC = gradOutC;
    tilingData.gradOutD = gradOutD;
    tilingData.gradOutH = gradOutH;
    tilingData.gradOutW = gradOutW;
    tilingData.gradInC = gradInC;
    tilingData.gradInD = gradInD;
    tilingData.gradInH = gradInH;
    tilingData.gradInW = gradInW;
    tilingData.kernelD = kernelD;
    tilingData.kernelH = kernelH;
    tilingData.kernelW = kernelW;
    tilingData.inputCo = inputCo;
    tilingData.strideD = strideD;
    tilingData.strideH = strideH;
    tilingData.strideW = strideW;
    tilingData.dilationD = dilationD;
    tilingData.dilationH = dilationH;
    tilingData.dilationW = dilationW;
    tilingData.padFront = padFront;
    tilingData.padBack = padBack;
    tilingData.padTop = padTop;
    tilingData.padBottom = padBottom;
    tilingData.padLeft = padLeft;
    tilingData.padRight = padRight;
    tilingData.padHDx = padHDx;
    tilingData.padTDx = padTDx;
    tilingData.padUDx = padUDx;
    tilingData.padDDx = padDDx;
    tilingData.padLDx = padLDx;
    tilingData.padRDx = padRDx;
    tilingData.gradOutPadD = gradOutPadD;
    tilingData.gradOutPadH = gradOutPadH;
    tilingData.gradOutPadW = gradOutPadW;
    tilingData.dilatedHk = dilatedHk;
    tilingData.dilatedWk = dilatedWk;
    tilingData.dtypeBytes = dtypeBytes;
    tilingData.useWholeWindow = useWholeWindow;
    tilingData.blockDim = blockDim;
    tilingData.blocksPerCore = blocksPerCore;
    tilingData.alignedWo = alignedWo;
    tilingData.alignedWoStride = alignedWoStride;
    tilingData.alignedDilatedW = alignedDilatedW;
    tilingData.dataPerBlock = dataPerBlock;

    context->SetBlockDim(blockDim);

    size_t workspaceSize = batch * gradOutC * gradOutPadD * gradOutPadH * gradOutPadW * dtypeBytes;
    size_t* workspace = context->GetWorkspaceSizes(1);
    workspace[0] = workspaceSize;

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    context->SetTilingKey(1);

    return ge::GRAPH_SUCCESS;
}

}
