#include "register/op_def_registry.h"

namespace ops {
class AveragePooling2dCustom : public OpDef {
public:
    explicit AveragePooling2dCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("kernel_size").Int();
        this->Attr("stride").Int();
        this->Attr("padding").Int();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "average_pooling2d_custom_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(AveragePooling2dCustom);
} // namespace ops
