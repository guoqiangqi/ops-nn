/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#include "register/op_def_registry.h"
namespace ops {
template<class C>
static void Ports(C& c, std::initializer_list<ge::DataType> values,
    std::initializer_list<ge::DataType> indices, std::initializer_list<ge::Format> formats)
{
    for (const auto* name : {"gradOutput", "self"})
        c.Input(name).ParamType(REQUIRED).DataType(values).Format(formats).UnknownShapeFormat(formats).AutoContiguous();
    c.Input("indices").ParamType(REQUIRED).DataType(indices).Format(formats).UnknownShapeFormat(formats).AutoContiguous();
    c.Output("gradInput").ParamType(REQUIRED).DataType(values).Format(formats).UnknownShapeFormat(formats).AutoContiguous();
}
static void Configure(OpAICoreConfig& c)
{
    c.DynamicCompileStaticFlag(true).DynamicFormatFlag(false).DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(false)
        .ExtendCfgInfo("opFile.value", "max_pool2d_with_mask_backward");
}
class MaxPool2dWithMaskBackward : public OpDef {
public:
    explicit MaxPool2dWithMaskBackward(const char* name) : OpDef(name)
    {
        Ports(*this, {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16},
            {ge::DT_INT8, ge::DT_INT8, ge::DT_INT8}, {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("kernelSize").AttrType(REQUIRED).ListInt();
        this->Attr("stride").AttrType(REQUIRED).ListInt();
        this->Attr("padding").AttrType(REQUIRED).ListInt();
        this->Attr("dilation").AttrType(REQUIRED).ListInt();
        this->Attr("ceilMode").AttrType(OPTIONAL).Bool(false);
        OpAICoreConfig a2, p310;
        Configure(a2); Configure(p310);
        Ports(p310, {ge::DT_FLOAT, ge::DT_FLOAT16}, {ge::DT_INT8, ge::DT_INT8}, {ge::FORMAT_ND, ge::FORMAT_ND});
        this->AICore().AddConfig("ascend910b", a2).AddConfig("ascend310p", p310);
    }
};
OP_ADD(MaxPool2dWithMaskBackward);
}
