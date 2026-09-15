/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#include <vector>
#include "register/op_def_registry.h"

namespace ops {
namespace {
constexpr int32_t DTYPE_COMBINATIONS = 12;
const std::vector<ge::DataType> X_DTYPES = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
const std::vector<ge::DataType> WEIGHT_DTYPES = {
    ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT,
    ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};
const std::vector<ge::DataType> FP8_DTYPES = {
    ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN,
    ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN,
    ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E5M2,
    ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E5M2};
const std::vector<ge::Format> ND_FORMATS(DTYPE_COMBINATIONS, ge::FORMAT_ND);
} // namespace

class SwigluBackwardGroupQuantWithDualAxis : public OpDef {
public:
    explicit SwigluBackwardGroupQuantWithDualAxis(const char* name) : OpDef(name)
    {
        this->Input("grad_y").ParamType(REQUIRED).DataType(X_DTYPES).Format(ND_FORMATS).AutoContiguous();
        this->Input("x").ParamType(REQUIRED).DataType(X_DTYPES).Format(ND_FORMATS).AutoContiguous();
        this->Input("weight").ParamType(OPTIONAL).DataType(WEIGHT_DTYPES).Format(ND_FORMATS).AutoContiguous();
        this->Input("y_origin").ParamType(OPTIONAL).DataType(X_DTYPES).Format(ND_FORMATS).AutoContiguous();
        this->Input("group_index")
            .ParamType(OPTIONAL)
            .DataType(std::vector<ge::DataType>(DTYPE_COMBINATIONS, ge::DT_INT64))
            .Format(ND_FORMATS)
            .AutoContiguous();
        this->Output("y1").ParamType(REQUIRED).DataType(FP8_DTYPES).Format(ND_FORMATS);
        this->Output("scale1")
            .ParamType(REQUIRED)
            .DataType(std::vector<ge::DataType>(DTYPE_COMBINATIONS, ge::DT_FLOAT8_E8M0))
            .Format(ND_FORMATS);
        this->Output("y2").ParamType(REQUIRED).DataType(FP8_DTYPES).Format(ND_FORMATS);
        this->Output("scale2")
            .ParamType(REQUIRED)
            .DataType(std::vector<ge::DataType>(DTYPE_COMBINATIONS, ge::DT_FLOAT8_E8M0))
            .Format(ND_FORMATS);
        this->Output("grad_weight").ParamType(OPTIONAL).DataType(WEIGHT_DTYPES).Format(ND_FORMATS);
        this->Attr("clamp_limit").AttrType(OPTIONAL).Float(-1.0f);
        this->Attr("alpha").AttrType(OPTIONAL).Float(1.0f);
        this->Attr("bias").AttrType(OPTIONAL).Float(0.0f);
        this->Attr("quant_mode").AttrType(OPTIONAL).Int(1);
        this->Attr("dst_type").AttrType(OPTIONAL).Int(36);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "swiglu_backward_group_quant_with_dual_axis");
        this->AICore().AddConfig("ascend950", config);
    }
};

OP_ADD(SwigluBackwardGroupQuantWithDualAxis);
} // namespace ops
