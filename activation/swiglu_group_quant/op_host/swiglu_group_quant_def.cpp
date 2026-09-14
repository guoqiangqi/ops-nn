/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#include "register/op_def_registry.h"

#include <vector>

namespace ops {
namespace {
constexpr float DEFAULT_CLAMP_LIMIT = -1.0f;
constexpr float DEFAULT_DST_TYPE_MAX = 15.0f;
constexpr uint32_t SWIGLU_GROUP_QUANT_VERSION_TWO = 2;
constexpr int64_t LEGACY_DIM_SENTINEL = -2;
constexpr float DEFAULT_V2_ALPHA = 1.702f;
constexpr float DEFAULT_V2_BIAS = 1.0f;
} // namespace

class SwigluGroupQuant : public OpDef {
public:
    explicit SwigluGroupQuant(const char* name) : OpDef(name)
    {
        // The first 15 tuples are the unchanged V1 registrations. The final 16
        // tuples add FP16/BF16 weights only for the V2 mode-1 dtype matrix.
        const std::vector<ge::DataType> xTypes{
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16,
            ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16};
        const std::vector<ge::DataType> weightTypes{
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16};
        const std::vector<ge::DataType> indexTypes(xTypes.size(), ge::DT_INT64);
        const std::vector<ge::DataType> floatTypes(xTypes.size(), ge::DT_FLOAT);
        const std::vector<ge::DataType> yTypes{
            ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E5M2,
            ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E5M2,
            ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT4_E1M2,
            ge::DT_HIFLOAT8, ge::DT_HIFLOAT8, ge::DT_HIFLOAT8,
            ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN,
            ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E5M2,
            ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E2M1,
            ge::DT_FLOAT4_E1M2, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT4_E1M2};
        const std::vector<ge::DataType> scaleTypes{
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0,
            ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0,
            ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0,
            ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0,
            ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0};
        const std::vector<ge::Format> formats(xTypes.size(), ge::FORMAT_ND);

        this->Input("x").ParamType(REQUIRED).DataType(xTypes).Format(formats).UnknownShapeFormat(formats);
        this->Input("weight").ParamType(OPTIONAL).DataType(weightTypes).Format(formats).UnknownShapeFormat(formats);
        this->Input("group_index").ParamType(OPTIONAL).DataType(indexTypes).Format(formats).UnknownShapeFormat(formats);
        this->Input("scale").ParamType(OPTIONAL).DataType(floatTypes).Format(formats).UnknownShapeFormat(formats);
        this->Output("y").ParamType(REQUIRED).DataType(yTypes).Format(formats).UnknownShapeFormat(formats);
        this->Output("y_scale").ParamType(REQUIRED).DataType(scaleTypes).Format(formats).UnknownShapeFormat(formats);
        this->Output("y_origin").ParamType(REQUIRED).DataType(xTypes).Format(formats).UnknownShapeFormat(formats);

        this->Attr("dst_type").AttrType(OPTIONAL).Int(ge::DT_FLOAT8_E4M3FN);
        this->Attr("quant_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("block_size").AttrType(OPTIONAL).Int(0);
        this->Attr("round_scale").AttrType(OPTIONAL).Bool(false);
        this->Attr("clamp_limit").AttrType(OPTIONAL).Float(DEFAULT_CLAMP_LIMIT);
        this->Attr("dst_type_max").AttrType(OPTIONAL).Float(DEFAULT_DST_TYPE_MAX);
        this->Attr("output_origin").AttrType(OPTIONAL).Bool(false);
        // Old ACLNN calls receive the schema default. V2 callers explicitly pass
        // dim=-1, which is also the Host-side version discriminator.
        this->Attr("dim").AttrType(OPTIONAL).Version(SWIGLU_GROUP_QUANT_VERSION_TWO).Int(LEGACY_DIM_SENTINEL);
        this->Attr("alpha").AttrType(OPTIONAL).Version(SWIGLU_GROUP_QUANT_VERSION_TWO).Float(DEFAULT_V2_ALPHA);
        this->Attr("bias").AttrType(OPTIONAL).Version(SWIGLU_GROUP_QUANT_VERSION_TWO).Float(DEFAULT_V2_BIAS);
        this->Attr("interleaved").AttrType(OPTIONAL).Version(SWIGLU_GROUP_QUANT_VERSION_TWO).Bool(false);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "swiglu_group_quant");
        this->AICore().AddConfig("ascend950", aicoreConfig);
        this->AICore().AddConfig("ascend350", aicoreConfig);
    }
};

OP_ADD(SwigluGroupQuant);
} // namespace ops
