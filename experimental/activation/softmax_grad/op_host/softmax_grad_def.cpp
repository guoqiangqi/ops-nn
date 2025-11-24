/**
 * SoftmaxGrad op definition (host side), aligned with TBE softmax_grad spec.
 */

#include "register/op_def_registry.h"
#include <vector>

namespace ops {
class SoftmaxGrad : public OpDef
{
public:
    explicit SoftmaxGrad(const char* name) : OpDef(name)
    {
        // ==== 输入 0: softmax（前向输出） ====
        // 对齐 TBE softmax_grad.op_select_format:
        //   datatype="float16,float16,float16,float16,float,float,float,float,
        //             bfloat16,bfloat16,bfloat16,bfloat16"
        //   format  ="NC1HWC0,ND,NDC1HWC0,FRACTAL_NZ,NC1HWC0,ND,NDC1HWC0,FRACTAL_NZ,
        //             NC1HWC0,ND,NDC1HWC0,FRACTAL_NZ"
        this->Input("softmax")
            .ParamType(REQUIRED)
            .DataType({
                ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,
                ge::DT_BF16,    ge::DT_BF16,    ge::DT_BF16,    ge::DT_BF16
            })
            .Format({
                ge::FORMAT_NC1HWC0, ge::FORMAT_ND, ge::FORMAT_NDC1HWC0, ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_NC1HWC0, ge::FORMAT_ND, ge::FORMAT_NDC1HWC0, ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_NC1HWC0, ge::FORMAT_ND, ge::FORMAT_NDC1HWC0, ge::FORMAT_FRACTAL_NZ
            })
            // unknown shape 下，TBE 退化成 ND 三路；这里简化为只支持 ND
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // ==== 输入 1: grad_softmax（上游对 softmax 输出的梯度） ====
        this->Input("grad_softmax")
            .ParamType(REQUIRED)
            .DataType({
                ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,
                ge::DT_BF16,    ge::DT_BF16,    ge::DT_BF16,    ge::DT_BF16
            })
            .Format({
                ge::FORMAT_NC1HWC0, ge::FORMAT_ND, ge::FORMAT_NDC1HWC0, ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_NC1HWC0, ge::FORMAT_ND, ge::FORMAT_NDC1HWC0, ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_NC1HWC0, ge::FORMAT_ND, ge::FORMAT_NDC1HWC0, ge::FORMAT_FRACTAL_NZ
            })
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // ==== 输出 0: grad_x（对 softmax 输入的梯度） ====
        this->Output("grad_x")
            .ParamType(REQUIRED)
            .DataType({
                ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,
                ge::DT_BF16,    ge::DT_BF16,    ge::DT_BF16,    ge::DT_BF16
            })
            .Format({
                ge::FORMAT_NC1HWC0, ge::FORMAT_ND, ge::FORMAT_NDC1HWC0, ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_NC1HWC0, ge::FORMAT_ND, ge::FORMAT_NDC1HWC0, ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_NC1HWC0, ge::FORMAT_ND, ge::FORMAT_NDC1HWC0, ge::FORMAT_FRACTAL_NZ
            })
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // ==== 属性: axes（列表，可选，默认 [-1]） ====
        // ==== 属性: axes（列表，可选，默认 [-1]） ====
        this->Attr("axes")
            .AttrType(OPTIONAL)                        // 可选属性
            .ListInt(std::vector<int64_t>{-1});        // 数据类型 = ListInt，默认值 = [-1]


        // ==== AICore 配置 ====
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)      // 按 JSON: dynamicFormat=true
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)   // JSON: precision_reduce=false
            // 内核入口文件 softmax_grad.cpp（Ascend C）
            .ExtendCfgInfo("opFile.value", "softmax_grad");
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

OP_ADD(SoftmaxGrad);
} // namespace ops
