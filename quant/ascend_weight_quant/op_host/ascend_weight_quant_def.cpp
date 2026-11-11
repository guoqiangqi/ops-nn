/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ascend_weight_quant_def.cpp
 * \brief AscendWeightQuant op 定义（opFile=Null 的图处理算子，无 kernel 实现）。
 *
 * 对照 canndev 老定义（aic-ascend950-ops-info.ini 条目与 op_proto/inc/quantize_ops.h 的
 * REG_OP(AscendWeightQuant)）：x/offset 为 int8 HWCN 必选输入，y 为 int8 HWCN
 * 输出，dst_type 为可选 int 属性（默认 DT_INT8）。
 *
 * 注册方式与 quant/ 下已迁移的兄弟算子一致，无条件接入（canndev REG_OP 仍在期间
 * legacy/nn 双条目为无害过渡态，与 AscendQuant 族迁移路径相同）。注意不要在
 * def.cpp 内加预处理宏门控：configure 期 npu_op_code_gen 的独立编译不继承目录级
 * add_definitions，宏门控会使注册体被裁空、ops-info 生成丢失。
 * y 的 dtype 与 canndev 实际发布的 ini 条目严格一致（仅 int8；REG_OP 的
 * TensorType{DT_INT8, DT_INT4} 属 IR 层宽松声明，且 op_def 多组 DataType 按
 * 输入签名匹配组合，x/offset 两组合输入相同会使 int4 组合不可达）。 */
#include "register/op_def_registry.h"

namespace ops {
// (int8, int8) -> int8 两组 dtype 组合（y 仅 int8，见文件头与 canndev ini 条目对齐说明）
class AscendWeightQuant : public OpDef {
public:
    explicit AscendWeightQuant(const char* name) : OpDef(name)
    {
        OpAICoreConfig config;
        config.Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_HWCN, ge::FORMAT_HWCN})
            .UnknownShapeFormat({ge::FORMAT_HWCN, ge::FORMAT_HWCN});
        config.Input("offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_HWCN, ge::FORMAT_HWCN})
            .UnknownShapeFormat({ge::FORMAT_HWCN, ge::FORMAT_HWCN});
        config.Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_HWCN, ge::FORMAT_HWCN})
            .UnknownShapeFormat({ge::FORMAT_HWCN, ge::FORMAT_HWCN});
        this->Attr("dst_type").AttrType(OPTIONAL).Int(ge::DT_INT8);

        config.DynamicCompileStaticFlag(false)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(false)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "Null");
        this->AICore().AddConfig("ascend950", config);
        this->AICore().AddConfig("ascend960dt", config);
        this->AICore().AddConfig("ascend960pr", config);
    }
};

OP_ADD(AscendWeightQuant);
} // namespace ops
