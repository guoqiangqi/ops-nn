/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file masked_fill_range_def.cpp
 * \brief MaskedFillRange 算子的定义
 *
 * 区间条件填充算子：对 x 沿 axis 维将每一行的 [start, end) 左闭右开区间替换
 * 为 value，多轮按顺序覆盖。kernel 由 PyPTO DSL（op_kernel/masked_fill_range.py）
 * 编写，经 enable_pypto_kernel 接入。
 */

#include "register/op_def_registry.h"

namespace ops {
/*!
 * \brief MaskedFillRange 算子类定义
 *
 * 支持的数据类型: FLOAT / FLOAT16 / INT32 / INT8（x/value/y 三者一致）
 * 支持的格式: ND（1D/2D/3D）
 *
 * dtype 槽位对齐：ops-info 导出要求同一算子所有输入/输出的 dtype 条目数一致
 * （ascendc_bin_param_build.py 按条目序号组合 dtype 变体，条目数不一致时
 * opbuild 会丢弃全部 input/output 的 dtype/format 行，导致 bin 生成脚本
 * IndexError）。参照 arg_max_grad：x/value/y 为 4 组，start/end 恒 int32，
 * 重复 4 条 INT32 补齐槽位。
 */
class MaskedFillRange : public OpDef {
public:
    explicit MaskedFillRange(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("start")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("end")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("value")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("axis").AttrType(REQUIRED).Int();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            // opFile.value 必须与 PyPTO kernel 文件名(op_kernel/masked_fill_range.py)
            // 以及 enable_pypto_kernel(masked_fill_range) 保持一致
            .ExtendCfgInfo("opFile.value", "masked_fill_range");
        // 芯片隔离：仅注册 ascend950（PyPTO arch a5/dav_3510）。A2/A3
        // （ascend910b/ascend910_93，arch22）无本算子的 PyPTO 实现，不注册，
        // 其构建/运行不受影响。
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(MaskedFillRange); // 注册算子到算子信息库
} // namespace ops
