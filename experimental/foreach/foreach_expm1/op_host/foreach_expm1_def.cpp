/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

/*!
 * \file foreach_expm1_def.cpp
 * \brief ForeachExpm1 OpDef with INT16/INT8/UINT8 support
 */

#include "../../foreach_utils/op_host/foreach_proto_utils.h"

namespace ops {
class ForeachExpm1 : public OpDef {
public:
    explicit ForeachExpm1(const char* name) : OpDef(name)
    {
        std::vector<ge::DataType> tensor_dtype_list = {
            ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
            ge::DT_INT16, ge::DT_INT8, ge::DT_UINT8
        };
        std::vector<ge::Format> format_list(tensor_dtype_list.size(), ge::FORMAT_ND);
        this->Input("x")
            .ParamType(DYNAMIC)
            .DataType(tensor_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list)
            .AutoContiguous();
        this->Output("y")
            .ParamType(DYNAMIC)
            .DataType(tensor_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list)
            .AutoContiguous();
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(ForeachExpm1);
} // namespace ops