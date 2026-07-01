/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*! \file test_geir_max_pool3d.cpp
 *  \brief Minimal GEIR construction example for MaxPool3D.
 */

#include <cstdint>
#include <vector>

#include "graph/operator.h"

ge::Operator BuildMaxPool3DGeir(const ge::Operator &x)
{
    ge::Operator op("max_pool3d", "MaxPool3d");
    op.SetInput("x", x);
    op.SetAttr("ksize", std::vector<int64_t>{2, 2, 2});
    op.SetAttr("strides", std::vector<int64_t>{1, 1, 1});
    op.SetAttr("padding", std::string("VALID"));
    op.SetAttr("pads", std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    op.SetAttr("dilation", std::vector<int64_t>{1, 1, 1});
    op.SetAttr("ceil_mode", static_cast<int64_t>(0));
    op.SetAttr("data_format", std::string("NDHWC"));
    return op;
}
