/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file pp_matmul_w8a8_default.h
 * \brief
 */
#ifndef __OP_HOST_PP_MATMUL_W8A8_DEFAULT_H__
#define __OP_HOST_PP_MATMUL_W8A8_DEFAULT_H__

#include "register/op_def_registry.h"
#include "pp_matmul_w8a8_info.h"

namespace optiling {
namespace pp_matmul_w8a8 {

class PpMatmulW8A8Default{
public:
    explicit PpMatmulW8A8Default(gert::TilingContext* context) : context_(context) {}
    ~PpMatmulW8A8Default() {}

    bool GetMatMulInfo();
    bool GetHardwareInfo();
    bool GetBestKernel();
    bool GetMatMulTilingData();
    ge::graphStatus DoTiling();
    void PrintTiling();
    ge::graphStatus PostTiling();
    gert::TilingContext *context_ = nullptr;
    MatMulInfo matMulInfo_;
    PpMatmulW8A8DefaultTilingData ppmatmulw8a8DefaultTilingData_;
    HardwareInfo hardwareInfo_;
    uint64_t kernelKey_;
};
}
}
#endif
