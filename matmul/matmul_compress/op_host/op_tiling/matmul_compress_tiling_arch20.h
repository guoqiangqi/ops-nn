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
 * \file matmul_compress_tiling_arch20.h
 * \brief
 */
#ifndef __OP_HOST_MATMUL_COMPRESS_TILING_ARCH20_H__
#define __OP_HOST_MATMUL_COMPRESS_TILING_ARCH20_H__

#include "register/op_def_registry.h"
#include "../../../transpose_batch_mat_mul/op_host/op_tiling/pp_matmul_default.h"
#include "../../op_kernel/matmul_compress_tiling_data.h"

namespace optiling {
namespace matmul_compress {

class MatmulCompressArch20{
public:
    explicit MatmulCompressArch20(gert::TilingContext* context) 
        : context_(context),
          tiling_(context),
          params_(tiling_.matMulInfo_),
          hwInfo_(tiling_.hardwareInfo_),
          tilingData_(tiling_.ppMatmulDefaultTilingData_)
    {}
    ~MatmulCompressArch20() = default;

    bool GetMatMulInfo();
    bool GetTilingKey();
    bool GetMatMulTilingData();
    ge::graphStatus DoTiling();
    void PrintTiling();
    ge::graphStatus PostTiling();
    gert::TilingContext *context_ = nullptr;

private:
    uint64_t tilingKey_{0};
    MatmulCompressTilingDataArch20 matmulCompressTilingDataArch20_{};
    pp_matmul::PpMatMulDefault tiling_;
    pp_matmul::MatMulInfo& params_;
    pp_matmul::HardwareInfo& hwInfo_;
    pp_matmul::PpMatmulDefaultTilingData& tilingData_;
};
}
}
#endif
