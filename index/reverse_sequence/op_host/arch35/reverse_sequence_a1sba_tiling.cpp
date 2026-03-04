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
 * \file reverse_sequence_a1sba_tiling.cpp
 * \brief
 */

#include "reverse_sequence_a1sba_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"
#include "error_util.h"
#include "index/reverse_sequence/op_kernel/arch35/reverse_sequence_struct.h"

using namespace AscendC;
using namespace ge;

namespace optiling
{
using namespace ReverseSequence;

static constexpr int64_t SPLIT_DIM_A1 = 4;
static constexpr int64_t SIMT_THRESHOLD = 128;
static constexpr int64_t DIM_A = 3;
static constexpr int64_t SBA_RESVERVED_SIZE = 131072; // 128k
static constexpr int64_t TYPE_A1SBA = 9;

bool ReverseSequenceA1SBATiling::IsCapable()
{
    OP_LOGD("ReverseSequenceA1SBATiling::IsCapable begin");
    if (inputData_.comBineType != TYPE_A1SBA) {
        return false;
    }
    InitializationVars();
    DoUBTiling();
    if (inputData_.inputDim[DIM_A] * inputData_.xDtypeSize < SIMT_THRESHOLD) {
        // A轴太小的离散场景不处理；SBA能全载的除外
        if (splitMode_ == SPLIT_DIM_A1) {
            return true;
        }
        return false;
    }
    return true;
}

// todo:调整传入SBA、A1SBA两个模板需要的参数。
void ReverseSequenceA1SBATiling::InitializationVars()
{
    OP_LOGD("ReverseSequenceA1SBATiling::InitializationVars begin");
    oneBlockNum_ = Ops::Base::GetUbBlockSize(context_) / inputData_.xDtypeSize;
    availableUb_ = ubSize_ / inputData_.xDtypeSize;
    sbaResvervedNum_ = SBA_RESVERVED_SIZE / inputData_.xDtypeSize;
}

REGISTER_TILING_TEMPLATE("ReverseSequence", ReverseSequenceA1SBATiling, 4);

}  // namespace optiling