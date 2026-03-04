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
 * \file avg_pool_common_nhwc_small_kernel_tiling.h
 * \brief
 */

#ifndef REVERSE_SEQUENCE_BSA_TILING_H_
#define REVERSE_SEQUENCE_BSA_TILING_H_

#pragma once
#include "reverse_sequence_a1sba_tiling.h"
#include "reverse_sequence_tiling_common.h"

namespace optiling
{

using Ops::NN::Optiling::ReverseSequenceA1SBATiling;

class ReverseSequenceSBATiling : public ReverseSequenceA1SBATiling
{
public:
    explicit ReverseSequenceSBATiling(gert::TilingContext* context) : ReverseSequenceA1SBATiling(context)
    {
    }

    ~ReverseSequenceSBATiling() override
    {
    }

protected:
    bool IsCapable() override;
};

} // namespace optiling
#endif // REVERSE_SEQUENCE_BSA_TILING_H_