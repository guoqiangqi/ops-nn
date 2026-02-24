/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mhc_sinkhorn.h
 * \brief
 */

#ifndef ASCENDC_MHC_SINKHORN_H
#define ASCENDC_MHC_SINKHORN_H

#include "kernel_operator.h"
#include "mhc_sinkhorn_struct.h"

namespace MhcSinkhorn {
using namespace AscendC;

class MhcSinkhorn
{
public:
    __aicore__ inline MhcSinkhorn(TPipe& pipe, const SparseToDenseTilingData& tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(
        GM_ADDR h_res, GM_ADDR y, GM_ADDR norm_out, GM_ADDR sum_out, GM_ADDR tiling);
    __aicore__ inline void Process();

private:

private:

};


__aicore__ inline void MhcSinkhorn::Init(
    GM_ADDR h_res, GM_ADDR y, GM_ADDR norm_out, GM_ADDR sum_out, GM_ADDR tiling)
{

}


__aicore__ inline void MhcSinkhorn::Process()
{


}


} // namespace SparseToDense

#endif