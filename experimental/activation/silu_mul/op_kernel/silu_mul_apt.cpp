/*
 * Copyright (c) 2025 联通（广东）产业互联网有限公司.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file silu_mul_apt.cpp
 * \brief Kernel entry for SiluMul Arch35 (Ascend 950)
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/silu_mul_tiling_struct.h"
#include "arch35/silu_mul.h"

using namespace AscendC;
using namespace SiluMul;

extern "C" __global__ __aicore__ void silu_mul(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(__CCE_UT_TEST__) || defined(KERNELUT)
    // UT (tikicpulib CPU-simulation) mode: the device-side tiling macros
    // (REGISTER_TILING_DEFAULT / GET_TILING_DATA_WITH_STRUCT) are unavailable.
    // Read the plain POD struct straight from the tiling pointer.
    SiluMulArch35TilingData tilingData;
    (void)memcpy(&tilingData, tiling, sizeof(SiluMulArch35TilingData));
    GM_ADDR userWs = nullptr;
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SiluMulArch35TilingData);
    GET_TILING_DATA_WITH_STRUCT(SiluMulArch35TilingData, tilingData, tiling);
    GM_ADDR userWs = AscendC::GetUserWorkspace(workspace);
#endif

    if (TILING_KEY_IS(0)) {
        SiluMulND<DTYPE_X> op;
        op.Init(x, y, z, userWs, &tilingData);
        op.Process();
    }
}