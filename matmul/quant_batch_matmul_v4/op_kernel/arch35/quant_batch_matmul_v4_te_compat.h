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
 * \file quant_batch_matmul_v4_te_compat.h
 * \brief snake-style tensor API compat shim for toolchains that only provide
 *        the CamelCase AscendC::Te namespace (e.g. CANN 9.1.0).
 *
 * The ops-nn master kernels are written against the snake-style \`asc::te\`
 * tensor API. When the installed toolchain does not provide it natively, this
 * header maps the snake-style names onto the equivalent AscendC::Te types.
 * Toolchains that natively provide \`asc::te\` can drop this header.
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "tensor_api/tensor.h"

#if !defined(QUANT_BATCH_MATMUL_V4_TE_COMPAT_DEFINED)
#define QUANT_BATCH_MATMUL_V4_TE_COMPAT_DEFINED

namespace asc {
namespace te {
using nd_ext_layout_ptn = AscendC::Te::NDExtLayoutPtn;
using dn_ext_layout_ptn = AscendC::Te::DNExtLayoutPtn;
using zn_layout_ptn = AscendC::Te::ZNLayoutPtn;
using scalea_nd_layout_ptn = AscendC::Te::ScaleANDLayoutPtn;
using scaleb_dn_layout_ptn = AscendC::Te::ScaleBDNLayoutPtn;

template <typename... Ts>
using shape = AscendC::Te::Shape<Ts...>;

template <typename... Ts>
__aicore__ inline constexpr auto make_shape(const Ts&... t)
{
    return AscendC::Te::MakeShape(t...);
}
} // namespace te
} // namespace asc
#endif // QUANT_BATCH_MATMUL_V4_TE_COMPAT_DEFINED
