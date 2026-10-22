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
 * \file macaq_w4a4_matmul_kernel.hpp
 * \brief A5 (DAV_3510) binding for this op: picks grouped-ness and names the
 *        entry points. The kernel itself is shared, in common/macaq/.
 *
 * Dense: one weight matrix serves every row, so there is no expert map and the
 * cube is free to take its largest M tile.
 *
 * This file also exists so CI builds the op on the 950 lane at all:
 * scripts/ci/compile_ascend950_pkg.sh only schedules an experimental op whose
 * changed paths sit under that op's own arch35 directory.
 */
#ifndef MACAQ_W4A4_MATMUL_KERNEL_HPP
#define MACAQ_W4A4_MATMUL_KERNEL_HPP

#include "experimental/matmul/common/macaq/macaq_w4a4_entry.hpp"

namespace ascend_ops {
namespace MacaqW4a4Matmul {

using Entry = ::ascend_ops::MacaqCommon::MacaqW4a4Entry<false>;

} // namespace MacaqW4a4Matmul
} // namespace ascend_ops

#endif // MACAQ_W4A4_MATMUL_KERNEL_HPP
