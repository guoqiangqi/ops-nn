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
 * \file hadamard_operands.hpp
 * \brief Host-side Hadamard operand buffers and launch-grid ceiling for the cube kernels.
 *
 * The kernels read their Hadamard operand from GM once per core and keep it in L0A/L0B
 * for the whole launch. The caller owns that buffer and passes it in; this header builds it,
 * for the `*_operand` ops, and checks one handed back, for the transforms.
 */

#ifndef FAST_HADAMARD_COMMON_HADAMARD_OPERANDS_HPP
#define FAST_HADAMARD_COMMON_HADAMARD_OPERANDS_HPP

#include "experimental/matmul/common/fast_hadamard/op_includes.hpp"
#include "experimental/matmul/common/fast_hadamard/cube_tile_common.hpp"

namespace ascend_ops {
namespace FastHadamardCube {

inline uint32_t QueryCubeCoreNum(uint32_t deviceId)
{
    constexpr uint32_t DEFAULT_CUBE_CORE_NUM = 24; // Atlas A2 / A3
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_CUBE_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0) {
        return static_cast<uint32_t>(cores);
    }
    return DEFAULT_CUBE_CORE_NUM;
}

inline uint32_t CubeCoreNum(const at::Device& device)
{
    static const uint32_t cores = QueryCubeCoreNum(device.has_index() ? static_cast<uint32_t>(device.index()) : 0U);
    return cores;
}

// H_w, row-major or as its NZ image. At w == 16 the two coincide.
template <aclFormat Format>
inline void FillHadamard(at::Half* dst, uint32_t w, bool negate)
{
    static_assert(Format == ACL_FORMAT_ND || Format == ACL_FORMAT_FRACTAL_NZ,
                  "operand format must be ACL_FORMAT_ND or ACL_FORMAT_FRACTAL_NZ");
    const at::Half plus = static_cast<at::Half>(negate ? -1.0F : 1.0F);
    const at::Half minus = static_cast<at::Half>(negate ? 1.0F : -1.0F);
    [[maybe_unused]] const uint32_t fractals = w / FRACTAL_SIZE;
    for (uint32_t r = 0; r < w; ++r) {
        for (uint32_t c = 0; c < w; ++c) {
            uint32_t index = r * w + c;
            if constexpr (Format == ACL_FORMAT_FRACTAL_NZ) {
                const uint32_t blockRow = r / FRACTAL_SIZE;
                const uint32_t blockCol = c / FRACTAL_SIZE;
                const uint32_t innerRow = r % FRACTAL_SIZE;
                const uint32_t innerCol = c % FRACTAL_SIZE;
                index = ((blockCol * fractals + blockRow) * FRACTAL_SIZE + innerRow) * FRACTAL_SIZE + innerCol;
            }
            dst[index] = PopcountParity(r, c) ? minus : plus;
        }
    }
}

// The operand a stage multiplies by, and nothing else: H_f when dense, else the +-H_M pair,
// since H_f = H_acc (x) H_M with H_acc's entries +-1. `blocked` must be the caller's reading
// of the predicate the device TileLayout uses. Both forms start at offset 0.
template <aclFormat Format>
inline at::Tensor HadamardOperandBuffer(uint32_t f, uint32_t blockM, bool blocked, const at::Device& device)
{
    const uint32_t w = blocked ? blockM : f;
    TORCH_CHECK(w > 0 && (!blocked || w < f), "blocked operand needs a sub-factor smaller than f=", f);
    const int64_t square = static_cast<int64_t>(w) * static_cast<int64_t>(w);
    const int64_t elems = blocked ? 2 * square : square;

    at::Tensor host = at::empty({elems}, at::TensorOptions().dtype(at::kHalf).device(at::kCPU));
    at::Half* data = host.data_ptr<at::Half>();
    FillHadamard<Format>(data, w, false);
    if (blocked) {
        FillHadamard<Format>(data + square, w, true);
    }

    return host.to(device);
}

// Elements in the buffer above, so the `*_operand` op and the transform that is handed one back
// agree on the size without rebuilding it.
constexpr int64_t OperandElems(uint32_t f, uint32_t blockM, bool blocked)
{
    const int64_t w = blocked ? blockM : f;
    return (blocked ? 2 : 1) * w * w;
}

// An operand is the buffer the matching `*_operand` op returned. Its contents cannot be checked
// without reading device memory, so this rejects everything else: a buffer of the wrong size --
// which for these case tables means the wrong n -- dtype, layout or device.
inline void CheckOperand(const at::Tensor& h, const char* name, uint32_t f, uint32_t blockM, bool blocked,
                         const at::Device& device)
{
    const int64_t want = OperandElems(f, blockM, blocked);
    TORCH_CHECK(h.scalar_type() == at::kHalf, name, " dtype must be float16");
    TORCH_CHECK(h.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(h.device() == device, name, " must be on the same device as x");
    TORCH_CHECK(h.numel() == want, name, " has ", h.numel(), " elements, expected ", want,
                "; build it for this n with the matching _operand op");
}

} // namespace FastHadamardCube
} // namespace ascend_ops

#endif // FAST_HADAMARD_COMMON_HADAMARD_OPERANDS_HPP
