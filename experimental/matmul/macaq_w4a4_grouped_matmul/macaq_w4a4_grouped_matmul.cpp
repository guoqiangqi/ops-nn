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
 * \file macaq_w4a4_grouped_matmul.cpp
 * \brief MACAQ W4A4 grouped matmul -- y[r] = ((x[r] * D[e]) @ H) @ W[e] -- exposed as
 *        torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul.
 *
 * The dense op with one weight matrix per expert instead of one for the whole call. Rows arrive
 * sorted by expert and a per-row map says which expert each belongs to; the kernel picks B and D
 * per M-tile, so a routed batch costs one launch rather than one per expert.
 *
 * What the caller owes it, and it cannot be checked cheaply here: every expert's run of rows must
 * be padded up to macaq_w4a4_grouped_align(K) rows. Two tilings walk those rows -- the cube's and
 * the quantizer's -- and neither may straddle two experts. Padding to the cube tile alone looks
 * right and is wrong: the rows in a quantizer tile's overhang get their neighbour's diagonal, and
 * the answer comes out merely plausible rather than obviously broken.
 */

#include "experimental/matmul/common/macaq/macaq_op_includes.hpp"
#include "experimental/matmul/common/macaq/macaq_shapes.hpp"

// Ascend 950 (A5, DAV_3510) only. See the dense op for why this gate is issued by CMakeLists.txt
// instead of being written as an __NPU_ARCH__ test here: add_sources() compiles this TU three
// times and only the two device passes define that macro, while the torch entry below is in the
// host pass. The include must stay at global scope -- the kernel header opens namespaces of its
// own, and including it inside this op's namespace would nest them one level too deep.
#if defined(MACAQ_W4A4_A5)
#define MACAQ_W4A4_GROUPED_AVAILABLE 1
#include "kernel/arch35/macaq_w4a4_grouped_matmul_kernel.hpp"
#else
#define MACAQ_W4A4_GROUPED_AVAILABLE 0
#endif

namespace ascend_ops {
namespace MacaqW4a4GroupedMatmul {

namespace {

constexpr int64_t kScaleBlock = 32;
constexpr int64_t PREFERRED_SLAB = 8192;

// The row slab the two halves march over: whole output tiles, and a divisor of M, or the vector
// and cube passes end up on different barrier counts -- which hangs rather than answering wrongly.
int64_t PickSlabRows(int64_t m, int64_t tile)
{
    int64_t best = 0;
    for (int64_t d = 1; d * d <= m; ++d) {
        if (m % d != 0) {
            continue;
        }
        for (int64_t cand : {d, m / d}) {
            if (cand % tile != 0) {
                continue;
            }
            if (best == 0 || std::llabs(cand - PREFERRED_SLAB) < std::llabs(best - PREFERRED_SLAB)) {
                best = cand;
            }
        }
    }
    return best;
}

// D as the kernel reads it, one tile of repeated D PER EXPERT laid end to end. Same three
// transforms as the dense op -- fold 1/sqrt(32) in fp32 before the bf16 cast, repeat across a
// whole activation tile, pre-deinterleave each 256-element window -- applied per expert row.
// Experts stay outermost, which is the order the kernel indexes them in.
at::Tensor PrepareGroupedDiagonal(const torch::Tensor& d, int64_t experts, int64_t k, int64_t rows)
{
    const double hadamardNorm = 1.0 / std::sqrt(static_cast<double>(kScaleBlock));
    constexpr int64_t HAD_GROUP = 256;
    auto scaled = (d.to(at::kFloat) * hadamardNorm).to(at::kBFloat16).reshape({experts, 1, k});
    auto flat = scaled.expand({experts, rows, k}).contiguous().reshape({experts, rows * k});
    TORCH_CHECK((rows * k) % HAD_GROUP == 0, "macaq_w4a4_grouped_matmul: K=", k, " x ", rows,
                " rows is not a whole number of ", HAD_GROUP, "-element windows.");
    auto pairs = flat.reshape({experts, -1, HAD_GROUP / 2, 2});
    return at::cat({pairs.select(-1, 0), pairs.select(-1, 1)}, -1).reshape({-1}).contiguous();
}

} // namespace

// Rows each expert run must be padded up to, for this K. Exposed because a caller cannot compute
// it: it is the LCM of two tilings that are both internal to the kernel.
int64_t MacaqW4a4GroupedAlignImpl(int64_t k)
{
#if MACAQ_W4A4_GROUPED_AVAILABLE
    const int64_t align = static_cast<int64_t>(Entry::GroupAlign(static_cast<uint32_t>(k)));
    TORCH_CHECK(align > 0, "macaq_w4a4_grouped_matmul: no kernel is built for K=", k,
                "; see common/macaq/macaq_shapes.hpp for the supported pairs.");
    return align;
#else
    TORCH_CHECK(false, "macaq_w4a4_grouped_matmul is only supported on Ascend 950 (A5, DAV_3510); "
                       "this extension was built for another architecture.");
    return 0;
#endif
}

int64_t MacaqW4a4GroupedMatmulImpl(torch::Tensor& x, torch::Tensor& d, torch::Tensor& bNibbles, torch::Tensor& bScales,
                                   torch::Tensor& expertOfRow, torch::Tensor& out)
{
    TORCH_CHECK(MACAQ_W4A4_GROUPED_AVAILABLE,
                "macaq_w4a4_grouped_matmul is only supported on Ascend 950 (A5, DAV_3510); "
                "this extension was built for another architecture.");
    TORCH_CHECK(torch_npu::utils::is_npu(x) && torch_npu::utils::is_npu(d) && torch_npu::utils::is_npu(bNibbles) &&
                    torch_npu::utils::is_npu(bScales) && torch_npu::utils::is_npu(out) &&
                    torch_npu::utils::is_npu(expertOfRow),
                "macaq_w4a4_grouped_matmul: all tensors must be on the NPU.");
    TORCH_CHECK(x.device() == d.device() && x.device() == bNibbles.device() && x.device() == bScales.device() &&
                    x.device() == out.device() && x.device() == expertOfRow.device(),
                "macaq_w4a4_grouped_matmul: all tensors must be on the same NPU.");
    TORCH_CHECK(bNibbles.scalar_type() == at::kByte && bScales.scalar_type() == at::kByte,
                "macaq_w4a4_grouped_matmul: packed weights and scales must be uint8.");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
                "macaq_w4a4_grouped_matmul: x and out must be bfloat16.");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 2, "macaq_w4a4_grouped_matmul: x and out must be 2-D.");
    TORCH_CHECK(x.is_contiguous() && bNibbles.is_contiguous() && bScales.is_contiguous() && d.is_contiguous() &&
                    expertOfRow.is_contiguous() && out.is_contiguous(),
                "macaq_w4a4_grouped_matmul: every tensor must be contiguous.");

    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = out.size(1);
    TORCH_CHECK(out.size(0) == m, "macaq_w4a4_grouped_matmul: out must have x's row count.");
    TORCH_CHECK(k % kScaleBlock == 0, "macaq_w4a4_grouped_matmul: K must be a multiple of 32.");
    TORCH_CHECK(d.dim() == 2 && d.size(1) == k && d.scalar_type() == at::kBFloat16,
                "macaq_w4a4_grouped_matmul: d must be bfloat16 of shape (E, K).");
    const int64_t experts = d.size(0);
    TORCH_CHECK(experts > 0, "macaq_w4a4_grouped_matmul: at least one expert is required.");
    TORCH_CHECK(
        bNibbles.dim() == 3 && bNibbles.size(0) == experts && bNibbles.size(1) == n && bNibbles.size(2) == k / 2,
        "macaq_w4a4_grouped_matmul: b_nibbles must hold E*N*K/2 packed fp4 bytes.");
    TORCH_CHECK(
        bScales.dim() == 3 && bScales.size(0) == experts && bScales.size(1) == n && bScales.size(2) == k / kScaleBlock,
        "macaq_w4a4_grouped_matmul: b_scales must hold E*N*K/32 E8M0 bytes.");
    TORCH_CHECK(expertOfRow.scalar_type() == at::kInt && expertOfRow.numel() == m,
                "macaq_w4a4_grouped_matmul: expert_of_row must be M int32 entries.");

    bool shapeSupported = false;
    for (unsigned i = 0; i < MacaqCommon::MACAQ_SHAPE_COUNT; ++i) {
        if (MacaqCommon::MACAQ_SHAPES[i].k == static_cast<unsigned>(k) &&
            MacaqCommon::MACAQ_SHAPES[i].n == static_cast<unsigned>(n)) {
            shapeSupported = true;
            break;
        }
    }
    TORCH_CHECK(shapeSupported, "macaq_w4a4_grouped_matmul: no kernel is built for K=", k, " N=", n,
                "; see common/macaq/macaq_shapes.hpp for the supported pairs.");

#if MACAQ_W4A4_GROUPED_AVAILABLE
    const c10_npu::NPUGuard deviceGuard(x.device());
    const int64_t tile = static_cast<int64_t>(
        Entry::MTileFor(static_cast<uint32_t>(m), static_cast<uint32_t>(k), static_cast<uint32_t>(n)));
    TORCH_CHECK(tile > 0, "macaq_w4a4_grouped_matmul: no M tile for K=", k, " N=", n);
    TORCH_CHECK(m > 0 && m % tile == 0 && m <= static_cast<int64_t>(Entry::MMax()),
                "macaq_w4a4_grouped_matmul: M must be a non-zero multiple of ", tile, " and at most ", Entry::MMax(),
                ".");
    // Necessary, not sufficient: this catches a total that cannot be whole expert runs, but only
    // the caller knows where its runs actually begin.
    const int64_t align = static_cast<int64_t>(Entry::GroupAlign(static_cast<uint32_t>(k)));
    TORCH_CHECK(align > 0 && m % align == 0, "macaq_w4a4_grouped_matmul: M=", m,
                " is not a multiple of the expert-run "
                "alignment ",
                align, "; pad each expert's rows up to it.");
    const int64_t slabRows = PickSlabRows(m, align);
    TORCH_CHECK(slabRows > 0, "macaq_w4a4_grouped_matmul: no legal row slab divides M=", m);

    auto byteOpts = x.options().dtype(at::kByte);
    at::Tensor aNibbles = at::empty({m, k / 2}, byteOpts);
    at::Tensor aScales = at::empty({m, k / kScaleBlock}, byteOpts);
    at::Tensor dTiled = PrepareGroupedDiagonal(d, experts, k,
                                               static_cast<int64_t>(Entry::RowsForK(static_cast<uint32_t>(k))));

    const uint32_t blockDim = Entry::Blocks();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    // By value: RunOpApi queues the lambda and returns, so the scratch tensors above would
    // already be destroyed by the time it runs.
    at_npu::native::OpCommand::RunOpApi("macaq_w4a4_grouped_matmul", [=]() -> int {
        (void)Entry::Call(
            blockDim, stream, static_cast<uint8_t*>(aNibbles.data_ptr()), static_cast<uint8_t*>(aScales.data_ptr()),
            static_cast<uint8_t*>(bNibbles.data_ptr()), static_cast<uint8_t*>(bScales.data_ptr()),
            static_cast<uint8_t*>(out.data_ptr()), static_cast<uint32_t>(m), static_cast<uint32_t>(k),
            static_cast<uint32_t>(n), static_cast<uint32_t>(slabRows), static_cast<uint8_t*>(x.data_ptr()),
            static_cast<uint8_t*>(dTiled.data_ptr()), static_cast<uint8_t*>(expertOfRow.data_ptr()), nullptr);
        return 0;
    });
#endif
    return 0;
}

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("macaq_w4a4_grouped_matmul(Tensor x, Tensor d, Tensor b_nibbles, Tensor b_scales, "
          "Tensor expert_of_row, Tensor(a!) out) -> int");
    // A pure query, no tensor to dispatch on, so it is defined with its implementation here.
    m.def("macaq_w4a4_grouped_align(int k) -> int", MacaqW4a4GroupedAlignImpl);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("macaq_w4a4_grouped_matmul", MacaqW4a4GroupedMatmulImpl);
}

} // namespace MacaqW4a4GroupedMatmul
} // namespace ascend_ops
