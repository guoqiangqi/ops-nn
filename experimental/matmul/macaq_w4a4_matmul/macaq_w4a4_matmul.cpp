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
 * \file macaq_w4a4_matmul.cpp
 * \brief MACAQ W4A4 fused matmul -- y = ((x * D) @ H) @ W -- exposed as
 *        torch.ops.ascend_ops_nn.macaq_w4a4_matmul.
 *
 * Ecosystem "最简算子" delivery: one TU holding the pto-ISA device kernel, the host launch and
 * the torch registration. The vector cores apply the calibrated diagonal D, a block-32 Sylvester
 * Hadamard and the MXFP4 quantizer to a slab of rows while the cube cores matmul the slab behind
 * them, so the intermediate nibbles never leave the device.
 *
 * K and N are compile-time (they fix the L1 slab, the fp4 column split and the scale layout), so
 * the build instantiates the kernel once per supported (K, N) and dispatches at runtime. The pairs
 * are in common/macaq/macaq_shapes.hpp; an unlisted shape is refused, not silently mis-served.
 *
 * Ascend 950 (A5, DAV_3510) only. On any other architecture the kernel is not instantiated and the
 * host entry raises, rather than the op vanishing from the extension.
 */

#include "experimental/matmul/common/macaq/macaq_op_includes.hpp"
#include "experimental/matmul/common/macaq/macaq_shapes.hpp"

// Ascend 950 (A5, DAV_3510) only, and CI builds the experimental package with no --soc, which
// lands on dav-2201 -- so the kernel has to be absent, not merely unused, on any other target.
//
// The gate comes from CMakeLists.txt rather than from __NPU_ARCH__ here. add_sources() compiles
// this TU three times from one invocation -- cube, vector and host -- and only the two device
// passes define __NPU_ARCH__. The host pass is the one holding the torch entry below, so a guard
// written against __NPU_ARCH__ reads false there and the op would refuse on A5 as well as off it.
// PE_COMPILE_ARGS is the same for all three passes, so CMakeLists.txt reads the target from that.
#if defined(MACAQ_W4A4_A5)
#define MACAQ_W4A4_AVAILABLE 1
#include "kernel/arch35/macaq_w4a4_matmul_kernel.hpp"
#else
#define MACAQ_W4A4_AVAILABLE 0
#endif

namespace ascend_ops {
namespace MacaqW4a4Matmul {

namespace {

// MXFP4 block size. Named apart from the kernel's own kScaleBlock, which is in scope here.
constexpr int64_t kScaleBlock = 32;
constexpr int64_t PREFERRED_SLAB = 8192;

// The row slab the two halves march over. It must be whole output tiles and divide M, or the
// vector and cube passes end up on different barrier counts -- which hangs rather than answering
// wrongly. Mirrors plan_slab() in the reference implementation.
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

// D as the kernel reads it. Three things happen and each is silent if wrong --
// the kernel cannot tell a mislaid D from a different D, so the answer is just
// wrong. The Hadamard's 1/sqrt(32) is folded in fp32 BEFORE the bf16 cast, or
// the factor itself is rounded and leaves a systematic error everywhere. D is
// then repeated across a whole activation tile, because the kernel reads it as
// an ordinary tile-shaped operand rather than one value per column. Finally it
// is pre-deinterleaved: the kernel uses two ordinary loads instead of one
// deinterleaving load, so per 256-element window the host owes it the
// even-indexed lanes first and then the odd.
at::Tensor PrepareDiagonal(const torch::Tensor& d, int64_t k, int64_t rows)
{
    const double hadamardNorm = 1.0 / std::sqrt(static_cast<double>(kScaleBlock));
    constexpr int64_t HAD_GROUP = 256;
    auto scaled = (d.to(at::kFloat) * hadamardNorm).to(at::kBFloat16);
    auto flat = scaled.reshape({1, k}).expand({rows, k}).contiguous().reshape({-1});
    TORCH_CHECK(flat.numel() % HAD_GROUP == 0, "macaq_w4a4_matmul: K=", k, " x ", rows,
                " rows is not a whole number of ", HAD_GROUP, "-element windows.");
    auto pairs = flat.reshape({-1, HAD_GROUP / 2, 2});
    return at::cat({pairs.select(-1, 0), pairs.select(-1, 1)}, -1).reshape({-1}).contiguous();
}

} // namespace

int64_t MacaqW4a4MatmulImpl(torch::Tensor& x, torch::Tensor& d, torch::Tensor& bNibbles, torch::Tensor& bScales,
                            torch::Tensor& out)
{
    TORCH_CHECK(MACAQ_W4A4_AVAILABLE, "macaq_w4a4_matmul is only supported on Ascend 950 (A5, DAV_3510); "
                                      "this extension was built for another architecture.");
    TORCH_CHECK(torch_npu::utils::is_npu(x) && torch_npu::utils::is_npu(d) && torch_npu::utils::is_npu(bNibbles) &&
                    torch_npu::utils::is_npu(bScales) && torch_npu::utils::is_npu(out),
                "macaq_w4a4_matmul: all tensors must be on the NPU.");
    TORCH_CHECK(x.device() == d.device() && x.device() == bNibbles.device() && x.device() == bScales.device() &&
                    x.device() == out.device(),
                "macaq_w4a4_matmul: all tensors must be on the same NPU.");
    TORCH_CHECK(bNibbles.scalar_type() == at::kByte && bScales.scalar_type() == at::kByte,
                "macaq_w4a4_matmul: packed weights and scales must be uint8.");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
                "macaq_w4a4_matmul: x and out must be bfloat16.");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 2, "macaq_w4a4_matmul: x and out must be 2-D.");
    TORCH_CHECK(x.is_contiguous() && bNibbles.is_contiguous() && bScales.is_contiguous() && d.is_contiguous() &&
                    out.is_contiguous(),
                "macaq_w4a4_matmul: every tensor must be contiguous; the kernel reads a flat run.");

    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = out.size(1);
    TORCH_CHECK(out.size(0) == m, "macaq_w4a4_matmul: out must have x's row count.");
    TORCH_CHECK(k % kScaleBlock == 0, "macaq_w4a4_matmul: K must be a multiple of 32.");
    TORCH_CHECK(bNibbles.dim() == 2 && bNibbles.size(0) == n && bNibbles.size(1) == k / 2,
                "macaq_w4a4_matmul: b_nibbles must hold N*K/2 packed fp4 bytes.");
    TORCH_CHECK(bScales.dim() == 2 && bScales.size(0) == n && bScales.size(1) == k / kScaleBlock,
                "macaq_w4a4_matmul: b_scales must hold N*K/32 E8M0 bytes.");
    TORCH_CHECK(d.scalar_type() == at::kBFloat16 && d.dim() == 1 && d.numel() == k,
                "macaq_w4a4_matmul: d must be bfloat16 with K entries.");

#if MACAQ_W4A4_AVAILABLE
    const c10_npu::NPUGuard deviceGuard(x.device());
    // For THIS (k, n), not for the build defaults TEST_K/TEST_N -- the kernel picks its
    // tile from the real n, and a host that guesses a smaller one plans a row slab that
    // launchFused then refuses by returning quietly, leaving out untouched.
    const int64_t tile = static_cast<int64_t>(
        Entry::MTileFor(static_cast<uint32_t>(m), static_cast<uint32_t>(k), static_cast<uint32_t>(n)));
    TORCH_CHECK(tile > 0, "macaq_w4a4_matmul: no kernel is built for K=", k, " N=", n,
                "; see common/macaq/macaq_shapes.hpp for the supported pairs.");
    TORCH_CHECK(m > 0 && m % tile == 0 && m <= static_cast<int64_t>(Entry::MMax()),
                "macaq_w4a4_matmul: M must be a non-zero multiple of ", tile, " and at most ", Entry::MMax(),
                "; a single decode step cannot run here.");
    const int64_t slabRows = PickSlabRows(m, tile);
    TORCH_CHECK(slabRows > 0, "macaq_w4a4_matmul: no legal row slab divides M=", m);

    // The quantized activations never leave the device; the vector pass writes them and the cube
    // pass reads them, so they are scratch rather than anything the caller sees.
    auto byteOpts = x.options().dtype(at::kByte);
    at::Tensor aNibbles = at::empty({m, k / 2}, byteOpts);
    at::Tensor aScales = at::empty({m, k / kScaleBlock}, byteOpts);
    at::Tensor dTiled = PrepareDiagonal(d, k, static_cast<int64_t>(Entry::RowsForK(static_cast<uint32_t>(k))));

    // The shape check has to happen HERE, before the enqueue. RunOpApi hands the lambda to the
    // task queue and returns, so anything the lambda writes is not readable on this side of the
    // call -- reading a launched flag afterwards reports "no kernel built" for shapes that are
    // built and about to run fine. MACAQ_SHAPES is the same table the kernel folds over.
    bool shapeSupported = false;
    for (unsigned i = 0; i < MacaqCommon::MACAQ_SHAPE_COUNT; ++i) {
        if (MacaqCommon::MACAQ_SHAPES[i].k == static_cast<unsigned>(k) &&
            MacaqCommon::MACAQ_SHAPES[i].n == static_cast<unsigned>(n)) {
            shapeSupported = true;
            break;
        }
    }
    TORCH_CHECK(shapeSupported, "macaq_w4a4_matmul: no kernel is built for K=", k, " N=", n,
                "; see common/macaq/macaq_shapes.hpp for the supported pairs.");

    const uint32_t blockDim = Entry::Blocks(); // set at build time from the cube-core count
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    // By value, not by reference: RunOpApi queues the lambda and returns, so the scratch
    // tensors below would already be destroyed by the time it runs. Copying the handles
    // holds a reference to their device storage until the launch is done.
    at_npu::native::OpCommand::RunOpApi("macaq_w4a4_matmul", [=]() -> int {
        (void)Entry::Call(blockDim, stream, static_cast<uint8_t*>(aNibbles.data_ptr()),
                          static_cast<uint8_t*>(aScales.data_ptr()), static_cast<uint8_t*>(bNibbles.data_ptr()),
                          static_cast<uint8_t*>(bScales.data_ptr()), static_cast<uint8_t*>(out.data_ptr()),
                          static_cast<uint32_t>(m), static_cast<uint32_t>(k), static_cast<uint32_t>(n),
                          static_cast<uint32_t>(slabRows), static_cast<uint8_t*>(x.data_ptr()),
                          static_cast<uint8_t*>(dTiled.data_ptr()), nullptr, nullptr);
        return 0;
    });
#endif
    return 0;
}

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("macaq_w4a4_matmul(Tensor x, Tensor d, Tensor b_nibbles, Tensor b_scales, Tensor(a!) out) -> int");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m) { m.impl("macaq_w4a4_matmul", MacaqW4a4MatmulImpl); }

} // namespace MacaqW4a4Matmul
} // namespace ascend_ops
