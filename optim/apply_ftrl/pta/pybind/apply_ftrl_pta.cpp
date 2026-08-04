/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ============================================================================
// apply_ftrl_pta — PyTorch Adapter (pybind11) over the ApplyFtrl kernel-direct path.
//
// Exposes a torch_npu-callable `apply_ftrl(...)` that launches the PRODUCTION
// ApplyFtrl RegBase kernel (Ascend950PR / arch35) directly on the caller's NPU
// tensors. This TU is an ordinary C++ module (no bisheng <<<>>>): it forwards the
// tensors' device data_ptr + the current NPU stream to ApplyFtrlDirectLaunch()
// (defined in op_host/apply_ftrl_launch.asc), which owns the <<<>>> dispatch.
//
// var/accum/linear are updated IN-PLACE on device (matching the operator semantics);
// var_out is returned as a fresh tensor. accum & linear also hold their updated
// values after the call (in-place), so callers may read them back directly.
// ============================================================================

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "apply_ftrl_tiling_data.h"
#include "apply_ftrl_launch.h"

namespace {

int DtypeCode(at::ScalarType st)
{
    if (st == at::kFloat) {
        return APPLY_FTRL_FP32;
    }
    if (st == at::kHalf) {
        return APPLY_FTRL_FP16;
    }
    if (st == at::kBFloat16) {
        return APPLY_FTRL_BF16;
    }
    TORCH_CHECK(false, "apply_ftrl_pta: unsupported dtype (need float32/float16/bfloat16)");
    return APPLY_FTRL_FP32;
}

// In-place three-way FTRL update. var/accum/linear are written back on device;
// the returned tensor is var_out (== updated var). ubFormer<=0 means single tile (n).
at::Tensor apply_ftrl(at::Tensor var, at::Tensor accum, at::Tensor linear, at::Tensor grad, at::Tensor lr,
                      at::Tensor l1, at::Tensor l2, at::Tensor lr_power, int64_t ubFormer)
{
    TORCH_CHECK(var.is_contiguous() && accum.is_contiguous() && linear.is_contiguous() && grad.is_contiguous(),
                "apply_ftrl_pta: var/accum/linear/grad must be contiguous");
    TORCH_CHECK(var.scalar_type() == accum.scalar_type() && var.scalar_type() == linear.scalar_type() &&
                    var.scalar_type() == grad.scalar_type(),
                "apply_ftrl_pta: var/accum/linear/grad dtype must match");
    TORCH_CHECK(accum.numel() == var.numel() && linear.numel() == var.numel() && grad.numel() == var.numel(),
                "apply_ftrl_pta: var/accum/linear/grad numel must match");

    const int dtypeCode = DtypeCode(var.scalar_type());
    const uint32_t n = static_cast<uint32_t>(var.numel());
    at::Tensor var_out = at::empty_like(var);

    ApplyFtrlOpTiling::ApplyFtrlEleTiling tiling;
    const uint32_t ub = (ubFormer > 0) ? static_cast<uint32_t>(ubFormer) : n;
    BuildApplyFtrlEleTiling(tiling, n, ub);

    void* stream = c10_npu::getCurrentNPUStream().stream();
    const int ret = ApplyFtrlDirectLaunch(dtypeCode, var.data_ptr(), accum.data_ptr(), linear.data_ptr(),
                                          grad.data_ptr(), lr.data_ptr(), l1.data_ptr(), l2.data_ptr(),
                                          lr_power.data_ptr(), var_out.data_ptr(), &tiling, sizeof(tiling), 1, stream);
    TORCH_CHECK(ret == 0, "apply_ftrl_pta: ApplyFtrlDirectLaunch failed, acl ret=", ret);
    return var_out;
}

} // namespace

PYBIND11_MODULE(apply_ftrl_pta, m)
{
    m.doc() = "ApplyFtrl PyTorch Adapter (kernel-direct, Ascend950PR/arch35)";
    m.def("apply_ftrl", &apply_ftrl,
          "ApplyFtrl kernel-direct in-place update; returns var_out (var/accum/linear updated in place)",
          py::arg("var"), py::arg("accum"), py::arg("linear"), py::arg("grad"), py::arg("lr"), py::arg("l1"),
          py::arg("l2"), py::arg("lr_power"), py::arg("ubFormer") = 0);
}
