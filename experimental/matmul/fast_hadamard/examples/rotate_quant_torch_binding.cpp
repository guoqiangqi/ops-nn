/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Bench-only torch binding for the installed aclnnRotateQuant op (matmul/rotate_quant):
 * the cube-matmul rotate + per-row int8 dynamic-quant baseline, used as the apples-to-apples
 * speed comparison for fast_hadamard_dynamic_quant (vector-butterfly + int4). rotate_quant is
 * an external standard-aclnn op we do not own, so wrapping its aclnn API in a torch op is the
 * right tool here (unlike our own ops, which ship the ecosystem torch path).
 *
 * After importing this extension:
 *     torch.ops.rotate_baseline.rotate_quant(x, rotation, stream) -> (y_int8, scale_fp32)
 * The acl stream is passed from Python (torch.npu.current_stream().npu_stream), so this TU
 * links only -lascendcl -lcust_opapi (no libtorch_npu). Build rotate_quant into the custom
 * package first: build.sh --pkg --soc=ascend910b --ops=rotate_quant  (then install the .run).
 */
#include <torch/extension.h>
#include <cstdint>
#include <tuple>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_rotate_quant.h"

namespace {

aclTensor* WrapTensor(const at::Tensor& t, aclDataType dt) {
  std::vector<int64_t> shape(t.sizes().begin(), t.sizes().end());
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }
  return aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0, ACL_FORMAT_ND,
                         shape.data(), shape.size(), const_cast<void*>(t.data_ptr()));
}

void* EnsureWs(uint64_t need, void*& buf, uint64_t& cap) {
  if (need > cap) {
    if (buf) aclrtFree(buf);
    aclrtMalloc(&buf, need, ACL_MEM_MALLOC_HUGE_FIRST);
    cap = need;
  }
  return need ? buf : nullptr;
}

// y = round(quant(x @ rotation)), per-row dynamic int8 scale. rotation is [n, n] fp16.
std::tuple<at::Tensor, at::Tensor> RotateQuant(const at::Tensor& x_in, const at::Tensor& rot_in,
                                               int64_t stream_ptr) {
  at::Tensor x = x_in.contiguous();
  at::Tensor rot = rot_in.contiguous();
  auto stream = reinterpret_cast<aclrtStream>(stream_ptr);
  const int64_t b = x.size(0), n = x.size(1);
  at::Tensor y = at::empty({b, n}, x.options().dtype(at::kChar));  // int8 [b, n]
  at::Tensor scale = at::empty({b}, x.options().dtype(at::kFloat));

  aclTensor* xt = WrapTensor(x, ACL_FLOAT16);
  aclTensor* rt = WrapTensor(rot, ACL_FLOAT16);
  aclTensor* yt = WrapTensor(y, ACL_INT8);
  aclTensor* st = WrapTensor(scale, ACL_FLOAT);

  char roundMode[] = "rint";
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  // (x, rotation, alpha=null, axis=-1, roundMode, scaleAlg=0, dstTypeMax=0.0, trans=false, y, scale)
  aclnnRotateQuantGetWorkspaceSize(xt, rt, nullptr, -1, roundMode, 0, 0.0, false, yt, st, &ws, &exec);
  static void* buf = nullptr;
  static uint64_t cap = 0;
  aclnnRotateQuant(EnsureWs(ws, buf, cap), ws, exec, stream);

  aclDestroyTensor(xt);
  aclDestroyTensor(rt);
  aclDestroyTensor(yt);
  aclDestroyTensor(st);
  return std::make_tuple(y, scale);
}

}  // namespace

TORCH_LIBRARY(rotate_baseline, m) {
  m.def("rotate_quant(Tensor x, Tensor rotation, int stream) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(rotate_baseline, PrivateUse1, m) {
  m.impl("rotate_quant", &RotateQuant);
}
