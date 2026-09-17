#pragma once
#include <ATen/ATen.h>
#include <tuple>
namespace npu_vf_testkits {
std::tuple<at::Tensor, at::Tensor, at::Tensor> LstmAclnn(
    const at::Tensor& input, at::TensorList hx, at::TensorList params, bool hasBias,
    int64_t layers, double dropout, bool train, bool bidirectional, bool batchFirst);
std::tuple<at::Tensor, at::Tensor, at::Tensor> LstmAclnnAutograd(
    const at::Tensor& input, at::TensorList hx, at::TensorList params, bool hasBias,
    int64_t layers, double dropout, bool train, bool bidirectional, bool batchFirst);
}
