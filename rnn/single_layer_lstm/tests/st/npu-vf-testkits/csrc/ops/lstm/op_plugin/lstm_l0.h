#pragma once

#include <ATen/ATen.h>
#include <array>

namespace npu_vf_testkits {
// VF layout adaptation stays above this boundary; all operator planning and
// dispatch below it use the production l0op and installed OPP, never raw launch.
void RunLstmL0(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
               const at::Tensor& h0, const at::Tensor& c0,
               const std::array<at::Tensor, 8>& outputs,
               int64_t logicalInputSize, int64_t logicalHiddenSize);
}
