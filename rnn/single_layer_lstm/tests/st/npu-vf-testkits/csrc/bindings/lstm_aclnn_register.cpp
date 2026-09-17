#include <torch/library.h>
#include "../adapters/lstm_aclnn.h"

// The default build contains only the public-API adapter. No direct forward or
// backward launcher can be selected accidentally or substituted after failure.
TORCH_LIBRARY_FRAGMENT(npu_vf_testkits, m)
{
    m.def("lstm(Tensor input, Tensor[] hx, Tensor[] params, bool has_biases, int num_layers, float dropout, "
          "bool train, bool bidirectional, bool batch_first) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(npu_vf_testkits, PrivateUse1, m)
{
    m.impl("lstm", npu_vf_testkits::LstmAclnn);
}
TORCH_LIBRARY_IMPL(npu_vf_testkits, AutogradPrivateUse1, m)
{
    m.impl("lstm", npu_vf_testkits::LstmAclnnAutograd);
}
