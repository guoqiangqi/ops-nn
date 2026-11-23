#include <torch/extension.h>
#include <torch_npu/csrc/aten/common/from_blob.h>

at::Tensor format50_physical_view(const at::Tensor& weight) {
  TORCH_CHECK(weight.device().type() == c10::DeviceType::PrivateUse1,
              "format50 owner alias requires an NPU carrier");
  TORCH_CHECK(weight.dim() == 3 && weight.element_size() == 1,
              "expected byte-sized [E,N,K/2] carrier");
  const int64_t e=weight.size(0), n=weight.size(1), pk=weight.size(2);
  TORCH_CHECK(e>0 && n>0 && pk>0 && n%16==0 && pk%16==0,
              "padded or partial C0_16 storage is unsupported");
  TORCH_CHECK(weight.is_contiguous() && weight.storage_offset()==0,
              "expected complete contiguous zero-offset carrier");
  const int64_t expert_bytes=n*pk;
  TORCH_CHECK(weight.storage().nbytes() >= static_cast<size_t>(e*expert_bytes),
              "physical storage is smaller than format50 payload");
  const std::vector<int64_t> shape{e,expert_bytes};
  // This NPU API builds a real NPUStorageImpl with independent ND metadata.
  // The closure owns the original Storage until the final alias is released.
  // It never frees the supplied pointer or copies/reorders the payload.
  const at::Tensor owner=weight.detach();
  auto view=at_npu::native::from_blob(
      weight.data_ptr(), shape, [owner](void*) {},
      at::TensorOptions().dtype(at::kByte).device(weight.device()),
      weight.device());
  TORCH_CHECK(view.data_ptr()==weight.data_ptr(),"alias changed base address");
  return view;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("format50_physical_view",&format50_physical_view);
}
