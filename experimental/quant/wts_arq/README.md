# WtsARQ Experimental Operator

WtsARQ implements weights adaptive range fake quantization for fp16/fp32 ND tensors. The operator takes `w`, `w_min`, and `w_max`, plus optional attributes `num_bits` and `offset_flag`, and returns `y` with the same shape and dtype as `w`.

The migrated kernel follows the LT-generated AscendC implementation and validates the symmetric 8-bit path through `examples/test_aclnn_wts_arq.cpp`.

For this integration, the direct ACLNN example provides expanded `w_min` and `w_max` tensors with the same flattened element count as `w`, matching the LT-generated kernel contract.
