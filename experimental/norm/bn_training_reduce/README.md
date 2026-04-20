# BnTrainingReduce

本目录包含 `BnTrainingReduce` 算子的实验性实现（Host Tiling + AscendC Kernel + ACLNN 接口）。

主要代码路径：
- `op_host/`：tiling 与 ACLNN API
- `op_kernel/`：AscendC kernel
- `tests/`：UT 用例

详细设计请参见 `docs/Bn_Training_Reduce.md`。