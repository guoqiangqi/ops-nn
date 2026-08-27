# pool_with_argmax_common

共享的 arch35（Ascend 950）最大池化 + argmax 内核实现，供以下两个算子复用：

| 算子 | NDIM | 说明 |
|-----|------|------|
| MaxPool3DWithArgmaxV2 | 3 | NCDHW/NDHWC，三维最大池化 + argmax |
| MaxPoolWithArgmaxV3 | 2 | NCHW/NHWC，二维最大池化 + argmax（深度维度退化为 1） |

## 目录结构

```
pool_with_argmax_common/
└── op_kernel/
    └── arch35/
        ├── max_pool_with_argmax_simt.h        # 统一的 SIMT 内核（NDIM=2/3）
        ├── max_pool_with_argmax_gather.h      # 统一的 gather 内核（NDIM=2/3）
        └── max_pool_with_argmax_gather_base.h # gather 公共帮助函数 + 参数桥接结构
```

## 设计要点

- **维度模板化**：SIMT 与 gather 内核均以模板参数 `NDIM`（2 或 3）区分二维/三维。
  三维实现是超集，二维通过将深度轴置为 1（`dKernel=1/dStride=1/dDilation=1/padFront=0`）
  自然退化为二维，同时保留各算子原有的向量长度分档（`vlT1_`/`vlT2_`）行为。
- **参数桥接**：两个算子的 tiling 结构字段不同（V3 无深度字段）。公共内核不直接依赖任一
  tiling 结构，而是读取统一的 `MaxPoolWithArgmaxGatherParams` / `MaxPoolWithArgmaxSimtParams`，
  由各算子的包装器在 `Init`/构造时从自己的 tiling data 填装。
- **最小侵入**：各算子保留原类名与模板签名（如 `MaxPool3DWithArgmaxV2GatherKernel`、
  `MaxPoolWithArgmaxV3GatherKernel`、`MaxPool3DWithArgmaxV2Simt`、`MaxPoolWithArgmaxV3`），
  原 kernel 入口源文件（`op_kernel/*.cpp`）无需改动，仅旧头文件变为薄包装。

## 引用方式

从算子侧按 pool_3d_common 的既有约定引用：

```cpp
#include "../../../pool_with_argmax_common/op_kernel/arch35/max_pool_with_argmax_simt.h"
#include "../../../pool_with_argmax_common/op_kernel/arch35/max_pool_with_argmax_gather.h"
```
