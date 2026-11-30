# aclnnAntiMxQuantV2

## 功能说明

`aclnnAntiMxQuantV2` 在 `aclnnAntiMxQuant` 基础上增加必选 `blocksize` 参数，用于显式指定反量化块大小：

- FP8（FLOAT8_E4M3FN / FLOAT8_E5M2）+ FLOAT8_E8M0 scale：支持 `blocksize = 32` 或 `64`；
- FP4（FLOAT4_E2M1 / FLOAT4_E1M2）+ FLOAT8_E8M0 scale：固定 `blocksize = 32`；
- NVFP4（FLOAT4_E2M1 + FLOAT8_E4M3FN scale）：固定 `blocksize = 16`。

其余计算语义、dtype 组合、尾轴约束和空 Tensor 行为与 `aclnnAntiMxQuant` 一致。

## 输入组合（x 与 mxscale）

| 场景 | x dtype | mxscale dtype | blocksize | 说明 |
| ---- | ------- | ------------- | --------- | ---- |
| MXFP8 E4M3 | FLOAT8_E4M3FN | FLOAT8_E8M0 | 32 / 64 | E8M0 scale 为 2 的幂 |
| MXFP8 E5M2 | FLOAT8_E5M2 | FLOAT8_E8M0 | 32 / 64 | E8M0 scale 为 2 的幂 |
| MXFP4 E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | 32 | OCP MX 产物 |
| MXFP4 E1M2 | FLOAT4_E1M2 | FLOAT8_E8M0 | 32 | OCP MX 产物 |
| NVFP4 | FLOAT4_E2M1 | FLOAT8_E4M3FN | 16 | 仅 E2M1 可与 E4M3FN scale 组合 |

不允许的组合（返回 161002）：

- FLOAT8_* + FLOAT8_E4M3FN scale；
- FLOAT4_E1M2 + FLOAT8_E4M3FN scale；
- NVFP4 使用 blocksize≠16；
- FLOAT4 + FLOAT8_E8M0 使用 blocksize=64。

## 函数原型

```cpp
aclnnStatus aclnnAntiMxQuantV2GetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *mxscale,
  int64_t          axis,
  int64_t          dstType,
  int64_t          blocksize,
  const aclTensor *y,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnAntiMxQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## 参数说明

| 参数 | 输入/输出 | 数据类型 | 说明 |
| ---- | --------- | -------- | ---- |
| x | 输入 | FLOAT4_E2M1/FLOAT4_E1M2/FLOAT8_E4M3FN/FLOAT8_E5M2 | 待反量化 Tensor，rank 1-7，仅尾轴 |
| mxscale | 输入 | FLOAT8_E8M0/FLOAT8_E4M3FN | 块尺度，rank 2-8；E4M3FN 仅与 E2M1 组合 |
| axis | 属性 | INT64 | 仅支持 `-1` 或 `rank(x)-1` |
| dstType | 属性 | INT64 | 0=FLOAT32，1=FLOAT16，27=BFLOAT16 |
| blocksize | 属性 | INT64 | 反量化块大小，规则见上 |
| y | 输出 | FLOAT16/BFLOAT16/FLOAT32 | shape 与 x 一致 |

## mxscale shape 约束

`axis_change = axis >= 0 ? axis : axis + rank(x)`：

```
mxscale.shape[axis_change] = (ceil(x.shape[axis] / blocksize) + 2 - 1) / 2
mxscale.shape[-1]          = 2
rank(mxscale)              = rank(x) + 1
其余维度与 x 一致
```

## 与 V1 的差异

| 项目 | V1 | V2 |
| ---- | -- | -- |
| blocksize 参数 | 无（自动：E8M0=32，E4M3FN=16） | 必选 |
| FP8 block64 | 不支持 | 支持 |
| FP4 + E8M0 | 32 | 32 |
| NVFP4 | 16 | 16 |

## 调用示例

```cpp
// x: FP8_E4M3FN, mxscale: FP8_E8M0, blocksize=64
ret = aclnnAntiMxQuantV2GetWorkspaceSize(x, mxscale, -1, 1, 64, y, &workspaceSize, &executor);
ret = aclnnAntiMxQuantV2(workspace, workspaceSize, executor, stream);
```

完整编译流程参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。
