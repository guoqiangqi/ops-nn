# MlpChunkOutputLayerMatmulBwdDXCast

## 产品支持情况

| 产品 | 是否支持 |
| ---- | -------- |
| Ascend 910B (ascend910b) | √ |
| Ascend 910_93 (ascend910_93) | √ |

## 功能说明

fp32 A 与 bf16 B 的混合精度矩阵乘（B 先转 fp32）。

公式：

```
C = sum_b ( A[b] @ cast_fp32(B[b]) )，A 为 fp32，B 为 bf16。
```

## 参数说明

### 输入

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `A` | 输入 | 3 维，[chunk,M,K]（fp32） | float |
| `B` | 输入 | 3 维，[chunk,K,N]（bf16） | bf16 |

### 输出

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `C` | 输出 | 2 维，[M,N]（fp32） | float |

### 属性

| 参数名 | 类型 | 说明 | 默认值 |
| ------ | ---- | ---- | ------ |
| `transA` | bool | A 是否转置 | false |
| `transB` | bool | B 是否转置 | false |

## 约束说明

- 仅支持 910B / 910_93（arch22）
- A、C 固定 fp32，B 固定 bf16

## 算子实现说明

MIX Matmul：AIV 侧把 bf16 B 转换为 fp32 写入 workspace，Cube 以 fp32 完成 Matmul 并按 chunk 累加；tilingKey 编码转置组合。（本次不提供 ICPU kernel UT）

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_chunk_output_layer_matmul_bwd_dx_cast.cpp](./examples/test_aclnn_mlp_chunk_output_layer_matmul_bwd_dx_cast.cpp)

- op_host infershape/dtype UT：`mlp_chunk_output_layer_matmul_bwd_dx_cast/tests/ut/op_host/test_mlp_chunk_output_layer_matmul_bwd_dx_cast_infershape.cpp`
- 编译与部署命令（cwd 为仓根目录）：

```bash
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dx_cast
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dx_cast
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dx_cast
```

## 贡献说明

本算子由内部算子仓 `mt_ops_all/training/mlp_chunk_output_layer` 迁移而来，kernel 计算逻辑保持不变，仅做结构适配。详见同目录 `MIGRATION_REPORT.md`。
