# MlpChunkOutputLayerMatmulBwdDW

## 产品支持情况

| 产品 | 是否支持 |
| ---- | -------- |
| Ascend 910B (ascend910b) | √ |
| Ascend 910_93 (ascend910_93) | √ |

## 功能说明

输出层反向对权重的梯度。

公式：

```
C[b] = A[b] @ B，A[transA], B[transB] 由属性决定。
```

## 参数说明

### 输入

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `A` | 输入 | 3 维，[chunk,M,K]（transA=true 时为 [chunk,K,M]） | bf16 / float |
| `B` | 输入 | 2 维，[K,N]（transB=true 时为 [N,K]） | bf16 / float |

### 输出

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `C` | 输出 | 3 维，[chunk,M,N] | bf16 / float |

### 属性

| 参数名 | 类型 | 说明 | 默认值 |
| ------ | ---- | ---- | ------ |
| `transA` | bool | A 是否转置 | false |
| `transB` | bool | B 是否转置 | false |

## 约束说明

- 仅支持 910B / 910_93（arch22）
- A 为 3 维、B 为 2 维、C 为 3 维

## 算子实现说明

Cube 分块 Matmul，逐 chunk 计算并写回；tilingKey 编码 dtype 与转置组合。（本次不提供 ICPU kernel UT）

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_chunk_output_layer_matmul_bwd_dw.cpp](./examples/test_aclnn_mlp_chunk_output_layer_matmul_bwd_dw.cpp)

- op_host infershape/dtype UT：`mlp_chunk_output_layer_matmul_bwd_dw/tests/ut/op_host/test_mlp_chunk_output_layer_matmul_bwd_dw_infershape.cpp`
- 编译与部署命令（cwd 为仓根目录）：

```bash
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dw
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dw
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dw
```

## 贡献说明

本算子由内部算子仓 `mt_ops_all/training/mlp_chunk_output_layer` 迁移而来，kernel 计算逻辑保持不变，仅做结构适配。详见同目录 `MIGRATION_REPORT.md`。
