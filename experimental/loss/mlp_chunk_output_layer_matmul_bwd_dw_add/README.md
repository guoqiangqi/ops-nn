# MlpChunkOutputLayerMatmulBwdDWAdd

## 产品支持情况

| 产品 | 是否支持 |
| ---- | -------- |
| Ascend 910B (ascend910b) | √ |
| Ascend 910_93 (ascend910_93) | √ |

## 功能说明

权重梯度 matmul 后与偏置矩阵相加。

公式：

```
D[b] = A[b] @ B + C[b]，A[transA], B[transB] 由属性决定。
```

## 参数说明

### 输入

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `A` | 输入 | 3 维，[chunk,M,K] | bf16 / float |
| `B` | 输入 | 2 维，[K,N] | bf16 / float |
| `C` | 输入 | 3 维，[chunk,M,N]（偏置） | bf16 / float |

### 输出

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `D` | 输出 | 3 维，[chunk,M,N] | bf16 / float |

### 属性

| 参数名 | 类型 | 说明 | 默认值 |
| ------ | ---- | ---- | ------ |
| `transA` | bool | A 是否转置 | false |
| `transB` | bool | B 是否转置 | false |

## 约束说明

- 仅支持 910B / 910_93（arch22）
- 不支持 fp32 A/B 搭配 bf16 偏置

## 算子实现说明

MIX Matmul：Cube 结果写 workspace，AIV 侧读回并与偏置 C 相加得到 D；tilingKey 编码 dtype 与转置组合。（本次不提供 ICPU kernel UT）

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_chunk_output_layer_matmul_bwd_dw_add.cpp](./examples/test_aclnn_mlp_chunk_output_layer_matmul_bwd_dw_add.cpp)

- op_host infershape/dtype UT：`mlp_chunk_output_layer_matmul_bwd_dw_add/tests/ut/op_host/test_mlp_chunk_output_layer_matmul_bwd_dw_add_infershape.cpp`
- 编译与部署命令（cwd 为仓根目录）：

```bash
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dw_add
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dw_add
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dw_add
```

## 贡献说明

本算子由内部算子仓 `mt_ops_all/training/mlp_chunk_output_layer` 迁移而来，kernel 计算逻辑保持不变，仅做结构适配。详见同目录 `MIGRATION_REPORT.md`。
