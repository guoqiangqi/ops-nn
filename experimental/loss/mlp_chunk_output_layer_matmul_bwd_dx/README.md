# MlpChunkOutputLayerMatmulBwdDX

## 产品支持情况

| 产品 | 是否支持 |
| ---- | -------- |
| Ascend 910B (ascend910b) | √ |
| Ascend 910_93 (ascend910_93) | √ |

## 功能说明

输出层反向对输入 x 的梯度（batch 维累加）。

公式：

```
C = sum_b ( A[b] @ B[b] )，A[transA], B[transB] 由属性决定。
```

## 参数说明

### 输入

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `A` | 输入 | 3 维，[chunk,M,K]（transA=true 时为 [chunk,K,M]） | bf16 / float |
| `B` | 输入 | 3 维，[chunk,K,N]（transB=true 时为 [chunk,N,K]） | bf16 / float |

### 输出

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `C` | 输出 | 2 维，[M,N] | bf16 / float |

### 属性

| 参数名 | 类型 | 说明 | 默认值 |
| ------ | ---- | ---- | ------ |
| `transA` | bool | A 是否转置 | false |
| `transB` | bool | B 是否转置 | false |
| `bf16Acc` | bool | 是否使用 bf16 累加 | false |

## 约束说明

- 仅支持 910B / 910_93（arch22）
- A、B 为 3 维、C 为 2 维
- chunk 维在输出上原子累加

## 算子实现说明

MIX Matmul：Cube 计算单 chunk 结果写入 workspace，AIV 侧对 chunk 结果做 fp32 累加并回写；tilingKey 编码 dtype / 转置 / bf16Acc。（本算子本次不提供 ICPU kernel UT，详见 MIGRATION_REPORT.md）

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_chunk_output_layer_matmul_bwd_dx.cpp](./examples/test_aclnn_mlp_chunk_output_layer_matmul_bwd_dx.cpp)

- op_host infershape/dtype UT：`mlp_chunk_output_layer_matmul_bwd_dx/tests/ut/op_host/test_mlp_chunk_output_layer_matmul_bwd_dx_infershape.cpp`
- 编译与部署命令（cwd 为仓根目录）：

```bash
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dx
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dx
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_chunk_output_layer_matmul_bwd_dx
```

## 贡献说明

本算子由内部算子仓 `mt_ops_all/training/mlp_chunk_output_layer` 迁移而来，kernel 计算逻辑保持不变，仅做结构适配。详见同目录 `MIGRATION_REPORT.md`。
