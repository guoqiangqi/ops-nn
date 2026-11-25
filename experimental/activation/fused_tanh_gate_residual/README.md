# FusedTanhGateResidual

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     待验证  |
|  <term>Atlas A3系列产品</term>   |     待验证  |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：

  残差门控融合算子（Gated Residual Add），实现 `y = x + tanh(gate) * val` 的单核计算。
  该模式是 DiT 类文生图模型 Transformer 块中残差门控的标准表达式（如 Qwen-Image、
  FLUX、MOSS-Image 等模型中每层两处调用）。在 PyTorch eager 模式下，该表达式被
  拆为 Tanh + Mul + Add 三个独立 kernel，中间结果两次落 HBM。本算子将其融合为
  单 kernel，消除中间 HBM 读写。

- 计算公式：

  给定输入张量 x 和 val（形状 (M, N)），门控张量 gate（形状 (1, N)，沿 M 广播），
  进行以下计算：

  $$
  y = x + \tanh(\text{gate}) \times \text{val}
  $$

  其中 tanh 计算结果沿 M 广播（gate 不随 M 变化，每核仅计算一次缓存 UB）。

- 精度说明：

  实现方式为 fp32 中间计算流中插入 3 次 `Cast(bf16, RINT)` 舍入点（分别对应
  torch 三算子链中 tanh 输出、mul 输出、add 输出的 BF16 RNE 舍入序列），
  实现**逐位一致**（`torch.equal = True`）。

- 性能说明：

  | 输入规模 (M, N) | bf16 | 融合前（3 kernel） | 融合后（1 kernel） | 提速 |
  |---|---|---:|---:|---:|
  | (4096, 4096) | Qwen-Image DiT | 0.153 ms | 0.107 ms | 1.43× |
  | (2048, 3072) | FLUX.2 DiT | 0.129 ms | 0.087 ms | 1.49× |
  | (1024, 2048) | MOSS-Image DiT | 0.127 ms | 0.085 ms | 1.51× |
  | (128, 64) | 极小 | 0.161 ms | 0.086 ms | 1.88× |
  | (8192, 2048) | 极大 | 0.156 ms | 0.121 ms | 1.29× |

  （实测环境：Ascend 910B3 / CANN 9.1.0 / torch_npu 2.10.0.post4，2026-11-20）

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|--------|------------|------|---------|---------|
| x | 输入 | 公式中的输入x（主干隐状态），(M, N) 2D 连续 | BFLOAT16 | ND |
| gate | 输入 | 公式中的输入gate（调制门控），(1, N) 1D 连续，沿 M 广播 | BFLOAT16 | ND |
| val | 输入 | 公式中的输入val（注意力/MLP 输出），(M, N) 2D 连续 | BFLOAT16 | ND |
| y | 输出 | 公式中的输出y，(M, N) 2D 连续，与 x 同形状同数据类型 | BFLOAT16 | ND |

## 约束说明

- N 必须为 16 的倍数且不大于 4096（UB 192KiB 容量约束）（32B 对齐 + UB 容量约束）
- M 任意（host TilingFunc 自动分配各核行数）；
gate 必须为 (1, N)；val 必须与 x 同形状
- 所有输入必须为连续 ND 布局

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|--------|------|
| aclnn调用 | [test_fused_tanh_gate_residual](./tests/test_fused_tanh_gate_residual.py) | 通过 aclnn 两段式接口调用 FusedTanhGateResidual 算子（含三模型精度对拍与性能基准）。 |

### aclnn 调用示例（PyTorch shim）

```cpp
// 两段式调用：GetWorkspaceSize + Execute（必须传当前流）
aclTensor *ax = MakeAclTensor(x);
aclTensor *ag = MakeAclTensor(gate);
aclTensor *aa = MakeAclTensor(val);
aclTensor *ay = MakeAclTensor(y);
uint64_t wsSize = 0;
aclOpExecutor *executor = nullptr;
aclnnFusedTanhGateResidualGetWorkspaceSize(ax, ag, aa, ay, &wsSize, &executor);
aclrtStream curStream = c10_npu::getCurrentNPUStream(x.device().index()).stream();
aclnnFusedTanhGateResidual(ws, wsSize, executor, curStream);
```

> **注意**：Execute 调用必须传 `getCurrentNPUStream()` 而非 `nullptr`。传 `nullptr`
> 会导致算子跑在默认流与 PyTorch 当前流**无序执行**——在异步流水线中读到未写完
> 的输入。此问题在孤立微基准中不会暴露（输入早已写好），仅在模型流水线内触发。

### PyTorch 链等价性验证

```python
# 融合核 vs 原始 3 算子链，逐位一致
y = fused_tanh_gate_residual(x, gate, val)  # 自研单核
ref = x + torch.tanh(gate) * val            # torch 3 kernel
torch.equal(y, ref)  # True
```

## 参考实现

- op_host：算子定义、TilingFunc（行分配）、InferShape
- op_kernel：Ascend C kernel（单核，TQue 双缓冲，fp32 中间 + 3 次 bf16 RNE 舍入点）
- tests：三模型（Qwen/FLUX/MOSS）精度对拍 + 性能基准
