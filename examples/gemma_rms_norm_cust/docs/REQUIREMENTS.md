# REQUIREMENTS — gemma_rms_norm_cust

> broadcast phase_minus2 流程门必填工件（7 段）。复合 (broadcast+reduce) PR6 扩展原则 1：必须含 reduce 子语义补段。

## §1 算子定位

- 算子名：`GemmaRmsNormCust`（cust 后缀，独立于上游 `/workspace/ops-nn/norm/gemma_rms_norm`，**目标 Ascend950PR / Ascend950DT**——上游 aclnn 文档当前不支持这两款，本 cust 工程做平台扩展实现）。
- 类合约：`broadcast+reduce`（primary=broadcast / secondary=reduce），由 `dispatch.py` 校验 MANIFEST-OK。
- 目录：`/workspace/ops-nn/examples/gemma_rms_norm_cust/`（example 示例工程，非 math 上库）。

## §2 计算语义

```
y = x * rstd * (1 + gamma)
其中 rstd = 1 / sqrt( mean(x^2, axis=last-m-dims) + epsilon )
     m = gamma.rank
```

特殊语义（CONFLICT-1 已 RESOLVED）：

- x 含 ±Inf：该 Inf 位 `y = x`（透传），同 R 群其他位 `y = 0`，`rstd = 0`
- x 含 NaN：IEEE 754 标准传播
- 空 Tensor：合法输入，y / rstd 同形状空输出

## §3 输入输出规格

| name | role | dtype | shape | format | non-contig | empty |
|------|------|-------|-------|--------|------------|-------|
| `x` | in | FP16/BF16/FP32 | rank 1-8 | ND | √ | √ |
| `gamma` | in | 同 `x` | `x.shape[n:]`，rank 1-8 | ND | √ | √ |
| `epsilon` | attr | double | scalar | - | - | - |
| `y` | out | 同 `x` | 同 `x` | ND | √ | √ |
| `rstd` | out | FP32 | `x.shape[:n]` | ND | √ | √ |

支持组合（必须）：
- `(fp16, fp16) → (fp16, fp32)`
- `(bf16, bf16) → (bf16, fp32)`
- `(fp32, fp32) → (fp32, fp32)`

不支持：DOUBLE（指令不支持）。

## §4 性能 / 精度目标

- 精度阈值（device 实测 `max_abs_err`）：
  - fp32 `< 1e-5`
  - fp16 `< 1e-3`
  - bf16 `< 5e-3`
- 性能目标：Phase 7c 不设硬指标，但需通过 tamper_verify（无 stub 化）。
- 确定性：默认 true（reduce 顺序固定，cacheBuf bisection 树形累加）。

## §5 reduce 子语义（PR6 复合扩展项 — secondary class addenda）

| 字段 | 值 |
|------|----|
| reducer | `mean` |
| needs_bisection | `true` |
| identity | `0.0f` |
| pad_value | `D_T(0)` |
| post_op | `mul_invRTotal`（host 预算 `1/R_total` 入 TilingData fp32 字段） |
| R 轴范围 | `x.shape[n:]`（与 gamma 同维度，元素积 = R_total） |
| A 轴范围 | `x.shape[:n]`（非归约维度，多核切分轴） |
| Pattern | `AR`（去 1 补 1 + Fuse 后），`axisNum=2`，`isTailR=true` |
| 空 Tensor 行为 | A=0 → 输出空 Tensor 直接返回；R=0 → mean(空) = NaN（IEEE 754 0/0）→ rstd=NaN→y=NaN |

## §6 broadcast 子语义（primary class addenda）

| 字段 | 值 |
|------|----|
| maximum_bro_shape | `(A_0,...,A_{n-1}, R_0,...,R_{m-1})` ≡ `x.shape` |
| 入参 shape 类型 | `x: F`（与 maximum 一致）/ `gamma_padded: B_{0..n-1}`（前补 n 个 1）/ `rstd: B_{n..n+m-1}`（后 m 维为 1）/ `y: F` |
| 去 1 补 1 | gamma 前补 1 对齐 rank；删除所有入参在该轴都为 1 的轴 |
| RANK 支持 | 1~8 |

## §7 风险与未明确项

- ASSUMPTION-1：epsilon 走 fp32 字段下发（double → fp32），最低值 1e-6，无下溢风险。
- ASSUMPTION-2：rstd 输出位置约定为 `x.shape[:n]` shape（aclnn 文档与 numpy/torch 一致）。
- ASSUMPTION-3：非连续 Tensor 由 aclnn 入口在 op_api 层 `Contiguous(x, gamma)` 转连续后入 op_host（cust 实现）。
- DEVIATION-1：平台扩展（aclnn 上游 950PR/DT 标 ×，cust 算子做扩展），用户启动 prompt 已显式 accepted。

完整 reference 对齐表 + 边界实测数值在 `docs/analysis.md`。
