# ApplyAdamD (ascend910b)

`ApplyAdamD` 按 Adam 算法对参数张量 `var` 做单步更新。"_d" 变体与 `ApplyAdam` 计算逻辑相同，
但除原地更新 `var` 外，**额外输出更新后的 `m`、`v`**（3 个 ref 输出与对应输入原地同址）。

> 算子原型已标注 **DEPRECATED**（建议使用 `ApplyAdam`）。本实现仅补 **ascend910b**（Atlas A2 系列，
> DAV_2201）端侧原生 AscendC 路径，沿用既有 IR（10 输入 / 3 输出 / 2 属性），无 aclnn，仅 GE 图模式调用。

## 数学公式

```
lr_t      = lr * sqrt(1 - beta2_power) / (1 - beta1_power)
m_new     = m + (1 - beta1) * (grad - m)        ≡  beta1 * m + (1 - beta1) * grad
v_new     = v + (1 - beta2) * (grad*grad - v)   ≡  beta2 * v + (1 - beta2) * grad*grad
numerator = (m_new * beta1 + (1 - beta1) * grad)  if use_nesterov  else  m_new
var_new   = var - lr_t * numerator / (epsilon + sqrt(v_new))
```

两分支分母均使用**更新后**的 `v_new`。

## 接口

| 角色 | 名称 | 说明 |
|------|------|------|
| Inputs (10) | var, m, v | 同形张量（ref / 原地） |
|  | beta1_power, beta2_power, lr, beta1, beta2, epsilon | 标量 [1] |
|  | grad | 梯度张量（同形） |
| Outputs (3) | var, m, v | 原地更新，shape/dtype = 对应输入 |
| Attrs (2) | use_locking, use_nesterov | bool，默认 false |

- **支持 dtype**：bfloat16 / float16 / float32（10 输入与 3 输出 dtype 必须与 `var` 一致）。
- **内部计算**：统一升精度到 FP32（fp16/bf16 经 Cast-up→FP32→Cast-down(RINT)），满足社区精度阈值。
- **支持芯片**：Ascend910B（DAV_2201）。

## 实现要点

- 范式：Elementwise（同形张量 + 标量参数，逐元素独立计算）。
- 单一 tiling：元素总数多核切分（`GetCoreNumAiv` 动态核数）+ UB 切分 + 双缓冲流水（CopyIn/Compute/CopyOut）。
- TilingKey：`D_T(fp16/bf16/fp32) × USE_NESTEROV(0/1)` 共 6 组合（模板编程 + `ASCENDC_TPL_SEL`）。
- 6 个标量为运行期 GM [1] 张量，kernel 在 `Init` 中 `DataCopyPad`→UB→`GetValue` 一次性读取（fp16/bf16 经 `Cast` 升精度），不入热路径。
- 尾块/非对齐由 `DataCopyPad`（按字节 blockLen）统一处理；空 Tensor / rank0 由 tiling + kernel `Process` 早退处理。

## 目录结构

```
experimental/optim/apply_adam_d/
├── CMakeLists.txt              # SUPPORT_COMPUTE_UNIT=ascend910b, ACLNNTYPE aclnn_exclude
├── op_host/                    # def / infershape / tiling
├── op_kernel/                  # apply_adam_d.{cpp,h} + tiling_data.h + tiling_key.h + CMakeLists(add_kernel_sources ascend910b)
└── op_graph/                   # apply_adam_d_proto.h（REG_OP，承接现有 IR）
```

## 构建

```bash
bash build.sh --pkg --experimental --soc=ascend910b --ops=apply_adam_d -j16
```
