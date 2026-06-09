# aclnnLambApplyWeightAssign

> 与 `<workdir>/docs/REQUIREMENTS.md` 等价对齐；dtype 矩阵 / shape 约束 / 精度阈值字段值与需求文档**完全一致**。

---

## 产品支持情况

| 产品 | 是否支持 | 备注 |
|------|---------|------|
| Atlas A5 推理系列 / Ascend 950PR (arch35 / DAV_3510)        | ✅ 主目标   | 本算子目标平台 |
| Atlas A5 训练系列 / Ascend 950DT (arch35 / DAV_3510)        | ⚠️ 待评估   | 同 arch35 架构，预计兼容；§-2 阶段不锁定，留待 §0 环境探测后确认 |
| Atlas A2 / A3 训练推理系列 / Ascend 910B / 910_93 (DAV_2201) | ❌ 不支持 | 本算子按 arch35 RegBase VF 链设计；如需 A2/A3 支持，需走非本 skill 路线另行设计 |
| Ascend 310P / 310B / 910 (旧代际)                            | ❌ 不支持 | 同上 |

---

## 功能说明

- **算子功能**：LAMB（Layer-wise Adaptive Moments optimizer for Batch training）优化器的"权重赋值/最终参数更新"融合算子；与 `aclnnLambApplyOptimizerAssign` 配对使用，承担 LAMB 优化器循环的最后一步：基于 `w_norm` 与 `g_norm` 计算 trust ratio（含 `w_norm > 0` / `g_norm > 0` 双重保护）、缩放 `update`、从 `input_param` 中减去最终 `ratio_update_with_lr`，得到新参数 `out_param`。

- **计算公式**：

```text
g_norm_plus = where(g_norm == 0, g_norm + 1, g_norm)
w_over_g    = w_norm / g_norm_plus
inner_sel   = where(g_norm > 0, w_over_g, 1.0)
ratio       = where(w_norm > 0, inner_sel, 1.0)

update_with_lr       = update * inputlr
ratio_update_with_lr = ratio  * update_with_lr

out_param = input_param - ratio_update_with_lr
```

- **NumPy 广播规则**：2 个主张量 `update / input_param` 同 shape；3 个 scalar 张量 `w_norm / g_norm / inputlr` shape=(1,)，广播到主张量 shape 后逐元素计算。

---

## 函数原型

```c
aclnnStatus aclnnLambApplyWeightAssignGetWorkspaceSize(
    const aclTensor* input0,
    const aclTensor* input1,
    const aclTensor* input2,
    const aclTensor* input3,
    const aclTensor* inputParam,
    aclTensor*       outParam,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor);

aclnnStatus aclnnLambApplyWeightAssign(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream);
```

> OpDef Input/Output 命名已对齐内置原型 `LambApplyWeightAssign`：input `input0`(w_norm) / `input1`(g_norm) / `input2`(inputlr) / `input3`(update) / `input_param`，output `input_param`（与输入同名，in-place 语义）。ACLNN 接口由框架按 Input/Output 名生成对应 CamelCase 形参。apt.cpp 中 DTYPE 别名为 `DTYPE_W_NORM`（基于 Input(0)=`input0`，trap-019 防御）。

---

## 参数说明

### 输入参数（5 个）

| 参数 | 方向 | 类型 | shape | dtype | format | 含义 |
|------|------|------|-------|-------|--------|------|
| `input0`     | in | aclTensor* | (1,)                              | fp16 / fp32 | ND | 权重 L2 范数 w_norm（标量张量） |
| `input1`     | in | aclTensor* | (1,)                              | 同 `input0` | ND | 梯度 L2 范数 g_norm（标量张量） |
| `input2`     | in | aclTensor* | (1,)                              | 同 `input0` | ND | 学习率 inputlr（标量张量） |
| `input3`     | in | aclTensor* | (d0, d1, ..., d_{R-1})，1 ≤ R ≤ 8 | 同 `input0` | ND | 来自 `aclnnLambApplyOptimizerAssign` 的更新方向 update，主张量坐标系 `M` |
| `input_param`| in | aclTensor* | 同 `input3`                       | 同 `input0` | ND | 当前参数张量（in-place 写回为输出 `input_param`） |

### 输出参数（1 个）

| 参数 | 方向 | 类型 | shape | dtype | format | 含义 |
|------|------|------|-------|-------|--------|------|
| `input_param` | out | aclTensor* | 同 `input3` | 同 `input0` | ND | 新参数 = `input_param - ratio * update * inputlr`（与输入 `input_param` 同名，in-place 语义；v1 OpDef 不显式声明 inplace attr） |

### 工作空间与 executor

| 参数 | 方向 | 类型 | 含义 |
|------|------|------|------|
| `workspaceSize` | out | uint64_t*       | 框架填写，调用方按返回值分配 workspace |
| `executor`      | out | aclOpExecutor** | 框架填写，第二段调用 `aclnnLambApplyWeightAssign` 时传入 |
| `workspace`     | in  | void*           | 调用方按 `workspaceSize` 分配的设备内存 |
| `stream`        | in  | aclrtStream     | 异步执行流 |

---

## 返回值

| 返回值 | 含义 |
|--------|------|
| `ACLNN_SUCCESS`                     | 成功 |
| `ACLNN_ERR_PARAM_NULLPTR`           | 任意必填指针参数为 nullptr |
| `ACLNN_ERR_PARAM_INVALID`           | 参数不合法（dtype 不在支持矩阵 / shape 非法 / rank 越界 / 0-size tensor / 主张量 `input3` 与 `input_param` shape 不一致 / scalar 张量 shape ≠ (1,) / 5 个 input + 1 个 output dtype 不一致 等） |
| `ACLNN_ERR_INNER`                   | 内部错误（Tiling/Kernel 启动失败等，详见 plog） |

---

## 约束说明

### Shape 约束

- 主张量 `input3` 与 `input_param` 必须 **shape 完全一致**，rank 范围 `1 ≤ R ≤ 8`（按 RANK=4 / RANK=8 两档模板分档编译）
- 3 个标量张量 `input0 / input1 / input2` 必须 shape = `(1,)`
- 输出张量 `input_param` shape 与主张量一致
- 不支持 0-size tensor（任意维度 = 0 时返回 `ACLNN_ERR_PARAM_INVALID`）
- 元素总量上限 `prod(shape) ≤ INT32_MAX`

### Dtype 约束

- 5 个输入 + 1 个输出 dtype 必须**完全一致**（同为 fp16 或同为 fp32）
- 支持 dtype 矩阵：

| dtype | 是否支持 | 内部计算路径 |
|-------|---------|-------------|
| fp32 (DT_FLOAT)   | ✅ | 原 dtype 直算 |
| fp16 (DT_FLOAT16) | ✅ | CopyIn 后 Cast 到 fp32 计算（含 Div 必须升精度），CopyOut 前 Cast 回 fp16 |
| bf16 (DT_BF16)    | ❌ | arch35 数学 intrinsic 不支持 bf16，且 TBE 参考实现无 bf16 路径，OpDef **不**注册 DT_BF16 |
| 其他              | ❌ | 不在支持矩阵内 |

### 精度阈值

| dtype | atol | rtol |
|-------|------|------|
| fp32  | 1e-5 | 1e-5 |
| fp16  | 1e-3 | 1e-3 |

### Inplace / 别名约束

- v1 默认 **不声明** inplace attr：输出 `input_param` 与任意 input 不共用 GM 地址（默认独立 output GM）
- 内置原型中输出与输入同名 `input_param`（in-place 语义）；调用方若需输出复用输入 `input_param` 的 GM 地址（in-place 写回），需在框架层（ge graph）显式申明地址相同；本算子 Kernel 不依赖也不假设地址重合
- 5 个 input 之间互不共用 GM
- `input3`（update）在算子内部仅被读取（参与 `update_with_lr` 计算），不被覆写

### 数学约束

- `gNorm ≥ 0`：L2 范数定义即非负；本算子在 `gNorm == 0` 位置走 `vcmpsel(g_norm == 0, g_norm + 1, g_norm)` 替换分母为 1 的旁路（最终 ratio 路径再用 `vcmpsel(g_norm > 0, w_over_g, 1)` 选回 1，等价于把"零范数 → ratio=1"的语义安全实现）
- `wNorm ≥ 0`：同上，`wNorm == 0` 时 ratio 直接退化为 1
- `inputLr` 可正可负（v1 不强校验符号）

### 平台约束

- 仅在 Ascend 950PR (arch35 / DAV_3510) 验证；A2/A3 / 910B / 910_93 / 310 系列不支持
- CANN 版本要求：9.0.0（已知 `cann-9.0.0-beta.2`，最终版本号待 `<workdir>/env_status.md` §0 环境探测后回填）

---

## 调用示例

<TODO: ops-math 框架自动生成 aclnn C API 后回填；本 skill 不提供 PyTorch binding>

---

## 修订记录

| 版本 | 日期 | 修改人 | 修改内容 |
|------|------|--------|----------|
| v1.0 | 2026-05-28 | distillate_brocast architect subagent | 首版（与 REQUIREMENTS.md v1.0 字段值一一对齐） |
