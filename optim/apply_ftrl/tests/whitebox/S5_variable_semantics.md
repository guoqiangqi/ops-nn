# apply_ftrl Step 5 Variable Semantics

> 本文件是 Step 5.2 的 mapper 代码指导书。Step 5.2 必须将本文规则翻译为 `S5_case_mapper.py`，不得重新设计变量语义、rank 覆盖策略、execution value 构造或 shape 组装方案。
> 正文说明使用中文；代码标识符、JSON 字段名、函数名、dtype 名称、源码变量名、case 字段名和伪代码变量名保持原文。

## dtype

- dtype 控制字段：path case 的 `var_dtype`（合法值 `bfloat16` / `float16` / `float32`），network config 的 `dtypes`（字符串，取值同上，如 `float32`）。
- 名称归一化：`var_dtype` / `dtypes` 已是标准 ge 名称，直接作为 mapper dtype，不做别名映射。若出现大小写或空白，转小写并 strip。
- input dtype 同步规则：`var` 使用当前 case 的 dtype；`accum`、`linear`、`grad`、`lr`、`l1`、`l2`、`lr_power` 全部 `sync_with = var`，即所有 input 使用同一个 dtype（等于 `var` dtype）。禁止为不同 input 设置不同 dtype。
- output dtype 规则：output `var` 的 dtype `sync_with = var`，等于 input `var` dtype。

## format

- 所有 input 和 output 默认使用 `ND`（operator model 中 `var.shape.constraints` 明确 "ND format"，其余 input sync 于 var）。
- path case (`S2P2_cases.json`) 和 network config (`S2P1_low_configs.json`) 均无 format 字段，无额外 format 约束，因此全部写 `ND`。
- empty case 和 high data_range case 必须继承原始 low case 的 format（`ND`），不得修改。

## input shapes

算子共 8 个 input，全部为 tensor descriptor（写入 Mapper-v1 的 `inputs`）：

- 主输入判定：`var` 是主输入。`totalElements`（path case）或 `var_shape`（network config）描述 `var` 的规模。
- 依赖 input：`accum`、`linear`、`grad` 的 rank/shape `sync_with = var`，即它们的 shape 必须与 `var` 完全相同（逐轴相等）。
- 标量 input：`lr`、`l1`、`l2`、`lr_power` 为 scalar tensor，rank 约束 `min=0, max=1`，shape 约束 "0-D 或 shape size 1 (numel==1)"，dtype 等于 var dtype。

### shape assembly plan（Step 5.2 直接实现）

存在 `shape_contribution.shape_relation`：`totalElements = product(var.shape)`；`representative = var.shape=[totalElements]` 为 rank-1 代表；任何元素数等于 `totalElements` 的 shape 均合法，且 `accum/linear/grad` 必须与 `var` 同 shape。据此：

path low case（来源 `S2P2_cases.json`，字段 `totalElements`、`var_dtype`、`path`、`key`、`_group`）的组装规则：

1. 取 `te = totalElements`（path low case 的 `te` 均为正：294 / 61 / 332）。
2. 选定 `target_rank`：按 case 在 `S2P2_cases.json` 中的出现序号 `idx`（从 0 起）循环取值 `target_rank = (idx % 8) + 1`，覆盖目标 rank 集合 1..8。
3. 组装 `var.shape`：把全部元素量放在最后一轴，前置 `(target_rank - 1)` 个 `1`：
   `var_shape = [1] * (target_rank - 1) + [te]`
   该式对任意 `target_rank` 都满足 `product(var_shape) == te`，且轴数等于 `target_rank`。
4. `accum.shape = linear.shape = grad.shape = list(var_shape)`（逐值复制，与 var 同 shape）。
5. 标量 input `lr/l1/l2/lr_power` 的 shape 统一取 `[1]`（rank-1，numel==1）。这是 numel==1 合法采样；0-D `[]` 也合法，但本 mapper 固定使用 `[1]` 保持稳定。

network low case（来源 `S2P1_low_configs.json`）的组装规则：

1. 直接使用 config 的显式 shape：`var_shape`、`accum_shape`、`linear_shape`、`grad_shape`、`lr_shape`、`l1_shape`、`l2_shape`、`lr_power_shape`，逐一映射到对应 input 的 `shape`。
2. dtype 使用 config 的 `dtypes`。
3. network config 已保证 `accum/linear/grad` 与 `var` 同 shape、标量为 `[1]`，mapper 不再改写；若某 shape 字段缺失则报 Step 2 语义产物不完整，不猜测。

伪代码：

```
def assemble_path_inputs(case, idx):
    te = int(case["totalElements"])
    target_rank = (idx % 8) + 1
    var_shape = [1] * (target_rank - 1) + [te]
    main = list(var_shape)
    return {
        "var": main, "accum": list(main), "linear": list(main), "grad": list(main),
        "lr": [1], "l1": [1], "l2": [1], "lr_power": [1],
    }

def assemble_network_inputs(cfg):
    s = cfg["shapes"]
    return {
        "var": s["var_shape"], "accum": s["accum_shape"],
        "linear": s["linear_shape"], "grad": s["grad_shape"],
        "lr": s["lr_shape"], "l1": s["l1_shape"],
        "l2": s["l2_shape"], "lr_power": s["lr_power_shape"],
    }
```

## shape coverage plan

- 主输入 `var` 合法维度结构覆盖目标：rank 覆盖目标集合为 operator model 声明的 `rank.min=1 .. rank.max=8`，即 rank ∈ {1,2,3,4,5,6,7,8}。
- path low case 通过 `target_rank = (idx % 8) + 1` 循环覆盖 rank；当前 `S2P2_cases.json` 有 3 个 path case，覆盖 rank {1,2,3}。network config 追加 rank {1,2}（`[1000000]` 为 rank-1，`[100000,1]` 为 rank-2）。若 path case 数量增加，循环规则自动向 rank 4..8 扩展。
- 未被现有 low 事实覆盖的 rank（4..8）不额外造 case，因 low 档以路径+网络+空 tensor 覆盖为准，rank 覆盖受限于上游枚举出的 path/network 事实数量；此为已知且可接受的覆盖子集。
- 依赖 input（`accum/linear/grad`）与 output 不作为独立 rank 覆盖目标，恒随 `var` 同结构。

## outputs

- 算子仅 1 个 output：`var`，`param_type = REQUIRED`。
- dtype：`sync_with = var`，等于 input `var` dtype。
- format：`ND`（继承 input 规则）。
- shape：`rule = same_as_input, input = var`（来源 `apply_ftrl_infershape.cpp:54`），直接复用 input `var` 的 shape。
- 无 optional output，无 TensorList output，无 placeholder；output 任何层级不得包含 `data_range`。
- `derive_outputs(inputs, attributes, const_inputs, meta)` 实现：读取 `inputs["var"]` 的 dtype/format/shape，构造 output `var`（同 dtype、同 format `ND`、同 shape、`param_type=REQUIRED`）。

## execution values

- `attributes`：operator model `attributes = []`，算子无任何 `.Attr(...)` 注册，因此每个 mapped case 的 `attributes` 恒为 `{}`（空对象）。
- `const_inputs`：operator model 无 `.ValueDepend()` 标记的 const input，因此 `const_inputs` 恒为 `{}`（空对象）。
- `lr`、`l1`、`l2`、`lr_power` 虽在语义上是标量超参，但在算子接口中是 **tensor input**（出现在 operator model `inputs` 列表，为 REQUIRED tensor descriptor），必须写入 Mapper-v1 的 `inputs`（带 shape/dtype/format/param_type），禁止写入 `const_inputs` 或 `attributes`。
- 仅用于 dtype / shape / meta、不得进入 `attributes` 或 `const_inputs` 的字段：`var_dtype`、`dtypes`（→ dtype）；`totalElements`、`*_shape`（→ shape）；`path`、`key`、`_group`、`network_name`、`layer_context`（→ meta）。

## network mapping

- network config → `inputs`：见 shape assembly plan 的 `assemble_network_inputs`，各 `*_shape` 映射到对应 input 的 shape，`dtypes` 映射到所有 input 的 dtype。
- network config → `outputs`：由 `derive_outputs` 从 `var` 派生。
- network config → `attributes` / `const_inputs`：均为 `{}`（算子无 attr / const input）。
- network-only 信息（`network_name`、`layer_context`、原始 `dtypes` 字符串）写入 `meta`。

## mapper notes

- 保留 meta 字段：path case 写入 `source="path"`、`path`、`key`、`_group`、`totalElements`、`target_rank`；network case 写入 `source="network"`、`network_name`、`layer_context`。具体 meta key 以 `S5_case_json_schema.md` 为准，本节只列语义。
- 边界条件：path low case 的 `totalElements` 均为正；`totalElements==0` 的空 tensor 由 Step 5.3 固定脚本机械追加，Step 5.2 不生成 empty case。
- 禁止猜测项：dtype 只能来自 `var_dtype` / `dtypes`；shape 只能来自 `totalElements` 采样或 network 显式 shape；不得虚构 attribute、const input、format 或 optional 张量；`accum/linear/grad` 恒等于 `var` shape，不得 broadcast 或改 rank。
