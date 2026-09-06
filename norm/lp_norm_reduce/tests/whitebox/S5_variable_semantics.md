# lp_norm_reduce Step 5 Variable Semantics

> 本文件是 Step 5.2 的 mapper 代码指导书。Step 5.2 必须将本文规则翻译为 `S5_case_mapper.py`，不得重新设计变量语义、rank 覆盖策略、execution value 构造或 shape 组装方案。
> 正文说明使用中文；代码标识符、JSON 字段名、函数名、dtype 名称、源码变量名、case 字段名和伪代码变量名保持原文。

## dtype

- dtype 控制字段：path case 的 `x_dtype`；network config 的 `dtypes`。
- 合法值：`float16`、`float32`、`bfloat16`（来自 `S2P1_operator_model.json` inputs[0].dtype.values）。字段值已是规范名称，无需归一化；若脚本遇到域外值，必须显式报错终止，禁止静默修正。
- input/output dtype 同步规则：`x.dtype` = 控制字段值；output `y.dtype` 恒等于 `x.dtype`（operator model outputs[0].dtype.sync_with = "x"）。
- dtype 不进 TilingKey（per-dtype binary 承载），只写入 input/output descriptor，不写入 `attributes` / `const_inputs`。

## format

- 所有 input / output 的 format 固定 `ND`。path case 字段（`_group`、`x_dtype`、`path`、`key`、`axesEmpty_`、`p_`）、network config 字段（`network_name`、`layer_context`、`shapes`、`dtypes`）与 operator model 均不含 format 约束。
- empty case（Step 5.3）与 high data_range case（Step 5.4）由固定脚本继承原始 low case 的 format，mapper 无需特殊处理。

## input shapes

- 主输入：`x`（唯一输入，REQUIRED）。无依赖 input、无 optional input。
- `S2P1_tiling_glossary.md` 所有条目的 `shape_contribution` 均为 `-`，不存在 product / shape_size / aligned_size 形状变量，因此采用默认 shape 采样方案。
- shape 来源分两类：
  - path case：shape 由下方默认采样方案生成。
  - network config：x shape 直接取 config 的 `shapes.x_shape`，原样使用，不修改。

### 默认 shape 采样方案（path case，可直接实现）

```python
# case_index = 该 case 在 S2P2_cases.json 中的 0 基文件序号
#（即模板静态区传入 build_low_base_case 的 index 参数，由其写入 meta.case_index 供下游使用）
R_full = [0, 1, 2, 3, 4, 5, 6, 7, 8]      # axesEmpty_ == true 轮转序列
R_part = [1, 2, 3, 4, 5, 6, 7, 8]         # axesEmpty_ == false 轮转序列

rank = R_full[case_index % 9] if axesEmpty_ else R_part[case_index % 8]

def make_shape(rank, case_index):
    if rank == 0:
        return []
    if rank <= 4:
        return [2 + ((case_index + i) % 5) for i in range(rank)]   # 每轴 2..6
    return [2] * (rank - 1) + [16]                                  # rank>=5，控制元素量
```

- rank 选择是无跨 case 状态的确定性函数，仅依赖 `case_index` 与 `axesEmpty_`。当前 `S2P2_cases.json` 共 42 个 path case（`axesEmpty_` true/false 各 21 个），两个轮转序列均完整覆盖两轮以上，rank 0..8 全覆盖。

- 单轴上限：rank ≤ 4 时每轴 ∈ [2,6]；rank ≥ 5 时前 rank-1 轴为 2、末轴为 16。
- 元素量上限：rank = 8 时 2^7 × 16 = 2048；rank ≤ 4 时 ≤ 6^4 = 1296。
- 0 维输入（rank=0，shape=[]）只能配 axes=[]；非空 axes 的 case rank ≥ 1。

### axes 构造规则（path case）

```python
if axesEmpty_:
    axes = []                                  # 空列表 → 全轴归约（含 0 维输入）
else:
    if case_index % 3 == 0:
        axes = [0]                             # 正轴形式，rank >= 1 保证合法
    elif case_index % 3 == 1:
        axes = [-1]                            # 负轴形式
    else:
        axes = [-2, -1] if rank >= 2 else [-1] # 多轴形式
```

- axes 元素域要求：每个元素 ∈ [-rank, rank)；上述伪代码产出值天然满足（[0] 需 rank≥1，[-2,-1] 需 rank≥2，均有守卫）。
- 不生成重复轴（重复轴不影响输出 shape，无需覆盖）。

### base case 与 shape case 的执行位置

- `build_low_base_case(record, "path", index)` 按本方案直接产出完整 base case：`inputs.x.shape` 与 `attributes`（含 axes、keepdim）均为上述规则的最终值；同时把 `case_index`（即 index 参数）写入 `meta.case_index`，`axesEmpty_`、`p_`、`path`、`key`、`_group` 原样保留在 meta。
- `make_path_shape_case(case)` 从 `meta.case_index` 与 `meta.axesEmpty_` 出发，用同一规则幂等重算 rank、`inputs.x.shape`、`attributes.axes`、`attributes.keepdim` 并写入 case，再调用 `derive_outputs(inputs, attributes, const_inputs, meta)` 重新写入完整 `outputs`。`attributes.p` 与 `attributes.epsilon` 保持 base case 值不变。

## shape coverage plan

- 主输入 `x` rank 覆盖目标：0..8 全覆盖，无 rank 过滤。
  - `axesEmpty_ == true` 的 case 沿 `R_full = [0,1,2,3,4,5,6,7,8]` 循环，覆盖 0 维输入 + 全轴归约（含 0 维标量输出）路径。
  - `axesEmpty_ == false` 的 case 沿 `R_part = [1,2,3,4,5,6,7,8]` 循环（0 维与非空 axes 互斥，故 0 不入序列）。
- network case 的 rank 由 `shapes.x_shape` 决定，不作为独立覆盖目标；依赖 input 与 output 不作为独立覆盖目标。
- operator model rank 范围（min 0, max 8）全部覆盖，无过滤原因需要说明。

## outputs

- 唯一 output：`y`，param_type `REQUIRED`，dtype = `x.dtype`，format `ND`。
- output shape 派生规则（`derive_outputs(inputs, attributes, const_inputs, meta)` 直接实现）：

```python
def derive_y_shape(x_shape, axes, keepdim):
    rank = len(x_shape)
    if rank == 0:
        return []                        # 0 维输入 → 0 维标量，与 keepdim 无关
    if len(axes) == 0:
        red = set(range(rank))           # axes 空 → 全轴归约
    else:
        red = set()
        for a in axes:
            red.add(a + rank if a < 0 else a)   # 负轴按 axis + rank(x) 归一
    out = []
    for i in range(rank):
        if i in red:
            if keepdim:
                out.append(1)            # keepdim=true 归约维保留为 1
        else:
            out.append(x_shape[i])       # 非归约维保留；keepdim=false 删除归约维
    return out
```

- axes 未设置（null）与空列表语义一致，mapper 统一写 `axes=[]`，派生时按全轴归约。
- optional output：不适用（无 optional output，不需要 placeholder）。
- output 任何层级不包含 `data_range`。

## execution values

- `attributes` 每个 case 写全 4 个 operator attribute（均由 `.Attr(...)` 注册）：
  - `p`：path case 取 case 字段 `p_`（int，可为 `2147483647`/`-2147483648`/`0`/`1`/`2`/`3`/负值/≥4）；network case 按 network mapping 章节从 `layer_context` 解析，未命中取默认 `2`。
  - `axes`：path case 按 input shapes 章节构造规则生成；network case 从 `layer_context` 解析，未命中取 `[]`。
  - `keepdim`：path case 取 `case_index % 2 == 1`（覆盖 true/false 两种 infershape 行为）；network case 从 `layer_context` 解析，未命中取 `false`。
  - `epsilon`：固定 `1e-12`（operator model 默认值；reduce 段不参与计算，仅对齐 REG_OP 契约）。
- `const_inputs`：不适用。本算子无 `.ValueDepend()` 标记的 const input，`const_inputs` 写空对象 `{}`。`attributes` 与 `const_inputs` 无同名重复。
- 不得写入 `attributes` / `const_inputs` 的字段（一律进 `meta` 或 descriptor）：
  - `path`、`key`、`_group`、`axesEmpty_`、`p_`（原始字段，映射后原始值保留在 meta）、`source_kind`、`case_index`、`network_name`、`layer_context` 等 tiling/router 信息与 mapper 审计字段。
  - `x_dtype`（dtype 走 input/output descriptor）。
  - shape、format、data_range 信息。

## network mapping

- `shapes.x_shape` → input `x` 的 shape（原样使用）。
- `dtypes` → `x` dtype（`y` 同步）。
- `network_name`、`layer_context` → `meta`（network-only 信息，原文完整保留）。
- execution values 从 `layer_context` 文本做确定性正则解析（仅用于 attributes，不改写 meta 原文）：

```python
m = re.search(r'p=(-?\d+|-?inf)', layer_context)
if m is None:
    p = 2
else:
    tok = m.group(1)
    if tok == 'inf':
        p = 2147483647        # INT_MAX → +inf（operator model p 属性映射）
    elif tok == '-inf':
        p = -2147483648       # INT_MIN → -inf
    else:
        p = int(tok)

m = re.search(r'axes=\[([^\]]*)\]', layer_context)
if m:
    inner = m.group(1).strip()
    axes = [] if inner == '' else [int(t.strip()) for t in inner.split(',')]
else:
    axes = []

m = re.search(r'keepdim=(true|false)', layer_context)
keepdim = (m is not None and m.group(1) == 'true')

epsilon = 1e-12
```

- 解析规则未命中时使用默认值：`p=2`、`axes=[]`、`keepdim=false`、`epsilon=1e-12`。layer_context 中 `p=inf`/`p=-inf` 文本形式按 operator model 的 INT_MAX/INT_MIN 映射转换为整数属性值。
- network case 的 axes 元素同样必须满足 ∈ [-rank(x), rank(x))；若 config 给出的 x_shape 与解析出的 axes 冲突（域外），脚本显式报错终止，禁止静默修正。

## mapper notes

- 保留 `meta` 字段（键名 `source_kind` 对齐 `S5_case_json_schema.md` meta 示例词表）：
  - path case：`source_kind: "path"`、`case_index`（0 基文件序号）、`path`、`key`、`_group`、`axesEmpty_`、`p_`，以及 case 中其他未被消费的字段原样并入（禁止丢弃或改写；`x_dtype` 已进 descriptor，不重复入 meta）。
  - network case：`source_kind: "network"`、`network_name`、`layer_context`，以及 config 中其他未被消费的字段原样并入（`shapes`、`dtypes`、`id` 已被消费，不入 meta）。
- 边界条件：
  - 0 维输入必须 `axes=[]`；非空 axes 必须 rank ≥ 1；axes 元素必须 ∈ [-rank, rank)。
  - path case 默认采样方案每轴 ≥ 2，不含 0 长度轴；network case 的 `x_shape` 原样保留。p=±inf（INT_MAX/INT_MIN）时归约维长度为 0 会 tiling 报错的约束，由 Step 5.3 固定脚本生成 empty case 时自行处理，mapper 不为此调整 path/network case。
- 禁止猜测项：
  - 不得为 `p`、`axes`、`keepdim`、shape、rank 引入本文未定义的取值或策略。
  - 不得读取 tiling / kernel / `_def.cpp` / 注册源码补语义。
  - 域外 dtype、域外 axes、无法满足的 rank/axes 组合必须显式报错终止。
