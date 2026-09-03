# l2_normalize Step 5 Variable Semantics

> 本文件是 Step 5.2 的 mapper 代码指导书。Step 5.2 必须将本文规则翻译为 `S5_case_mapper.py`，不得重新设计变量语义、rank 覆盖策略、execution value 构造或 shape 组装方案。
> 正文说明使用中文；代码标识符、JSON 字段名、函数名、dtype 名称、源码变量名、case 字段名和伪代码变量名保持原文。

## dtype

- dtype 控制字段：path case 的 `x_dtype`（`S2P2_param_def.json.dtype_tensors[0].param == "x_dtype"`）；network config 的 `dtypes` 字段。
- 合法值：`"float16"` / `"float32"`（operator model `inputs[x].dtype.values`）。
- 名称归一化：直接使用小写字符串，无需映射。
- input/output 同步：`x.dtype = x_dtype`；`y.dtype` sync_with `x` → 同值。无其它 tensor。

## format

- 所有 input/output 的 format 固定 `"ND"`（operator model shape constraints；binary.json ND）。
- 本算子不存在 per-path/per-config format 约束分支；empty case 与 high data_range case 继承原 low case 的 `ND`，不得修改。

## input shapes

主输入：`x`（唯一输入）。依赖 input：无。shape assembly plan 按 case 来源分两类：

### A. path case（来自 `S2P2_cases.json`）

按 `_group` 分组构造。构造用的 pool 维度（`info.a1Size` / `info.rSize` / `info.innerA0Size` 等）取 case 字段原值，禁止修改；构造变体仅改变维度切分方式，不改变语义量。

**G1（T1K1, key 1）**：字段 `info.totalNum==0`（固定），`info.rSize=R`（pool）。
```
x.shape = [0, R]        # rank 2，totalNum = 0*R = 0
axis = [1]
```

**G2（T2K1, key 256）**：字段 `axisList.empty()==true`（固定），`info.totalNum=N`（pool，N≥1）。
```
按 G2 内 0-based 序号 i 轮转（i = 该 case 在 G2 映射顺序中的序号）：
  i % 3 == 0 → rank-1: x.shape = [N]
  i % 3 == 1 → rank-2: g = min(d for d in [2..isqrt(N)] if N % d == 0)，无则 g=1
                 x.shape = [g, N // g]
  i % 3 == 2 → rank-3: 若 N 可拆出两个 ≥2 因子 g1,g2（g1*g2 ≤ N）→ x.shape = [g1, g2, N//(g1*g2)]
                 否则退回 rank-2 构造
axis = []               # 空列表（axisList.empty()==true）
```

**G3（T3K1 513 / T3K2 769）**：字段 `info.segCount==1`、`info.a0Size==1`、`info.rSize=R`（dtype 特定边界内），pool `info.a1Size=A`。
```
按 G3 内 0-based 序号 i 轮转：
  i % 3 == 0 → A == 1: rank-1: x.shape = [R], axis = [0]
               A > 1:  rank-2: x.shape = [A, R], axis = [1]
  i % 3 == 1 → rank-3: x.shape = [A, 1, R], axis = [2]      # size-1 A 维消除路径
  i % 3 == 2 → A 可因子分解 (a1*a2==A, a1,a2≥2): rank-3: x.shape = [a1, a2, R], axis = [2]  # 前导 A 合并
               否则退回 i%3==1 构造
```
验证语义：三种构造折叠后均有 `segCount==1, a0Size==1, rSize==R, a1Size==A`。

**G4（T4K1, key 1025）**：字段 `info.segCount==1`、`info.a0Size=A0`（≥2），pool `info.rSize=R`、`info.a1Size=A`。
```
按 G4 内 0-based 序号 i 轮转：
  i % 3 == 0 → rank-3: x.shape = [A, R, A0], axis = [1]
  i % 3 == 1 → A0 可因子分解 (a1*a2==A0, a1,a2≥2): rank-4: x.shape = [A, R, a1, a2], axis = [1]  # 尾部 A 合并
               否则退回 rank-4: x.shape = [A, R, A0, 1], axis = [1]   # 尾部 size-1 A 消除
  i % 3 == 2 → rank-4: x.shape = [A, R, A0, 1], axis = [1]
```
验证语义：折叠后 `segCount==1, a0Size==A0, rSize==R, a1Size==A`。

**G5（T5K1, key 1281）**：字段 `info.segCount=S`；entry 决定 `info.a1Size=A`、`info.innerA0Size=I`（S=4 时其中一个恒为 1），pool `info.rSize=R`。
```
交替序列构造（确定性，中间 A 维固定 2，非首 R 段长度固定 3）：
  dims = []
  if A > 1:  dims.append(A)                 # 前导 A 维
  dims.append(R)                            # 首 R 段（长度 = info.rSize）
  for k in range(S - 1):
      dims.append(2)                        # 中间 A 分隔维（≥2 保证 R 段不合并）
      dims.append(3)                        # 后续 R 段长度
  if I > 1:  dims.append(I)                 # 尾部 A 维（innerA0Size）
  x.shape = dims
  axis = [j for j, d in enumerate(dims) if 第 j 维为 R 维]   # 即首 R 段位置 + 各 (2,3) 对中 3 的位置
rank 校验：(A>1) + S + (S-1) + (I>1) ≤ 8    # 由 param_def entry 固定值保障，mapper 静态断言
```
样例：S=2, A=5, R=7, I=3 → `[5, 7, 2, 3, 3]`, axis=[1,3]（折叠：A5, R7, A2, R3, A3 → segCount=2, a1Size=5, rSize=7, innerA0Size=3）。
S=4, A=1, I=6, R=2 → `[2, 2, 3, 2, 3, 2, 3, 6]`, axis=[0,2,4,6], rank 8。
S=4, A=5, I=1, R=2 → `[5, 2, 2, 3, 2, 3, 2, 3]`, axis=[1,3,5,7], rank 8。

### B. network case（来自 `S2P1_low_configs.json`）

```
x.shape = config["shapes"]["x_shape"]        # 原样使用，禁止重排/改值
x_dtype = config["dtypes"]
axis 提取（Task C 作者约定，layer_context 内嵌）：
  m = re.search(r'axis\s*=\s*\[([^\]]*)\]', layer_context)
  if m: axis = [int(t) for t in m.group(1).split(',') if t.strip() != '']
  elif ('空 {}' in layer_context) or ('缺省' in layer_context): axis = []
  else: axis = []                            # 兜底（不应出现）
  负轴折叠：axis = [a + rank(x.shape) if a < 0 else a for a in axis]
```
（说明：BERT/GPT/LongContext 配置的 layer_context 写作 `axis=[-1]→[2]` 等，regex 在首个 `]` 处截断取得 `[-1]`，经负轴折叠得到正确正轴。）

### 元素量上限

path case 各维度范围已在 Task D 消化（最大单 case：G3 split-D a1Size≤16 × rSize≤65536 ≈ 1M 元素；network 最大 ArcFace_weight [10000,512]=5.12M、LARS [4194304]）。mapper 不再做元素量过滤。

## shape coverage plan

- 主输入 x 的 rank 覆盖目标：1..8 全覆盖（RANK_MAX=8）。
  - rank 1：G2（i%3==0）、G3（A==1, i%3==0）、network LARS [4194304]
  - rank 2：G1、G2/G3 基础构造、多个 network 配置
  - rank 3：G2（i%3==2 可行时）、G3（i%3==1/2）、G4 基础、network BERT/GPT/SimCLR/MHA
  - rank 4：G4（i%3==1/2）、network SSD/NCHW/MultiAxis
  - rank 5-7：G5（S=2 带 lead/tail：3..5；S=3：5..7）
  - rank 8：G5 S=4（R 前导 + A 尾 / A 前导 + R 尾）
- 过滤说明：无 rank 过滤；所有构造 rank ≤ 8 由维度取值保障（G5 S=4 的 entry 固定 a1Size==1 或 innerA0Size==1）。
- 依赖 input / output 不作为独立覆盖目标。
- 结构变体覆盖：size-1 A 维消除（G3/G4 的 [.,1,R] 构造）、前导 A 合并（G3/G4 因子分解构造）、R 前导 A[1] 前插（G5 a1Size==1）、A 尾 / R 尾（G5 innerA0Size）。

## outputs

- `y`：param_type REQUIRED（无 optional output，永不需要 `shape = null` 占位）。
- dtype：sync_with `x` → `y.dtype = x.dtype`。
- format：`"ND"`。
- shape：rule `same_as_input`，input `x`（operator model；infershape `*y_shape = *x_shape`）→ `y.shape = list(x.shape)`（深拷贝）。
- `derive_outputs(inputs, attributes, const_inputs, meta)` 实现：返回 `[{"name": "y", "dtype": inputs[0]["dtype"], "format": "ND", "shape": list(inputs[0]["shape"])}]`。
- output 任何层级不得包含 `data_range`。

## execution values

- `attributes`（operator attributes，来自 `_def.cpp` 的 `.Attr()` 注册）：
  - `axis`：ListInt。path case 按上文各 group 构造规则生成；network case 按 layer_context regex 提取 + 负轴折叠。**必须写入 attributes**。
  - `eps`：Float。任何 case/config 字段均不含 eps → 一律注入默认值 `1e-4`（operator model attributes.eps.default=0.0001）。
- `const_inputs`：不适用（本算子无 `.ValueDepend()` 标记的 const input）→ 恒为 `{}`。
- 仅进入 dtype/format/shape/meta 的字段（禁止进入 attributes/const_inputs）：
  - `x_dtype`（dtype 用，同时在 meta 留审计副本）
  - `info.*` 全部 shape 构造维度（`info.totalNum` / `axisList.empty()` / `info.segCount` / `info.a0Size` / `info.rSize` / `info.a1Size` / `info.innerA0Size`）→ `meta`
  - `path` / `key` / `_group` / 构造变体标签（construct_variant）→ `meta`
  - network 的 `network_name` / `layer_context` → `meta`
  - `data_range`（input descriptor 层级，low 档恒 `"normal"`）→ 不进 attributes/const_inputs

## network mapping

- `inputs`：`x.shape = config.shapes.x_shape`，`x.dtype = config.dtypes`，`x.format = "ND"`，`x.param_type = "REQUIRED"`。
- `attributes`：`axis` 按 input shapes 章节的 regex 规则从 `layer_context` 提取并做负轴折叠；`eps = 1e-4`。
- `const_inputs`：`{}`。
- `outputs`：`y` 按 outputs 章节派生。
- `meta`：`source = "network"`、`network_name`、`layer_context`（原文保留）。network case 不携带 path/key/tiling 路由断言（路由由 tiling 运行时决定，mapper 不预测）。

## mapper notes

- **禁止修改 case 维度值**：所有 `info.*` 字段原样进入 meta；shape 构造变体（因子分解、size-1 占位、rank 轮转）不得改变语义量（segCount/a0Size/rSize/a1Size/innerA0Size/totalNum）。构造后 mapper 必须静态断言语义量与 case 字段一致（对 G3/G4/G5 按 shape_contribution 公式复核：a1Size = 左侧 A 维积、rSize = 首 R 段积、a0Size = 首 R 右侧 A 维积、innerA0Size = 末 R 右侧 A 维积、segCount = R 段数、totalNum = 全维积）。
- **G1 空张量**：`[0, R]` 触发 totalNum==0；s5_append_empty.py 会追加更多空张量变体，mapper 自身只按 case 字段构造。
- **G5 rank 断言**：构造后 rank ≤ 8 必须成立（entry 取值已保障）；断言失败即 bug，不得静默降级。
- **G3 边界**：`info.rSize` 为 dtype 特定边界值（fp16 20096/20097、fp32 12032/12033 邻域），构造时原样使用；`key` 字段（513/769）来自 case，作为审计信息进入 meta，不由 mapper 重算。
- **禁止猜测项**：network config 的 axis 只按文档 regex + 空值回退提取，不做语义推断；不预测 tiling 路由结果（path/key 仅 path case 携带，来自 Step 2 事实）。
- **meta 保留字段**：`source`（"path"/"network"）、`_group`、`path`、`key`、`x_dtype`、全部 `info.*` 维度、`construct_variant`（构造变体标签）、`network_name`、`layer_context`。
- **axis 归一化**：负轴折叠按 rank（与 tiling ResolveAttrs 一致）；构造产生的 axis 已是排序去重的正轴，无需再处理。
