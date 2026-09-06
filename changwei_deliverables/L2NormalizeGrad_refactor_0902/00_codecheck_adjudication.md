# code-check 判定记录（changwei-code-check v1.5.0，2026-09-02）

命令：`python3 check.py --repo /workspace/zl_tmp/l2g_dim --ops norm/l2_normalize_grad --canndev /workspace/zl_tmp/canndev`

| 轮次 | 结论 |
|---|---|
| 初次（重构后、修复前） | 77 条：**🔴 30** / 🟡 4 / 🟢 43 |
| 修复后 | 48 条：**🔴 0** / 🟡 3 / 🟢 45 |

---

## 一、🔴 30 条 —— 已全部修复（同一条规则）

`G2-kernel-initbuffer-selfsized`：**内核自行计算 InitBuffer 字节数**，host 的 UB 预算与内核的实际分配成了两套算法。分布：full_load 8 处、split_d 10 处、strided 4 处、strided_split 8 处。

**这不是纸面问题**——本轮修的 A12 越界（`if (maxCol < block) maxCol = block;` 突破预算而内核按自己的公式开 UB）正是这条规则命中的失效形态。

**判定：真问题，已修。** 做法对齐同批交付的 `instance_norm_grad`（`tileBytes_ = tiling->tileBytes`）：

- `L2NormalizeGradTilingData` 新增 `qBufBytes / reduceBufBytes / accumBufBytes / tmpBufBytes`
- host 新增 `ComputeBufBytes()`，按 TilingKey 一次算准（常量 `K_UB_FACTOR_FULL_LOAD/K_UB_FACTOR_SPLIT_D/K_FLOAT_NUM_2VL/K_V_LENGTH/K_SPLIT_D_MAX_CHUNKS` 与内核一一对应）
- 四条内核的 30 处 `InitBuffer` 全部改为透传 `tiling_->*BufBytes`

回归：UT 34/34、ST 8/8、dim 档 16/16 全绿（改动前后同样绿，行为未变）。

---

## 二、🟡 剩余 3 条 —— 逐条判定

### 1. `G16-dynamic-rank-declared-no-impl` —— **误报**

工具认为 def 声明了 `DynamicRankSupportFlag(true)` 却没有 `IsUnknownRank/SetUnknownRank` 分支，"x 为 -2 时 `GetDim(i)` 会推出非法形状"。

实际实现是**整体拷贝**，全程不调 `GetDim`：

```cpp
const gert::Shape* x_shape = context->GetInputShape(INPUT_X_IDX);
gert::Shape* dx_shape = context->GetOutputShape(OUTPUT_DX_IDX);
*dx_shape = *x_shape;      // x=[-2] -> dx=[-2]，未知秩正确传播
```

`IsUnknownRank` 的定义就是 `dimNum==1 && dim(0)==-2`，`SetUnknownRank` 就是把 shape 设成 `[-2]`。整体拷贝在该输入下产出的结果与之**逐位相同**，补分支属等价冗余代码，不加。

### 2. `G17-random-input-no-seed` —— **一半误报，另一半已修**

- **误报部分（用例集）**：生成器本就是逐用例定种子的，`gen_generalization.py:97-102`
  ```python
  def rng_for(key):
      """Deterministic per-case RNG seeded from md5(key) (reproducible, order-independent)."""
      seed = int(hashlib.md5(str(key).encode()).hexdigest(), 16) & 0xFFFFFFFF
      return random.Random(seed)
  ```
  形状/dtype/属性的抽取全部走它，与用例顺序无关，可复现。

- **真问题部分（输入数据）已修**：TTK 的 `--seed` 只有在用例集带 `batch_seed` **列**时才生效（`input_generation.py:266` 的 `if base_seed and batch_seed is not None`），否则输入数据每次都不同、跑批不可复现。本轮已给三份用例集（ST / 泛化 / dim 档）补上 `batch_seed=20260902` 列，跑批统一加 `--seed 20260902`。

### 3. `G27-doc-attr-default-mismatch` —— **误报**

README 写 “默认值为空数组 `[]`”，def 写 `ListInt({})`，proto 写 `.ATTR(dim, ListInt, {})` —— 三者是同一个值，工具做的是字面串比对。已把 README 改成显式带上 `[]` 字面量，减少歧义。

### 4.（初轮的第 4 条）`G16-noncontiguous-doc-no-autocontiguous` —— **已消除**

工具在 README 里 grep 到“非连续”，判为“资料声明支持非连续（内存布局）但 def 无 `.AutoContiguous()`”。实际上 README 里的“非连续”指的是 **dim 轴集不相邻**，与“张量内存非连续”是两个概念，是本轮新写的措辞撞了行业术语。

已把资料/注释里的表述统一改为 **“轴号不相邻”**（README ×2、proto 注释、tiling 错误信息）。语义更准，工具也不再误匹配。

> 顺带明确：本算子 **GE-only、无 aclnn**（`ACLNNTYPE aclnn_exclude`），不走 nnopbase 的非连续入参通道，def 不需要 `.AutoContiguous()`；GE 图上游保证传入连续 ND 张量。此结论已写入 README「调用说明」与 02_design §6。

---

## 三、⏳ 待判定 19 条 —— 逐条给结论

| # | 题目 | 判定 |
|---|---|---|
| 1-4 | `usedCoreNum_` 用 uint32 的上界（四条内核各一处） | **无问题**。`usedCoreNum = CeilDiv(outer, blockFactor) ≤ coreNum`（AIV 核数，量级 ≤ 64），且 `GetBlockIdx()` 本身返回 uint32，不存在溢出 |
| 5 | 资料描述的支持范围是否与 A2 契约一致 | **一致 + 两处已声明的收窄**。dtype `{fp16,fp32}`、format ND、x/y/dy 同形与 A2 ini 逐项一致；`dim` 语义按 A2 **GE 通路**对齐（空集=不归约）。我方比 A2 严的两条已在 01 §5 与 README 显式声明：不支持轴号不相邻的轴集、数组长度 ≤20。取证链路见 01 §6.2 |
| 6 | golden 是否与 README 公式一致 | **一致**。README：`n=max(sqrt(Σ_dim x²),eps)`、`s=Σ_dim(y·dy)`、`dx=(dy−y·s)/n`；`golden.py:_compute` 逐行对应（`_reduce_pair` → `clamp(sqrt, min=eps)` → `(dyf−yf*s)/n`）。空集档 README 的逐元素式与 `_reduce_pair` 的空轴分支一致，CPU 实测对 fp64 参照差 `0.0` |
| 7 | 整型除零可达性：除数 `colAlign` | **不可达**。该行只在 `inner > 1` 分支内，故 `colFactor ≥ 2`；`colAlign = CeilDiv(colFactor, block) * block ≥ block ≥ 8` |
| 8,10-13 | 空 Tensor 可达性：各模板 `Process` 入口无早退 | **不可达**。`totalNum == 0` 在 host 一律路由到 `EMPTY_TILING_KEY(8000)`，其余四条模板不可能被空张量进入；Empty 模板的 `Process(){}` 本就是空实现 |
| 9 | 整型除零可达性：除数 `ubFactorD_` | **不可达**。`ubFactorD_ = colsAlign2VL_ = AlignUp(cols_, 128) ≥ 128`；`cols_ = 0` 只会走 8000 |
| 14 | 空 Tensor 是否逐轴枚举过 | **原先有缺口，已补**。原集 75 例含 0 维但轴位分布不全（rank4_axis2 缺、rank5+ 全缺）。已新增确定性档 C5：rank 1..8 × 每个轴位各置 0 一次，共 **72 例**，现覆盖 rank1..8 全部轴位 |
| 15 | 功能说明/计算公式是否与内核实现一致 | **一致**。内核依次为 `Σx²` → `Sqrt` → `Maxs(eps)` → `Σ(y·dy)` → `(dy−y·s)/n`，与 README 公式同序同式 |
| 16 | 约束说明是否属实且齐全 | **已补齐**。现有 5 条：空 Tensor、**x/y/dy 三者 shape/dtype 一致**（本轮新增）、连续区间、长度与越界、空集语义（含逐元素公式）。逐条均有代码依据（见 #19） |
| 17 | A5 独有约束是否在资料里独立描述、且未改动 A2 表述 | **已独立描述**。A5 独有拒收点＝轴号不相邻、长度 >20，均在 README「约束说明」与 01 §5 差异表单独成条。⚠️ 需说明：`dim` 那一行的 A2 表述**被改过**——原文“长度为1的数组”本身与 A2 不符（A2 接受任意长度、任意轴子集），属订正而非收窄 |
| 18 | 参数表语义描述是否与实现一致 | **一致**。x/y/dy/dx 四项描述与 infershape、kernel 消费方式相符（golden 与 kernel 同样直接消费传入的 y，不从 x 重算） |
| 19 | 资料里的数值/规模断言是否有代码依据 | **全部有**。取值范围 `[-x.dim(), x.dim()-1]` ← `raw < -rank \|\| raw >= rank`；长度 ≤20 ← `MAX_DIM_ATTR_LEN = 20`；连续区间 ← `hi - lo + 1 != cnt`；空集不归约 ← `axisMask == 0` 分支 |

---

## 四、未执行的检查（口径要说准）

`--canndev` 已提供，组 5 / 7 / 18 已跑。组 7 产品支持对账通过：README 声明的 6 款产品与基线（canndev ∪ def）逐项一致。

其余标注“基线未声明”的组（1/3/7…）为“仅查本仓、全称否定不成立”，属工具口径说明，不是问题项。
