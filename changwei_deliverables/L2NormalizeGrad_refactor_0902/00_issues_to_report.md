# L2NormalizeGrad —— 需对外提出的问题项（2026-09-02）

面向 A2 owner / 需求侧。每条都附可复现的取证路径；这些是我方改不了、或需要对方拍板的事项。

---

## I1 🔴 `dim` 属性在 A2 侧无任何契约级约束

**现象**：调用方按 proto 和资料完全看不出 `dim` 有什么限制。

| 层 | 对 `dim` 的约束 |
|---|---|
| proto `REG_OP` | `.ATTR(dim, ListInt, {})` —— 除类型外无约束 |
| ini（910/910B/910_93/310P/310B 五款） | `attr_dim.value=**all**` —— 明确"不收窄" |
| `para_check` 装饰器 | **完全空转**（见 I2） |
| infershape | 不读 `dim` |
| 资料 | 无 |

实际约束只藏在**平台 DSL 归约 API** 内部（`tbe/dsl/compute/util.py:2154-2186` 的 `_axis_value_type_check` / `reduce_axis_check`），报的是通用 `E90001`，没有算子级结构化上报。

**对照**：**前向 `L2Normalize` 是有显式校验的**（`impl/l2_normalize.py:108-113`、`impl/dynamic/l2_normalize.py:109-113`）：

```python
for dim in axis:
    if not isinstance(dim, int):
        raise_err_input_value_invalid(kernel_name, "axis", "int", "not int")
    if dim < -len(shape) or dim >= len(shape):
        raise_err_input_param_not_in_range(kernel_name, "axis", -len(shape), len(shape), dim)
```

**即同一算子族，正向做了、反向漏了。** 建议反向补齐同款校验并把约束写进资料。

---

## I2 🔴 `para_check` 的元组写法导致校验完全失效

`l2_normalize_grad.py:109` 把 `dim` 的类型写成元组：

```python
(para_check.REQUIRED_ATTR_LIST_INT, para_check.REQUIRED_ATTR_INT)
```

而 `para_check._check_attr` 的判断是 `if op_param is None and param_type in required_attr_params:` —— `param_type` 是**元组**，不在那个字符串列表里；后续每个 `param_type in [...]` 分支同样落空。

**实测**（CANN 9.1.0 装机包，构造同款装饰器逐值调用）：

| 传入 | 元组写法 | 单值写法（对照） |
|---|---|---|
| `None` | **放行** | `E80001` mandatory parameter missed |
| `[]` | 放行 | 放行 |
| `'bad'` | **放行** | `E80003` type should be list tuple |
| `[1.5]` | **放行** | `E80003` element type should be int |

本意应是"list 或 int 都收"，实际成了"什么都收"。**建议修正写法**（影响面：所有使用元组类型标注的算子）。

---

## I3 🔴 "不传 dim" 的语义在 A2 内部自相矛盾，且两套都有测试背书

| 入口 | `dim` 实际取值 | 计算结果 |
|---|---|---|
| **GE 图**（生产路径） | 节点上的 `[]`（proto 默认值经 `Operator::AttrRegister` 落到 OpDesc） | `tbe.sum(x, [])` 走 `reduce.py:424` 的 `vmuls(x,1)` → **不归约**，逐元素 `dx=(dy−y·(y·dy))/max(\|x\|,eps)` |
| **直调 python impl 且省略 dim** | 签名默认 `1` | 沿轴 1 **真实归约** |

- 背书 A：A2 自己的 UT `tests/ut/ops_test/L2NormalizeGrad/test_L2NormalizeGrad_impl.py` 五个用例 **params 里 dim/eps 一个都不传**，全部 `expect: success` → 走的是"轴 1 归约"那套。
- 背书 B：A2 自己的 ST `test_l2_normalize_grad_st_ascend910.json` 显式传 `dim=[0,1]`。

**取证**：用 A2 原始头文件构造节点、不调任何 `set_attr`，实测 `attrs=[dim:VT_LIST_INT][eps:VT_FLOAT]`、`GetAttr(dim)=SUCCESS size=0`。

**我方处置**：按 **GE 语义**（不归约）落地，因为 arch35 无 aclnn、唯一交付通路就是 GE 图。**请确认这是期望语义**；若期望是"默认轴 1"，则应在 proto 把默认值改成 `{1}`，而不是靠 python 签名。

---

## I4 🟡 `dim` 支持面三处口径互相打架

| 出处 | 说法 |
|---|---|
| impl docstring（`l2_normalize_grad.py:56-57,138-139`） | "only support `dim=1`(for NC/NCHW) and `dim=[1,4]`(for NC1HWC0)" |
| ini | `attr_dim.value=all`（任意） |
| A2 自己的 ST | 用 `dim=[0,1]`（ND 二维、多轴，**与 docstring 不符**） |

请统一到一处，并明确对外承诺的支持面。

---

## I5 🟡 5HD `dim=[1,4]` 在 A5 上是否还需要支持（**已不阻塞本轮交付**，影响后续是否立项）

- `[1,4]` 是 NC1HWC0 对 C 轴（C=C1×C0）的拆分表达，属历史 5HD 布局；而五款 ini 的 format 全是 `ND,ND` + `reshapeType=NC`。
- 在真正的 ND 语义下，轴 1 与轴 4 是两根独立语义轴，`[1,4]` 没有对应的数学含义。
- **A2 自身对非连续轴集零测试覆盖**（ST 用连续的 `[0,1]`、UT 不传 dim）——即这是"平台调度器通用性的投影"，不是验证过的能力。

**请确认**：950 上还有没有 NC1HWC0 的图会调 `L2NormalizeGrad`？有没有真实网络/框架路径产生非连续 axis？

- 都没有 → 我方维持"仅支持连续轴区间"，已写入资料，本条可关闭
- 有 → 需**新内核路径**（`[outer, D, inner]` 三段式表达不了非连续轴集），单独立项

> **本轮已按"没有"落地**（2026-09-02 定案，见 `01_requirement.md` §6.4）：连续轴集全支持、
> 非连续显式结构化拒收并写入 §5 差异表。此问题项保留只为向 A2 owner 求证，不再阻塞转测。

---

## I6 🟡 TF `axis=None` 与 GE 默认 `{}` 的语义冲突（需适配层确认）

TF `tf.math.l2_normalize(x, axis=None)` 的语义是**沿所有轴归一化**，而 GE proto 默认 `{}` 在 A2 实现里是**不归约**——两者相反。若某适配层把 `None` 映射成空 list 下发，结果就是错的。

canndev `framework/` 目录下**没有 L2Normalize/L2NormalizeGrad 的 TF plugin**（0 命中），在本仓看不到映射关系，无法判定实际链路。**请上游适配层确认。**

---

## I7 🟢 `eps` 默认值 proto(1e-4) vs impl 签名(1e-12) 不自洽

与 I3 同源（GE 通路取 proto 默认，签名默认取不到）。原 01 §6.3 已记，这里一并列出，建议与 I3 一起收敛。

---

### 附：取证脚本位置

DSL 行为、`para_check`、节点属性三组探针脚本在会话 scratchpad
`/tmp/claude-0/-workspace/239ac098-*/scratchpad/`：`dimprobe.py`、`dimlen.py`、`dimoob.py`、`pcprobe.py`、`attrprobe.cpp`。
