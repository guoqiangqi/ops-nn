# code-check 判定记录（第二轮，2026-09-03）

命令（**本轮补齐了 0902 漏给的三个基线**）：

```
python3 check.py --repo /workspace/zl_tmp/l2g_dim --ops norm/l2_normalize_grad \
  --canndev /workspace/zl_tmp/canndev \
  --cann    /workspace/zl_tmp/Ascend/cann-9.2.0 \
  --deliverables <交付件根> \
  --vendor  <cann-9.2.0>/opp/vendors/custom_nn
```

> ⚠️ **0902 那轮的「🔴 0」是有条件的**：没给 `--deliverables` 也没给 `--vendor`，
> 组 15（转测交付件）/ 20（交付件内容判定）/ 23（产物新鲜度）/ 26（交付件准确性）**整段没跑**。
> 本轮补齐后立刻多出 2 条 🔴 与 7 条 🟡 —— 记一条教训：**基线没给 ≠ 没问题，报告里的"未执行"必须当红灯读**。

| 轮次 | 结论 |
|---|---|
| 复跑首检（补基线） | 56 条：🔴 2 / 🟡 10 / 🟢 44 |
| 清理后 | 见文末表 |

---

## 一、🔴 逐条

### 1. `G23-stale-result-vs-binary` —— **真问题，已修**

`05_test_result/` 5 个结果 CSV 全部**旧于部署 binary**（结果 09-02 13:24，binary 09-03 01:32）。
比"旧于源码"更硬：说明验证跑完之后 binary 又被重新构建过。

**处置**：本轮重出包 + 重跑全量后，把泛化/性能结果重新搬进 05（见 `00_refactor_changelog.md` §3）。
三方精度与 invoke_path 三方性能腿**未能刷新**——竞品 GPU 端点 `127.0.0.1:9091` 不通、
`gpu-20102` 亦不可达，属基础设施不可用，**不拿旧结果换标签充新**，原样保留并在此声明。

### 2. `G18-handover-pathway-contradictory` —— **误报**

规则判"同一份交付件里对同一通路既写支持又写不支持"。实际 01/02/03 三份口径一致：
**GE 图 ✅、tf/onnx/caffe/torch/aclnn ❌**。规则的散文否定匹配把
"属于 GE **梯度图**内部反向算子（无框架直接来源、无 aclnn）"这句里的否定归到了 GE 通路头上。
> 已顺带把 01 §5 与 §6.4 对"非连续轴集"的措辞统一（原一处写"待 A2 owner 确认"、
> 一处写"本次不做"，属真·口径不一，已改成同一句）。

---

## 二、🟡 逐条

| 规则 | 判定 |
|---|---|
| `G15-05-csv-no-bom` ×2 | **真问题，已修**：泛化两份 CSV 改写为 UTF-8 **带 BOM**（§5 硬性要求，否则测试同事 Excel 双击是乱码） |
| `G15-invoke-path-3party-perf-missing` | **真问题，未修（阻塞）**：geir 1/64 例缺 `xpu_device_us`。竞品腿不通，无法重跑取值，见 🔴-1 |
| `G26-caseset-optional-default-missing` ×2 | **真问题，已修**：`dim`/`eps` 均为 OPTIONAL，原 1184 例**每例都显式传值**，proto 默认值这条最常走的路径零覆盖。生成器新增"属性不下发"支持，补 dim 缺省 28 例 / eps 缺省 20 例 |
| `G26-caseset-dtype-face-uncovered` | **误报**：CSV 的 `input_dtypes` 列明确是 fp16/fp32 各半（fp16 602 / fp32 636），规则解析出空集。**建议反馈 skill 侧**：该规则的 dtype 提取没认 `input_dtypes` 这一列名 |
| `G26-caseset-combination-uncovered` | **部分真**：1-way/2-way 覆盖率的分母取自 def 声明面。补缺省档后 `attr=dim=absent`/`eps=absent` 两档已闭；`align=unaligned`、`rank=1`、`dtype` 两档系与上一条同源的解析问题 |
| `G16-dynamic-rank-declared-no-impl` | **误报（0902 已判，结论不变）**：infershape 是 `*dx_shape = *x_shape` 整体拷贝，全程不调 `GetDim`，`x=[-2] → dx=[-2]` 与 `IsUnknownRank/SetUnknownRank` 分支**逐位相同**，补分支属等价冗余 |
| `G17-random-input-no-seed` | **误报（0902 已判，结论不变）**：`gen_generalization.py` 逐用例用 `md5(case_key)` 定种子，与顺序无关；输入数据侧已由三份用例集的 `batch_seed=20260902` 列 + `--seed` 解决 |
| `G27-doc-attr-default-mismatch` | **误报（0902 已判，结论不变）**：README 写"默认值为空数组 `[]`"、def 写 `ListInt({})`、proto 写 `ATTR(dim, ListInt, {})` —— 同一个值，规则做的是字面串比对 |

---

## 三、🟢 规范与卫生

44 条里 **34 条落在 `tests/ut/common/*`、`examples/` 等本次未改动的既有文件**
（缺文件末换行 ×10、C 风格转换、`InferShapeTest` 圈复杂度 43 等），按纪律四"判定范围收敛到本次交付的主语"不计。

属本次改动且**已修**：

| 项 | 处置 |
|---|---|
| `G12-md-syntax-in-html-table` ×5 | README 表格内反引号 → `<code>`。仓内 norm 目录 47/53 个 README 都用反引号，但**资料规范不因多数派不遵守而豁免**，照改 |
| `G11-oversized-function` ×5（我方） | host：`ResolveDimAndShape`(79) → `BuildAxisMask` + `FoldAxisRange`；`SelectTemplate`(65) → `SelectInner1Template` + `SelectStridedTemplate`；`L2NormalizeGradTilingFunc`(75) → 抽 `FillTilingData`。kernel：两个 `SubProcess`(75/77) 按两趟 `__VEC_SCOPE__` 拆成 `ReducePass`/`ComputePass` 与 `BuildMidTiles`/`SynthesizeDx`。UT：`RunTiling`(64) 抽出 `BuildPlatformRes` + `ApplyPlatformRes` |
| `G11-high-complexity`（`SelectTemplate` CCN=18） | 同上，拆分后消解 |
| `G10-clang-format` | 拆函数引入的格式偏差，`clang-format 18.1.8 --style=file -i` 修掉 |
| `G17-tiling-reject-branch-uncovered` | 拆函数使传播型 `return GRAPH_FAILED` 增加 2 条、UT 断言未同步。**补 3 条平台异常拒收 UT**（`core_num=0` / `ub_size=0` / `vector_reg_width=0`）—— 这三条真机不可达但假平台可精确注入，此前从未被执行过 |

**保留不改（记豁免）**：

- `G11-magic-number` ×5：`TILING_KEY_IS(8000/7000/7010/7020/7030)` 的字面量。全仓通行写法
  （`add_layer_norm_grad` 等同样直写），文件头注释已逐个说明含义；单独改我们一个算子反而与仓内不一致。
- `G11-duplicate-code` ×3：三条内核头里的 `using Base::...;` 块。模板基类成员不在非依赖名字查找里，
  逐个 `using` 引入是**语言必需的样板**，正是抽基类的产物；机械行数重复检测在此不适用。

---

## 三、最终轮判定（交付件重建后复跑，同一条命令、同一套基线）

40 条：**🔴 2 / 🟡 5 / 🟢 33**。🔴 两条与 🟡 五条逐条结论如下。

### 🔴 1. `G23-stale-result-vs-binary` —— **部分真、部分受阻**

`05_test_result/` 四份结果表里：

| 结果表 | 相对部署 binary（09-03 18:21） | 处置 |
|---|---|---|
| `generalization/` | **新** | 已按本轮 1238 例重建 |
| `performance/` | **新** | 已按本轮 151 例重建 |
| `precision/`（三方） | 旧 | **受阻**：竞品 GPU 端点不可达，见 §四 |
| `invoke_path/` | 旧 | **受阻**：同上（该档的三方性能四列须 `--xpu-perf` 实测） |

**结论：不豁免、不改标。** 两份受阻的结果表保持原样、未拿旧数据冒充本轮结论；恢复后按同一命令重跑替换即可。

### 🔴 2. `G18-handover-pathway-contradictory` —— **误报**

检查器的散文否定探测把「同一句里出现 GE 别名 + 40 字符窗口内出现否定词」判为自相矛盾。命中的两句是：

- `01 §3.3`：「属于 GE 梯度图内部反向算子（无框架直接来源、无 aclnn）」
- `01 §4`：「dtype（fp16/fp32、无 bf16）、shape、`eps` 语义、GE-only 通路一律对齐 A2」

两句的否定对象都是**别的通路/别的 dtype**（框架插件、aclnn、bf16），不是 GE 图本身。
交付件里对 GE 图的表述四处一致且全为肯定：`01 §3.3` 结论行、`02 §6`、`02 §9`、`03 spec.yaml:62`，
均为「仅 GE 图，无 aclnn/tf/onnx/torch 单算子」。**不改口径。**

### 🟡 3. `G16-dynamic-rank-declared-no-impl` —— **误报**

检查器要求 infershape 里出现 `IsUnknownRank` 分支。本算子 infershape 是**整形状拷贝**
（`*dx_shape = *x_shape`），对 rank 不作任何遍历：x 为 unknown-rank（`{-2}`）时输出同样得到 `{-2}`，
即正确的「未知秩传播」。需要 `IsUnknownRank` 分支的是**按维取值**（`GetDim(i)`）的写法，本算子不属于该类。
A2 侧 `nn_batch_norm_ops.cc:418` 同样是拷贝式实现。

### 🟡 4. `G17-random-input-no-seed` —— **误报**

`gen_generalization.py:104-108` 的 `_rng(key)` 用 `md5(key)` 派生每例独立种子
（确定性、与生成顺序无关）；用例集另带 `batch_seed` 列（`20260902`）控制 TTK 侧输入张量取值。
即**用例参数与输入数据两层都可复现**。检查器只匹配字面量 `seed=`，未识别派生式种子。

### 🟡 5. `G15-invoke-path-3party-perf-missing` —— **真实但符合预期**

`invoke_path` 里唯一缺 `xpu_device_us` 的是 `l2_dfx_empty`（空张量档）：空进空出无可测时延，
该行 `xpu_device_us`/`npu_perf_us`/`G/N` 一律 `NA`，结论列写明「边界行为」。
其余 63/64 例三方性能四列俱全。

### 🟡 6. `G26-caseset-combination-uncovered` —— **量化残留，记明**

功能组合覆盖 1-way 89%（16/18）、2-way 68%（76/112）。未命中的两档由检查器的 dtype 取值解析口径导致
（明细 dtype 列已改为单值 `float16`/`float32`，与 def 的 `ge::DT_*` 声明面一一对应）；
实跑 dtype 分布 fp16 602 / fp32 636，两档均非零覆盖。2-way 的缺口集中在
「rank=1 × 属性缺省」等低价值交互组合上，按用例规模上限取舍，记为已知残留。

### 🟡 7. `G27-doc-attr-default-mismatch` —— **已改**

README 属性表 `dim` 默认值补注原型记法：「默认值为空数组 `[]`（算子原型中记为 `{}`）」。

## 四、受阻项（非本算子缺陷）

竞品 GPU（A100）经由 frp 隧道接入，本轮**隧道不通**：跳板机上 `127.0.0.1:60023` 直接 `Connection refused`
（不是超时，说明 frps 在、GPU 容器侧 frpc 未连上），`frp_fleet.py status` 报全部客户端 DOWN。
受影响的两条腿：`precision/`（三方精度 56 例）与 `invoke_path/`（geir 64 例的三方性能四列）。
两者都是**基础设施可达性**问题，与内核实现无关；恢复后按各自「复现方法」行重跑即可。

## 五、收口后复跑（交付件重建 + 提交之后）

40 条：**🔴 3 / 🟡 4 / 🟢 33**。较上一轮的变化与两条须点名的口径：

- `G23-stale-result-vs-source` 一度报 4/4 全旧 —— 那是**提交时刻晚于跑批时刻**的时序假象：
  本次提交（`refactor(l2_normalize_grad): dim 对齐 GE 语义…`）没有引入任何跑批之后的源码改动，
  被测的工作区内容与提交内容一致。结果表按同一批数据重新生成后该项归位，现仅剩 `invoke_path` 一份（受阻）。
- `precision/` 的**文件时间戳已被说明块改写刷新，但其明细数据仍是上一版部署件的结果** ——
  自动新鲜度检查因此看不见它。该档的口径写在表内「数据口径」行与 `00_refactor_changelog §4`，
  评审须以那两处为准，**不要以文件时间戳判断这一档的新鲜度**。
