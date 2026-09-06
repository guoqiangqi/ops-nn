# L2NormalizeGrad arch35 重构交付说明（2026-09-02）

> 本目录是**重构后的交付件副本**，原始交付件 `../L2NormalizeGrad/` **未改动**，可直接对比。
> 代码分支：`refactor/l2-normalize-grad-arch35`（worktree `/workspace/zl_tmp/l2g_dim`，基线 `opsNNMaster/master@da461b535`）。

## 1. 本轮改了什么

### 1.1 `dim` 语义按 GE 通路对标原型（修缺陷 + 扩支持面）

| 档 | 原实现 | 现在 |
|---|---|---|
| 不传 / 空数组 | 顶成 `dim=1` → rank≥2 **静默算错**、rank=1 **误拒** | **不归约**（`outer=totalNum, D=1, inner=1`），对齐 A2 GE 通路 |
| 连续多轴（含全轴） | 一律拒收 | **支持**，折成一根等效轴 |
| 重复 / 乱序 / 正负混写 | 只取首元素 | 折负 → 去重 → 排序后生效，与规范形式等价 |
| 非连续轴集 | 拒收（错误信息含糊） | 拒收，**结构化报错**并写入资料作为正式约束 |
| 元素越界 | 报**折算后**的值（用户看不懂） | 报**原始值** + 期望区间 |
| 数组长度 | 无约束 | ≤ 20（O(1) 判定，不遍历） |

根因：原实现抄的是 A2 python 签名默认值 `1`，而那条分支 **GE 通路根本走不到**——proto 默认 `{}` 会被 `AttrRegister` 落到节点，`tbe.sum(x, [])` 是恒等。取证链路见 01 §6.2。

proto / def 默认值同步由 `{1}` 改回 `{}`，与 A2 原型一致。

### 1.2 大 D 沿归约轴分块（新增 TilingKey 7030）

两个原实现缺陷，本轮**根治**（不是拒收）：

- **UB 预算钳位越界**：`if (maxCol < block) maxCol = block;` 在预算装不下时强行抬列宽，而 kernel 按 `tileElems = D × colAlign` 自开 UB → 越界。
- **`blockCount` 静默截断**：`DataCopyExtParams::blockCount` 为 uint16，而 `D` 无上界保护，`D > 65535` 少搬少算且不报错。

方案：新增 `RegbaseDxStridedSplit`（7030），Pass 1 分块出列和 → 槽位数组 → 满组沿槽位轴 `ReduceSum<RA>` **树形规约**进常驻 UB 的每列和、Pass 2 重载 y/dy 合成 dx。预算与位宽由构造保证（`dFactor × AlignUp(colFactor, block) ≤ 每 buffer 元素数`、`dFactor ≤ 65535`）。**7020 快路径一行未动。**

### 1.3 归约全部改走平台接口（手写 Kahan 清零）

四条内核里的手写 Kahan 补偿累加**全部删除**，一律改 `AscendC::ReduceSum`：

| 模板 | Pattern | srcShape |
|---|---|---|
| full_load 7000 / split_d 7010 | `Reduce::AR`（行内归约） | `{rows, colsAlignVL}` |
| strided 7020 / strided_split 7030 | `Reduce::RA`（首轴归约、按列） | `{D, rowStrideF32}` |

配套两项：

- **行宽 2VL → 1VL**，`Duplicate` 清零全部去掉：VF 循环恰好铺满整行，`Mul` 默认 `MaskMergeMode::ZEROING`
  已把尾部 lane 清零，用 `CreateMask<float>()` 全掩码整 VL 写出即可 —— 清零成了计算的副产品，不占额外一趟。
- **分母用 `Div` 直接除**，不做 `Reciprocal`+`Mul`（倒数乘法会引入 1 ulp 级偏差，整除档掉一档）。

> ⚠️ `ReduceSum` 的 `srcInnerPad` 形参在 CANN 9.2 实现里**从未被引用**，是死参数，别指望它处理 pad。

### 1.4 抽公共基类 + 规范清理（0903）

- 四条模板的「核内任务划分 + GM 绑定 + 四条队列 + 二维搬入搬出」收进
  `arch35/l2_normalize_grad_regbase_base.h`（`RegbaseDxBase<T_X>`），对齐 `instance_norm_grad` 的组织方式。
  ⚠️ 抽基类当场漏了一条模板的初始化：编译过、UT 过，只在真机 DIM16 6/16、BIGAXIS 12/26、DFX 精度 28/52 大红，补回后全绿。
- 超 50 行函数拆开：host 侧 `ResolveDimAndShape` → `BuildAxisMask` + `FoldAxisRange`；
  `SelectTemplate`（圈复杂度 18）→ `SelectInner1Template` + `SelectStridedTemplate`；
  `L2NormalizeGradTilingFunc` → 抽出 `FillTilingData`。内核侧两个 `SubProcess` 按两趟 `__VEC_SCOPE__` 拆成
  `ReducePass`/`ComputePass`（7000）与 `BuildMidTiles`/`SynthesizeDx`（7020）。**逐个 `__VEC_SCOPE__` 整块搬移，不拆散。**
- README 表格内的 markdown 行内语法改成 `<code>`（HTML 表格里反引号不渲染，发布文档会原样显示）。
- 顺手删掉 `SelectStridedTemplate` 里未使用的局部 `ubBudget`。

### 1.5 ★ 选路阈值：UT 假平台与用例集都比真机小 8KB（0903 修）

`tests/ut/.../test_l2_normalize_grad_tiling.cpp` 的 compile_info 与 `tests/assets/gen_generalization.py`
都写 `UB_SIZE = 245760`，而 `platform_config/Ascend950DT_950x.ini` 的 **`ub_size = 253952`** —— 少了正好一个 `UB_RESERVED`。

后果：用例集按写死的 `DX_UB_FACTOR = 6144` 预测 TilingKey，而 host 早已改成从 `ubSize` 解出（真值 **6080**）。
拿实跑结果对账，**1204 例里 25 例名字标 `k7000`、实际跑的是 7010**，全部落在 `D = 6143/6144`
—— 即"专为 full_load 上边界造的那批用例，一例都没真进 7000"，**边界档长期零覆盖且无人发现**。

修法：两处 `UB_SIZE` 对齐真机 ini；生成器删掉写死常量，改为复刻 host 的 `DeriveUbFactor()`，
所有边界档以 `_FULL_MAX = derive_ub_factor()` 表达（不会再漂移）；UT 补 `D=6080 → 7000`、`D=6081 → 7010` 两条边界断言。

### 1.6 补 R2 属性缺省档（0903）

`dim`/`eps` 都是 OPTIONAL，但此前 1184 例**每一例都显式传值**，proto 默认值这条最常走的路径零覆盖
（code-check `G26-caseset-optional-default-missing`）。生成器新增"属性不下发"支持（值为 `None` 即不写进 attributes），
补 dim 缺省 28 例、eps 缺省 20 例。golden 侧本就按 `_attr(kwargs,"dim",())` 默认空集，无需改动。

### 1.7 其它

- 两处输入校验的裸 `OP_LOGE` 改为结构化上报（`OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON` / `OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON`），连同 dim 的两条，收干净 `00_check_findings.md` 的 🔴 组 3 `G3-bare-op-loge`。
- `tests/assets/golden.py`：`_resolve_axis` 改为折负/去重/排序返回轴元组，新增 `_reduce_pair` 处理空集。**注意 `torch.sum(dim=())` 会被当成"对所有维求和"**，空集必须走单独分支，代码里已注明。
- tiling UT 由 18 例扩到 31 例（新增空集×rank1/rank≥2、重复/乱序/负值等价、连续多轴、全轴、非连续拒收 ×3、长度边界 ×2、混合越界、7030 选路 ×2）。

## 2. 与 A2 的差异（须对外声明）

见 `01_requirement.md` §5 的差异表。摘要：**非连续轴集我方不支持**（A2 平台调度器可算，但 A2 自身零测试覆盖）、**数组长度 ≤ 20**（A2 无约束）。其余全部对齐。

## 3. 验证状态（最终一轮）

被测产物：`opp/vendors/custom_nn` **09-03 18:21** 部署件（kernel `.o` + tiling `libcust_opmaster_rt2.0.so`
+ ops-info 同批替换）；源码末次修改 **09-03 18:19**（用例生成器与用例集），内核/tiling 末次修改 17:28 / 17:47
—— **部署件晚于源码**，非陈旧产物。

| 项 | 结果 | 说明 |
|---|---|---|
| 出包 / 装包 | ✅ `PKG_EXIT=0` | 装包需 `LD_PRELOAD=libascendcl.so`；`opp/vendors/config.ini` 须含 `custom_nn` |
| 编译 | ✅ 0 error | 我方文件 0 warning |
| op_host UT | ✅ **39/39** | 36 tiling + 3 infershape；含 `D=6080→7000` / `D=6081→7010` 选路边界与三条平台异常拒收 |
| ST 回归 | ✅ **8/8** | |
| dim 语义定向档 | ✅ **16/16** | TilingKey 逐条印证选路 |
| 大轴档 | ✅ **26/26** | |
| issue31 定向档 | ✅ **20/20** | 空 dim + rank≥2 / rank=1 全通 |
| DFX 精度 / 鲁棒 | ✅ **52/52** / **42/42** | 鲁棒档 `--golden-mode Disable` |
| GE 图 geir | ✅ **43/43** | |
| 全量泛化 | ✅ **1238/1238** | precision / perf / memory_oob 三项全 PASS |
| 性能 | ✅ **151/151** | `--run 12 --warmup 3 --pc 1` |

判据 `--compare close`，输入可复现（用例集带 `batch_seed` 列 + `--seed 20260902`）。

**泛化 TilingKey 实跑分布**：`7000×574 / 7010×187 / 7020×285 / 7030×41 / 8000×151`；
dtype fp16 602 / fp32 636；rank 1–8 全覆盖；属性缺省档 dim 28 例 / eps 20 例。

> 泛化 1238 例中有 9 例在 4 进程并发下报 `PROFILE_CRASH`/`FAILURE`，以 `--pc 1` 单独执行后 9/9 全过
> —— 并发编译目录争用，非算子行为；结果表中已以单进程结果为准。

### 3.1 性能与重构前的对比（同一批 151 例，同参数）

| 原实现耗时档 | 例数 | 新/原 中位 | 最差 | 绝对增量中位 |
|---|---|---|---|---|
| < 3 µs | 60 | ×1.150 | ×1.529 | +0.37 µs |
| 3–10 µs | 86 | ×1.052 | ×1.191 | +0.22 µs |
| 10–50 µs | 4 | ×0.978 | ×1.070 | −0.29 µs |
| ≥ 50 µs | 1 | **×0.688** | — | −18.45 µs |

全集中位 ×1.089。**回归集中在固定成本段**：2 µs 级用例的绝对增量是 0.2~0.4 µs（多出的平台
`ReduceSum` 建立开销与多一组归约缓冲），大 shape 反而更快（59.18 → 40.73 µs）。
折算后 G/N 中位仍远高于 mean ≥ 1.2 / min ≥ 0.5 的判据线（见 `05_test_result/performance/`）。
本轮按**已知回归**记录、不改内核：换取的是 dim 语义纠正、7030 大 D 分块的精度提升与大 shape 收益。

## 4. 受阻的验证腿

**三方精度 `precision/` 与 `invoke_path/` 的三方性能四列**：竞品 A100 经 frp 隧道接入，本轮隧道不通
（跳板机 `127.0.0.1:60023` 直接 `Connection refused`，`frp_fleet.py status` 全部客户端 DOWN）。
实跑 56 例的判据层 reason 一律是 `third_party unavailable`，属基础设施不可用，与内核实现无关。
两份结果表**保持原样、未拿旧数据冒充本轮结论**；隧道恢复后按各自「复现方法」行重跑替换即可。
