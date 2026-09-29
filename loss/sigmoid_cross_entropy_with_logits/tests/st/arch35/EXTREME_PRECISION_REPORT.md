# SigmoidCrossEntropyWithLogits 极端场景精度复核报告

复核对象：PR !11141 中 `SigmoidCrossEntropyWithLogits` 极端用例的处理。
本报告补回“缩小输入范围前”的失败场景，作为可复现测试保留，并给出独立高精度参考、
NPU 输出、绝对/相对误差、当前 TTK 判据，区分 **golden 错误 / kernel 精度问题 /
比较器适用性问题**三类归因。

- 硬件：Ascend950PR NPU（`Ascend950PR_9579`，Device 0）
- CANN 9.2.0-beta.1 / TTK 3.0.0 Rev 40f91a7 / Python 3.12.9 / numpy 1.26.4 / ml_dtypes
- 仅新增测试资产，未改动任何生产 Host/Kernel/Tiling/InferShape/def
- 参考完全独立：由 numpy float64 从**输入**重建，绝不调用被测 NPU 算子求 golden

> **算子范围**：本 issue 仅含 `loss/sigmoid_cross_entropy_with_logits` 与
> `loss/sparse_softmax_cross_entropy_with_logits`；**不含 `loss/sigmoid_cross_entropy_with_logits_v2`**，
> 不修改 V2 的实现或测试资产。
>
> **golden 对标**：正式 golden **直接调用 `tf.nn.sigmoid_cross_entropy_with_logits`**
> （`logits=predict`、`labels=target`），返回逐元素 `loss`；已替换此前自写的 NumPy 核心公式，
> NumPy 仅用于必要的输入/输出与 dtype 适配。**不引入 V2 的 weight/pos_weight/reduction 属性，
> 不执行默认 mean/sum 归约，不混用 SigmoidCrossEntropyWithLogitsV2**；注册名与目录保持
> `sigmoid_cross_entropy_with_logits`。TensorFlow 2.19.0，CPU 支持 fp64/fp32/fp16/bf16；
> fp16/bf16 先 upcast float32 计算（高精度稳定参考，fp16 直算偏差~7e-3、upcast~9e-7）再回写 IR dtype。
> 本表中每例 golden 均由该 tf.nn 路径产生（`gold~fp64` 列即其与独立 fp64 的偏差）。

---

## 1. 结论速览

| 场景 | 用例数 | 默认 `stat_rel_err` | CANN 混合容差契约 |
|---|---|---|---|
| 常规主套件（中等幅值 \|logit\|≲10） | 10 | **10/10 PASS** | 10/10 PASS（更宽松，天然通过） |
| 极端套件（补回失败场景，含大幅值/纯近零） | 9 | **1/9 PASS**（8 例 FAIL） | **9/9 PASS** |

- **golden 正确**：每例 golden 与独立 fp64 参考的最大绝对偏差 ≤ 对应 dtype 在该量级的 1 个 ULP。
- **kernel 精度达标**：每例 NPU 与独立 fp64 参考满足完整 CANN 契约（`matched_ratio=1.0000`，
  `max_abs_error` 远低于上限）。
- **失败根因 = 比较器适用性**：极端套件 8/9 在 `stat_rel_err` 下 FAIL，**完全**因为存在
  近零 golden（`min|golden|` 低至 1e-22 ~ 1e-27，远低于该指标 `FLOOR=1e-7`），使相对误差被放大；
  契约用 `atol` 约束近零元素（`float_compute.md` 明示“保证小值场景合理误差范围，天然避免除零”），
  故 9/9 PASS。

> 本报告**未通过缩小输入范围**获得通过，也未吞异常/跳过比较/硬编码期望值。比较规则的切换
> （`stat_rel_err` → CANN 混合容差）有契约依据，并给出前后结果；见 §4、§5。

---

## 2. 极端场景补回清单（`ttk_kernel_sigmoid_cross_entropy_with_logits_extreme.csv`）

| 用例 | dtype | shape | logit 范围 | target | 覆盖意图 |
|---|---|---|---|---|---|
| ext_001 | float32 | (16,64) | (-20, 20) | (0,1) | 大幅值，饱和区 loss→0 与线性区并存 |
| ext_002 | float32 | (128,64) | (-15,15) | (0,1) | 大幅值，较大规模 |
| ext_003 | float16 | (8,64) | (-100,100) | (0,1) | fp16 极大幅值，上/下溢稳定性 |
| ext_004 | float32 | (16,64) | (-1000,1000) | (0,1) | fp32 极端幅值 |
| ext_005 | float32 | (64,32) | (-50,-1) | (0,1) | 全负 logit，近零 loss 密集 |
| ext_006 | bfloat16 | (48,24) | (-30,30) | (0,1) | bf16 大幅值 |
| ext_007 | float16 | (32,32) | (-30,30) | (0,1) | fp16 大幅值稳定路径 |
| ext_008 | float32 | (64,32) | (-60,-20) | (0,0) | **纯近零 loss**（target=0，softplus(负大)→0） |
| ext_009 | float16 | (64,16) | (-40,-10) | (0,0) | **fp16 纯近零 loss** |

每行 CSV 已按 dtype 写入 CANN 契约容差：`precision_tolerances=((rtol, ptol),)`、
`absolute_precision=(atol,)`，其中 fp16 `rtol=atol=2^-9`、bf16 `rtol=atol=2^-6`、
fp32 `rtol=2^-10, atol=2^-16`，`ptol=1-0.99=0.01`。这些列在 `--compare close` 下生效。

---

## 3. 逐例证据表（真实 NPU dump，seed=0）

`gold~fp64`＝golden 与独立 fp64 参考最大绝对偏差；`npu~fp64`＝NPU 与 fp64 参考最大绝对偏差；
`npu~gold`＝NPU 与 golden 最大绝对偏差；`min|gold|`＝该例 golden 最小绝对值。

| 用例 | dtype | gold~fp64 | npu~fp64 | npu~gold | min\|gold\| | SRE 默认 | 契约 matched/max_abs(限) | 契约 |
|---|---|---|---|---|---|---|---|---|
| ext_001 | float32 | 1.07e-06 | 1.07e-06 | 9.54e-07 | 2.06e-09 | FAIL | 1.0000 / 9.54e-07 (1e-2) | PASS |
| ext_002 | float32 | 1.13e-06 | 1.15e-06 | 9.54e-07 | 3.06e-07 | FAIL | 1.0000 / 9.54e-07 (1e-2) | PASS |
| ext_003 | float16 | 3.12e-02 | 3.12e-02 | 5.96e-08 | 0 | FAIL | 1.0000 / 5.96e-08 (1e-1) | PASS |
| ext_004 | float32 | 4.55e-05 | 4.55e-05 | 4.77e-07 | 0 | PASS | 1.0000 / 4.77e-07 (1e-2) | PASS |
| ext_005 | float32 | 1.91e-06 | 1.91e-06 | 9.54e-07 | 1.93e-22 | FAIL | 1.0000 / 9.54e-07 (1e-2) | PASS |
| ext_006 | bfloat16 | 6.25e-02 | 6.25e-02 | 4.77e-07 | 9.37e-14 | FAIL | 1.0000 / 4.77e-07 (1e-0) | PASS |
| ext_007 | float16 | 7.81e-03 | 7.81e-03 | 1.19e-07 | 0 | FAIL | 1.0000 / 1.19e-07 (1e-1) | PASS |
| ext_008 | float32 | 1.61e-16 | 2.06e-09 | 2.06e-09 | 8.76e-27 | FAIL | 1.0000 / 2.06e-09 (1e-2) | PASS |
| ext_009 | float16 | 2.98e-08 | 5.92e-08 | 5.96e-08 | 0 | PASS* | 1.0000 / 5.96e-08 (1e-1) | PASS |

> 数值为新 golden（`tf.nn.sigmoid_cross_entropy_with_logits`）实测；BEFORE=1/9、AFTER=9/9 与旧结论一致，
> 个别用例 SRE 标记随 golden 微小差异变动（ext_003/ext_004 边界处翻转），不影响归因与契约结论。
>
> 注：`gold~fp64` 中 fp16≈3.1e-2、bf16≈6.25e-2 并非误差，而是 golden 以 fp16/bf16 存储时在
> 该 loss 量级（约 100、30）的**正常量化 ULP**（fp16@128 的 ULP=0.0625，bf16@32 的 ULP=0.125）。
> `npu~fp64` 与 `gold~fp64` 基本相等，说明 NPU 与理想 fp64 结果同样准确。
> ext_009 单次 seed 下 SRE 恰好 PASS，但同类纯近零场景在其它 seed 下会 FAIL，归因与 ext_008 一致。

---

## 4. 契约依据（比较规则切换的合法性）

浮点计算类算子的权威精度标准为 **CANN 浮点计算精度标准（混合容差 Mixed Tolerance）**
（`ops-precision-standard/references/float_compute.md`）：

- 逐元素通过：`|actual - golden| ≤ atol + rtol·|golden|`；
- 用例通过：`matched_ratio ≥ 0.99` **且** `max_abs_error ≤ max_abs_error_limit`；
- 标准明确指出 **atol 用于“保证小值（golden 接近 0）场景下的合理误差范围，天然避免除零问题”**。

社区默认 `stat_rel_err` 采用纯相对误差 `|a-g|/(|g|+1e-7)`，当 `|golden| ≪ 1e-7` 时相对误差被放大，
对“自信正确预测处 loss→0”的合法输出产生伪失败。因此对本浮点算子，切换到混合容差**不是放宽阈值，
而是采用与算子类别匹配的权威判据**——切换前后结果见 §5，容差取值严格取自上表契约，未自定义放宽。

---

## 5. 前后结果（BEFORE / AFTER，均为真实 NPU + 独立复核双证）

**BEFORE — 默认 `stat_rel_err`（TTK 实测）**
```
python3 -m ttk kernel -i .../ttk_kernel_sigmoid_cross_entropy_with_logits_extreme.csv \
  --plugin .../tests/assets --dev 0 --seed 0
=> Total 9, PASS 1, FAIL 8  (PassRate 11.11%)
```

**AFTER — CANN 混合容差（TTK `--compare close`，容差取自 CSV 契约列）**
```
python3 -m ttk kernel -i .../ttk_kernel_sigmoid_cross_entropy_with_logits_extreme.csv \
  --plugin .../tests/assets --dev 0 --seed 0 --compare close
=> Total 9, PASS 9, FAIL 0  (PassRate 100.00%)
```

**独立复核（不依赖被测算子）**：`sigmoid_extreme_precision_probe.py` 从 dump 重建 fp64 参考，
复刻 `stat_rel_err` 得 1/9，并按完整契约（含 `max_abs_error ≤ limit`，`--compare close` 本身不校验该项）
得 9/9，与 TTK 实测一致。

```
python3 -m ttk kernel -i .../ttk_kernel_..._extreme.csv --plugin .../tests/assets \
  --dev 0 --seed 0 --dump in,out,golden --dump-format npy --single-log   # 落 dump
python3 sigmoid_extreme_precision_probe.py <dump_dir>                      # 复核证据
```

---

## 6. 三分类归因

0. **golden 来源：** 每例 golden 由框架标准算子 `tf.nn.sigmoid_cross_entropy_with_logits`
   （fp16/bf16 先 upcast fp32）产生，独立于被测 NPU 算子。
1. **golden 错误？否。** 所有用例 `gold~fp64` ≤ 1 个 dtype-ULP（fp32≤4.6e-5、fp16≤3.1e-2、
   bf16≤6.25e-2 均为对应量级正常量化），golden 数学正确。
2. **kernel 精度问题？否。** 所有用例 NPU 满足完整 CANN 契约：`matched_ratio=1.0000`，
   `max_abs_error`（fp32≤4.6e-5<1e-2、fp16≤5.96e-8<1e-1、bf16 4.77e-7<1e-0）远低于上限。
3. **比较器适用性问题？是。** 极端套件 8/9 在 `stat_rel_err` 下 FAIL，唯一原因是近零 golden
   （`min|gold|` 低至 1e-22~1e-27 ≪ FLOOR=1e-7）放大相对误差；改用契约 `atol` 约束近零后 9/9 PASS。

---

## 7. 未解决项 / 已知限制（须知悉）

**TTK 架构限制：CANN 混合容差（`isclose`/`close`）仅能经 CLI `--compare close` 选择，
无法通过随算子提交的 Spec 自动在 CI 生效。** 依据 TTK 源码：

- `ttk/test_spec/validator.py`：`Spec.tolerance.standard` 仅接受 2.1 官方标准
  `{stat_rel_err, binary_equal, cross_check, quant}`，并**显式拒绝** `isclose`/`close`
  （归为“framework enhancement/alias（CLI-only via --compare）”）。
- `ttk/core_modules/comparison/resolve.py`：比较标准的选择优先级为 `CLI --compare > Spec.tolerance
  > 默认 stat_rel_err`；**CSV 无 per-row 比较标准字段**，`precision_tolerances/absolute_precision`
  只为选定比较器提供 rtol/ptol/atol，不能*选择*比较器。
- `cross_check`（唯一近零感知的 Spec 可路由标准）需要注册**第二实现（third_party）**做相对比值判据，
  且其 fp32 近零阈值 `small_value_atol=2^-30(≈9.3e-10)` 比混合容差 `atol=2^-16` **更严**，
  不适配本场景。

**影响**：极端套件无法仅凭提交测试资产在“默认比较器”的 CI 通道下自动判 PASS；其契约合规必须以
`--compare close` 运行来体现（本报告 §5 已给出该可复现命令，结果 9/9）。极端 CSV 默认判据下会报 FAIL，
属上述已知比较器适用性伪失败，非 golden/kernel 缺陷。

**建议**（供评审决策，未擅自改动生产或 CI 配置）：
- 对本浮点损失算子的极端套件，CI 以 `--compare close` 执行（容差已随 CSV 契约列固化）；或
- 由 TTK 侧评估放开 Spec 层的混合容差路由，使算子可将“浮点混合容差”写入 Spec 自动生效。

未发现生产侧（Host/Kernel/Tiling/InferShape/def）缺陷，故不新建生产 issue。

---

## 8. 交付物

- `tests/st/arch35/ttk_kernel_sigmoid_cross_entropy_with_logits_extreme.csv` —— 补回的极端可复现用例（9 例，含契约容差列）
- `tests/st/arch35/sigmoid_extreme_precision_probe.py` —— 独立高精度复核工具（从 dump 重建 fp64 参考，双判据）
- `tests/st/arch35/EXTREME_PRECISION_REPORT.md` —— 本报告
- 常规主套件 `ttk_kernel_sigmoid_cross_entropy_with_logits.csv`（10 例）保持默认判据 10/10 PASS，未改动
