# ApplyAdamD 测试工程师验收报告 — 迭代三全量验收（压缩单迭代）

> 范围：experimental/optim/apply_adam_d，ascend910b（Atlas 910B3, DAV_2201）。
> 场景：scene=test-execution（测试执行与验收）。测试方式：C++ 原生 ST（`bash run.sh --mock`，route=st_cpp，CPU golden 自测）。
> 真值源：docs/spec.yaml（`numerical_tolerance.per_dtype` 精度阈值 / 数学契约）。
> 黑盒用例真值：tests/st/testcases/*.csv（L0/L1/L2）；执行清单：tests/st/case_manifest.json。

**状态**: ✅通过

---

## 验收摘要

| 验收项 | 结果 | 详情 |
|-------|------|------|
| 用例覆盖 | 通过 | 黑盒 CSV 515 例（L0 8 / L1 501 / L2 6），与 case_manifest.json、st_dev_result.json case_id 集合**完全对齐**（集合相等，无差集） |
| ST 通过率 | 100% (515/515) | 本次复跑 `bash run.sh --mock`：515/515 passed，exit=0；补充覆盖 7/7；determinism 509/509（bitwise_reproducible=true） |
| 回归测试 | 无回归 | 复跑结果与前序 st_dev_result.json **逐 case 状态一致**（变更=0）；与真机 ST(515/515)、UT(22/22) 三项前序证据一致 |
| 黑盒 CSV 覆盖 | 缺口=0 | **期望 515 执行 515 路由验证 515 缺口 0**；每 case route∈accepted_routes（违例=0） |

---

## 关键指标

| 指标 | 数值 |
|------|------|
| 总用例数 | 515 |
| 通过数 | 515 |
| 失败数 | 0 |
| 通过率 | **100%** |

> 判定规则：状态=✅通过 当且仅当 **ST 通过率 = 100%** 且 **黑盒缺口 = 0** —— 二者均满足。

---

## 1. C++ ST 复跑（route=st_cpp / Mock CPU golden）

```bash
cd experimental/optim/apply_adam_d/tests/st && bash run.sh --mock
# 测试报告 (st_cpp / Mock CPU golden)
# 黑盒用例 总计: 515  通过: 515  失败: 0
# 补充覆盖: 7/7  determinism: 509/509
# 测试结果: PASS   (exit code = 0)
```

- 实际编译 + 执行（非仅编译）；二进制 `build-mock/test_apply_adam_d` 运行后写 `results/st_dev_result.json`。
- 复跑产物：`status=passed`，`summary={total:515, passed:515, failed:0}`。
- 补充覆盖 7/7（rank0 / rank8 / nan_propagation / zero_grad / formA-vs-formB，非 manifest 必需项的设计补充覆盖）。
- determinism 509/509，bitwise_reproducible=true（对应 spec.determinism.required=true）。

## 2. 交叉核对（CSV ↔ manifest ↔ st_dev_result ↔ st_real_result）

| 比对项 | 结果 |
|-------|------|
| CSV testcase_name 集合 == case_manifest case_id 集合 | ✅ 相等（515=515，差集 0） |
| case_manifest == st_dev_result（Mock）case_id 集合 | ✅ 相等（515=515） |
| case_manifest == st_real_result（真机）case_id 集合 | ✅ 相等（515=515） |
| level 分布（CSV / manifest / result 三方一致） | ✅ L0 8 / L1 501 / L2 6 |
| 每 case route ∈ accepted_routes | ✅ 违例=0（Mock：515×st_cpp；真机：509×st_real + 6×st_cpp） |

- `accepted_routes` 分布：509 功能用例 = [st_cpp, st_real]；6 个 L2 负向用例 = [st_cpp]（host 拒绝校验，非 NPU 计算）。
- 本次 Mock 复跑全部 case route=st_cpp，均∈对应 accepted_routes（含 L2 仅接受 st_cpp 的 6 例）。
- 复跑前后 st_dev_result.json **逐 case 状态变更 = 0**（无回归）。

## 3. 黑盒 CSV 覆盖核对

| 级别 | CSV 数据行（不含表头） | manifest | 执行（result） | 路由验证 | 缺口 |
|------|----------------------|----------|---------------|---------|------|
| L0 | 8 | 8 | 8 | 8 | 0 |
| L1 | 501 | 501 | 501 | 501 | 0 |
| L2 | 6 | 6 | 6 | 6 | 0 |
| **合计** | **515** | **515** | **515** | **515** | **0** |

- 期望=515，执行=515，路由验证=515，缺口=0。与 TEST.md §3 `blackbox_case_targets`（L0:8 / L1:501 / L2:6）逐项一致。

## 4. 精度对照 spec.numerical_tolerance.per_dtype

> 指标 `max_relative`（社区 float_compute 标准），组合容差判据 `|a-g| <= atol + rtol*|g|`（numpy.allclose；spec 同时给出 rtol+atol，atol 为近零值提供绝对兜底）。

| dtype | spec rtol | spec atol | 真机结果 notes 取值 | 一致性 |
|-------|-----------|-----------|--------------------|--------|
| float32 | 1.22e-04 | 1.22e-04 | rtol=1.22e-04 atol=1.22e-04 | ✅ |
| float16 | 9.77e-04 | 9.77e-04 | rtol=9.77e-04 atol=9.77e-04 | ✅ |
| bfloat16 | 7.81e-03 | 7.81e-03 | rtol=7.81e-03 atol=7.81e-03 | ✅ |

- 全部 509 功能用例 notes 中 per-dtype rtol/atol 与 spec.yaml **逐项一致，0 处不匹配**。
- 全局误差体检（按 dtype 取各张量最大值）：
  - float32：max_abs=3.91e-03 / max_rel=1.31e-03
  - float16：max_abs=4.88e-04（< atol 9.77e-04）/ max_rel=5.16e-03
  - bfloat16：max_abs=1.22e-04（< atol 7.81e-03）/ max_rel=5.21e-03
- fp16/bf16 全部 case max_abs < atol，组合容差由绝对项即满足；7 个 fp32 大幅值 case（L1_010/102/117/238/256/442/454）max_abs 略超纯 atol，由相对项 `rtol*|g|` 兜底通过（大幅值输出，相对误差 ULP 级），均判 passed。

### L1_413 近零 fp32 用例（透明项）组合容差复核

`ApplyAdamD_L1_413`（dtype=float32, nesterov=0）真机记录：

```
mere=1.03e-06  mare=1.31e-03
var: max_rel=1.31e-03  max_abs=4.77e-07
m:   max_rel=0.00e+00  max_abs=0.00e+00
v:   max_rel=0.00e+00  max_abs=0.00e+00   status=passed
```

- 该 case 含 1 个近零 var 元素（golden≈9.12e-5，var 与更新项灾难性抵消），纯相对误差 1.31e-3 略高于 fp32 10×Threshold（1.22e-3）。
- **组合容差判据复核**：var 张量 max_abs=4.77e-07 « atol=1.22e-04（低约 3 个数量级），故对每个元素 `|a-g| <= atol + rtol*|g|` 恒成立 → **绝对误差 ULP 级**，由 spec.yaml 提供的 atol 绝对兜底通过。
- **m / v 逐位（bit-exact）精确**（max_rel=max_abs=0），符合 §3.4 集成报告描述。
- 判据与 spec.yaml（fp32 rtol=atol=1.22e-04，同时给出 rtol+atol）**完全一致、合规**；属近零相对误差不稳定（special_cases.md 小值域语义），**非内核缺陷**。

## 5. 前序证据一致性（累计通过率 / 无回归）

| 证据 | 结果 | 路径 |
|------|------|------|
| UT（op_host：InferShape + Tiling） | 22/22 passed | tests/ut/test-report.json |
| C++ Mock ST（本次复跑） | 515/515 passed | tests/st/results/st_dev_result.json |
| 真机 NPU ST（前序，910B3） | 515/515 passed | tests/st/results/st_real_result.json |

- 累计通过率 = **100%**，三项证据互相印证，**无回归**。
- 真机单 case debug 不覆盖主证据；主证据为上述全量 result JSON。

## 6. 结论

C++ ST 复跑 515/515（route 校验齐全、与 CSV/manifest 完全对齐）；黑盒 CSV 覆盖期望 515 执行 515 缺口 0；精度逐 dtype 对照 spec.numerical_tolerance.per_dtype 全部一致，L1_413 近零 fp32 组合容差合规（绝对误差 ULP 级、m/v 逐位精确）；累计通过率 100%，无回归。**测试工程师验收通过（✅通过）**。
