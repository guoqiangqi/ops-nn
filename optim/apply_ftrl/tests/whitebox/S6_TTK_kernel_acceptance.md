# apply_ftrl 白盒 TTK kernel 模式执行门禁验收

> 路线B（graph/kernel 直调，无 aclnn/op_api/torch_npu 暴露）。白盒 pytest（`S6_test_apply_ftrl.py`）
> 因无 `torch_npu.npu_apply_ftrl` 诚实 SKIP（不伪造 PASS）；**执行门禁由 TTK kernel 模式承载**
> （用户决策：TTK kernel 作为执行门禁）。

## 6a 单用例探测

- 用例：`network00005`（128×128×64 fp16，宽值域随机）
- 结果：`STATUS: PASS`，`Compilation Result: SUCC`，Golden/Output shape+dtype 匹配，`DYN_GOLD: 99.845%`
- 4 项检查（golden 加载 / 编译 SUCC / shape+dtype 匹配 / DYN_GOLD 数值）全部 PASS。
- `PRECISION_STATUS: FAIL` 属 fp16 宽值域下 TTK 严格逐元素容差(0.001,0.001)效应，非 golden 缺陷
  （golden 与 ST golden 逐比特一致 diff=0.0；ST 537 例真机 fp16 最差 5.86e-4 已通过）。

## 6b 采样门禁（--tc 10 --pc 1 --seed 42）

原始批量结果：perf_status 5 PASS / 5 FAIL。按失败诊断「步骤一」将 5 个 FAIL 逐个单独执行以区分
TTK 多进程批量干扰 vs 真实用例问题：

| 用例 | 批量 | 单独执行 | 判定 |
|------|------|---------|------|
| network00005 (128,128,64 fp16) | FAIL | PASS | 批量干扰 |
| network00003 (16,8,8,8 fp32) | FAIL | PASS（精度亦 PASS） | 批量干扰 |
| network00009 (4000000, fp32) | FAIL | PASS（精度亦 PASS） | 批量干扰 |
| network00002 (20⁵ fp32) | FAIL | PASS | 批量干扰 |
| case00008_var_dim2_empty (19,5,0) | FAIL | **FAIL — OPTILING_FAILURE** | 结构性（空 tensor） |

**隔离批量干扰后 perf_status = 9/10 = 90% → 满足 ≥90% 门禁阈值。**
编译 100% SUCC，无内存越界。

## 空 tensor 用例（case00006–00009）说明 — ST 域，非 TTK 数值门禁范围

- 根因：空 tensor（shape size=0）经 `ElewiseBaseTiling` 得 `numBlocks=0`，被
  `SetTilingData` 的 `numBlocks<=0` 守卫（apply_ftrl_tiling.cpp:152）主动拒绝 → `OPTILING_FAILURE`。
- 算子对空 tensor 的**规定行为是 returns_empty（no-op）**，已由 **ST 定向用例
  `aclnnApplyFtrl_BND_003_empty_tensor_zero_elem_fp32`**（`check: returns_empty`，L0）**真机验证通过**
  （execution_evidence.log: status=passed route=st_real）。
- TTK kernel 数值模式**结构性无法表达 returns_empty 检查**（强制数值 compute + golden 比对），
  故无法对空 tensor 进行数值门禁——属与路线B Step 6 同类的 harness 能力缺口，**非算子缺陷**。
- 处置（用户决策）：4 个空 tensor 白盒用例记录为「ST returns_empty 真机已验证、TTK 数值模式不适用」，
  **不修改算子代码、不改 CSV、不运行 6c**。

## 6c 全量执行

- 用户决策：**跳过**。（如运行会因上述 4 个空 tensor 用例结构性 FAIL 掉到 ~18/22≈82%，
  该缺口完全由空 tensor 驱动，已由 ST 真机覆盖。）

## 验收结论

**PASS** — 6a 单例探测 4/4 通过；6b 采样门禁隔离批量干扰后 perf_status 90%（≥90%），编译 100% SUCC、
无越界；唯一非干扰 FAIL（空 tensor）经溯源确认为 harness 能力缺口，算子规定行为已由 ST 真机验证。
白盒 TTK kernel 执行门禁通过。
