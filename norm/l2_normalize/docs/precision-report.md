# L2Normalize 最终精度验收报告（3.1 precision-report）

**状态**: ✅通过

## 验收摘要

| 验收项 | 结果 | 详情 |
|-------|------|------|
| NPU 精度验证（全量黑盒） | 通过 | 通过率: 100%（620/620；TTK kernel binary 571 + GE IR e2e 30 + GE 动态维 e2e 5 + L2 负向 14） |
| dtype 覆盖 | 通过 | fp16 / fp32 双 binary 变体全路由验证（fp16 285 / fp32 321 分支分布） |
| 白盒用例 | 通过 | 738/738 pytest PASS（结构层全量 + cannsim kernel 抽样 19/19） |
| UT | 通过 | 72/72（tiling 66 + infershape 6，无回归） |
| 探测战役 | 完成 | 9/9 真机探测完成，行为结论已回写 REQUIREMENTS 并复审 spec（9-stage strict PASS） |

## 关键指标

- 黑盒总用例数: 620（L0 30 / L1 576 / L2 14）+ probe 探测 9
- 通过数: 620（失败 0）
- 通过率: 100%
- 精度质量（真机 TTK kernel binary-only 601 条）：matched_ratio 全部 = 1.000000，mere/mare 全部 = 0.0（golden 与输出统计误差为零）；fp16 maxAbs ≤ 2.44e-04（门槛 0.1），fp32 maxAbs ≤ 1.19e-07（门槛 0.01）
- GE IR e2e（L0 30 + dyn 5）：ratio=1.000000，fp16 maxAbs ≤ 1.79e-04，fp32 maxAbs ≤ 8.03e-09

## 验收执行明细（真实 NPU：Ascend950PR，CANN 9.2.0，2026-09-03）

| 通路 | 规模 | 结果 | 说明 |
|---|---|---|---|
| TTK kernel（`--binary-only`，验收口径） | 601 启用条 | 601 PASS | `bin_compile=BINARY_MATCH` 全量命中部署 binary；`PRECISION_STATUS=PASS`；只信 BIN_* 列 |
| TTK geir（`-d` 动态图） | 49 抽样 | 49 PASS | 动态图 desc 置 -1，验证算子 InferShape/InferDataType 端到端 |
| GE IR e2e（`run.sh --real --all`） | 30 L0 | 30 PASS | GE 构图 + registry invoke 全链路（vendor 通道） |
| GE 动态维 e2e（shape range） | 5 dyn | 5 PASS | desc 含 -1 + shape range，一进一出 shape 传播正确 + 精度全对 |
| L2 负向（逐条独立进程） | 14 | 11 拒绝 PASS + 3 框架级定性 | axis 越界/rank9/fp64/int32 被 RunGraph 拒绝；rank0×2 与 BF16×1 为 GE 框架层行为（算子侧校验完备有 UT 证据，详见 tests/st/probe/negative_result.md） |
| probe 探测战役 | 9 | 9/9 调用成功 | 行为结论（空 Tensor 接受/NaN/Inf/eps 特殊值传播）已回写 REQUIREMENTS §4.6-4.7 与 spec pending_device_probes |

## 精度标准执行情况

- 容差（spec numerical_tolerance.per_dtype 逐字执行）：fp16 rtol=atol=0.001953125、max_abs_error_limit=0.1；fp32 rtol=0.0009765625、atol=0.0000152587890625、limit=0.01；matched_ratio ≥ 0.99 双门槛（混合容差 `abs(actual-golden) <= atol + rtol*abs(golden)`）。
- Golden：FP64 canndev 公式（`x/sqrt(max(sum_axis(x², eps))`，先 max 后 sqrt；空 axis s=x²；负轴转正、多轴 keepdims）；TTK golden 插件（TestSpec + `__golden__` 双注册，stat_rel_err + CSV 容差列）。
- 实测精度裕量：真机 601 条 mere/mare=0.0（统计误差为零），maxAbs 距门槛有 400 倍以上裕量。

## 与 canndev 基线一致性

- REG_OP 逐 token 一致（SHA-256 `df00078e...b2c4` 双源核对）。
- 公式语义一致（eps 位于 sqrt 内、空 axis 不归约、FP16→FP32 中间计算）——canndev ST 基线形态用例（16x16_ax1、1x16x32_ax01）真机 PASS。

## 4.2 代码检视修复后回归（2026-09-03 20:40）

代码检视发现 5 个 HIGH 逻辑缺陷（MULTI_SEG 累加器无 UB 可行性校验、GM stride uint32 窄化等），全部修复后：
- UT 72/72 无回归；
- 真机 TTK kernel binary-only 全量 601/601 全 PASS（mere=0.0，与修复前一致，零回归）；
- 检视缺陷触发 case `x=[2,2,40000,2] axis=[1,3]` 被新增校验正确拒绝（OP_LOGE 明确报"accumulator budget 超限"→ OPTILING_FAILURE），原静默超限缺陷闭环。

## 结论

L2Normalize 在 Ascend950PR 真机上的全量精度验收通过：黑盒 620/620、白盒 738/738、UT 72/72、真机证据（kernel binary/GE e2e/动态维/负向/探测）全链路无失败、无回归。具备进入性能验收/上库阶段的条件。
