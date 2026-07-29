# ISSUE-006 — 首位空子张量致同列 momentum-buffer(y) 输出不匹配

**状态**: 已修复并验证（root cause = host tiling/infershape，非 harness；TTK 6b low 19/19 PASS）
**发现阶段**: 阶段二↔三之间 · W 任务（白盒 TTK kernel 6b）
**影响**: fused_sgd A5(DAV_3510)，仅当 params TensorList **首位**子张量 numel=0 时

## 定位结论（developer）

**根因（host 侧，非 kernel 数值、非 TTK harness）**：tiling 与 infershape 均只探测
momentum 列表的**首个子张量**来判断整条列表是否提供：

- `fused_sgd_tiling.cpp::CheckOptionalInputs()` 旧逻辑 `GetDynamicInputShape(INPUT_MOMENTUM_BUFFER_IDX, 0)`
  发现子张量0 有零维 → `useMomentum_=0` → kernel 对**全部** index 跳过 y 回写。
- `fused_sgd_infershape.cpp` 同型缺陷：首位空 → momentum 输出 shape 整体不设置。

首位空子张量（leading-empty，合法空 Tensor）使这两处误判「整条列表不存在」，
故 y[1..19] 从未被写回 → readback 返回未改动的输入 x（NPU Actual ∈ 输入 x 值域
(-4.03,2.78)，golden = g_bar = g/s ≈ 3.4~3.78）。params/grads 回写不受
`useMomentum_` 门控，故照常 100%。**排除 harness**：TTK inplace 解析、HBM
ListTensorDesc 布局、re-nest 全部按 flat 下标保序（profiling_structure.py:63-66、
rts_sequence.py:278-317、rts_structures.py:462-468）。

**修复（A2/A3-safe，最小改动，仅 host）**：
- tiling `CheckOptionalInputs()`：改用 `GetInputInstanceInfo(momentum)->GetInstanceNum()==tensorNum_`
  判列表存在，再遍历所有子张量，**任一** numel≠0 即 `useMomentum_=1`。
- infershape：改用同样的 instance-count 判据 `hasMomentumList`，逐 index 从各自输入
  shape 派生 momentum 输出 shape。
- kernel（arch35 + f32）**无需改动**：既有 `if (tensorDataNum==0) continue;` 已正确逐
  index 跳过空子张量；y 寻址 `GetDataPtr<T>(idx)` 与 params/grads 对称。A2/A3 共享同一
  tiling，故修复对其同样生效且行为一致。

**验证（真实 NPU，Ascend950PR，TTK kernel `--compare close`）**：low 全 19/19 PASS，
含 first/middle/last/all-empty 四个边界；case00003/case00006 全部 60 输出子张量
（含 y[1..19]）100.0%，DYN_MEM 全 OK，tiling key 恒 0。

## 现象（可复现）

TTK kernel 6b（19 low 用例，动态编译，真实 NPU，`--compare close`）：

| 用例 | params 空张量位置 | 结果 |
|------|------------------|------|
| case00002（N=20 全非空） | — | PASS |
| case00000（N=37 全非空） | — | PASS |
| case00005_params_last_empty | 末位 | **PASS** |
| case00007_params_all_empty | 全空 | **PASS** |
| case00003_params_first_empty | 首位 (0,0,0,0,0) | **FAIL** |
| case00006_params_partial_empty | 首位 (1,1,2,5,0) | **FAIL** |

失败用例 60 个输出子张量（params0-19 / grads20-39 / **y40-59**）中：
- params[0..19]、grads[0..19]：**全部 100%**
- y[0]（空）：100%
- **y[1..19]：0.0%**（完全不匹配）

## 关键判据

1. **位置相关**：仅「首位」空 → 失败；末位/全空 → 通过。指向前缀相关的下标/偏移。
2. **仅 y 受损**：params 输出 `θ-lr·g_final` 与 y 输出 `v_{t+1}` 在本用例（is_first_step=True,
   momentum=0）**同源于 g_bar**；params 正确 ⇒ kernel 内 v_next 计算正确 ⇒ y 写回环节异常，
   而非数值计算异常。
3. **golden 无位置耦合**：golden 按子张量独立计算 `y[i]=g_bar[i]`，首位空不影响 y[1..19]，
   排除 golden_plugin 逻辑致因。
4. 全部用例属性一致：`is_first_step=True, momentum=0, weight_decay=0, nesterov=False`。

## 初步研判方向（供 developer）

- 高度疑似 kernel 侧「多张量 tiling / y(momentum buffer) 输出写回」在**首个子张量 numel=0**
  时的前缀寻址/核内张量索引 off-by-one，且仅体现在第 3 个 inplace 输出 list(y)。
- 需排除的 harness 因素：TTK 对含空子张量的 inplace TensorList 的 y 缓冲 HBM 分配/回读
  是否与 params/grads 一致（params/grads 同列同 tiling 却正常，倾向 kernel 侧）。
- 交叉参照：阶段二黑盒 ST 554/554（真实 NPU）是否覆盖「首位空子张量 + momentum buffer」
  组合；若已覆盖且通过，则应转查 whitebox harness；若未覆盖，则为新暴露的 kernel 边界缺陷。

## 复现命令

```bash
source .../custom_opp_install/vendors/custom_nn/bin/set_env.bash
cd ops-test-kit
python3 -m ttk kernel -i .../whitebox/ttk_fused_sgd_cases_low.csv \
  -t case00003_params_first_empty \
  --plugin .../whitebox/golden_plugin.py -d --compare close --single-log
```

## 影响面与门禁

- 6b 通过率 17/19 = 89.5%，因本 anomaly 略低于 90% 采样门槛。
- 非空数据全部 100%（含 N=37 多核场景），3 dtype 路径均命中 tiling key 0。
- 实质 NPU 覆盖已建立；本项为**边界（首位空张量 + momentum）**专项，独立于主路由覆盖。
