# AR_FULLLOAD 直调联调结果（迭代一 · cannsim）

> **执行日期**：2026-09-03（主轮）；**2026-09-03 验收复跑更新**：L0_007 由 pending 转 PASS（8/8）
> **任务**：迭代 1 联调验证补充项 —— ST 用例数据 × 主线 kernel 的 kernel 级精度验证
> **运行环境**：cannsim 仿真（camodel 直接执行方式，CANN 9.2.0 `tools/simulator/Ascend950PR_9599`，
> LD_LIBRARY_PATH 前置注入仿真 driver）；**非 NPU 实测**（实机 Ascend950PR_9579 NPU Alarm，
> 8C4BA00C，容器内不可 reset）
> **原始日志**：`results/cannsim_arfullload_st_run.log`（验收复跑轮，8 PASS / 3 SKIP）、
> `results/cannsim_l0_007_retry.log`（主轮 L0_007 单独重试，历史 SIGKILL 记录）

## 0. 迭代二全路由升级（2026-09-03，B 轨道）

迭代二将本工程扩展为**全路由 × 双 dtype**（详见 `../results/iter2_dev_result.md` §3.4）：

- 被测 kernel 切换为**主线源码零拷贝**（迭代二 a1_main 整合后的正式实现，非穿刺副本）：
  `l2n_arfullload{,_fp32}`（AR_FULLLOAD）+ `l2n_st_routes{,_fp32}`（ELEWISE / AR_SPLIT_D /
  ARA_STRIDED / MULTI_SEG 四路由统一 harness，Host tiling = 主线 `l2_normalize_tiling.cpp`
  公式零修改复刻 + 判定表 auto 路由）；
- 统一驱动 `scripts/run_st_kernel_level.py`：**33/33 PASS**（L0 30 全 dtype + det_* 3 双跑），
  含非 AR 路由 fp16 12 条（迭代一遗留补齐）、fp32 各路由 ≥1 条、det 3/3 bitwise；
  **ST 发现缺陷 1 项**：MULTI_SEG 内段行距 fp16 粒度硬编码（fp32 非对齐列错位；
  `../../../issues/issue_20260903_mseg-fp32-rowstride_01.md`）；
- 证据：`results/cannsim_iter2_full_run.log` + `results/iter2_kernel_results.json`（33 条）；
  迭代一回归口径保留：`bash run.sh --ar-only`。

## 1. 验证形态

ST 的 GE IR registry invoke 链路（`ge::Session::RunGraph`）需要 GE 图引擎运行时 + 真实 device
driver，cannsim（camodel）仅覆盖 kernel 直调层（`<<<>>>`），**不可行**。本工程为降级联调：

| 环节 | 来源 | 说明 |
| --- | --- | --- |
| 被测 kernel | **主线源码零拷贝引用**（`op_kernel/arch35/l2_normalize_regbase_ar_full_load.h`，CMake include 路径直指主线目录） | 验证的就是主线代码，非 .asc 副本；主线文件一行未改 |
| Host tiling | 主线 `op_host/arch35/l2_normalize_tiling.cpp` 公式**零修改复刻**（SolveArFullLoadRows / SplitRowsByCore / ComputeReduceBufSize / 常量原值） | 平台参数运行时查询（64 核 / UB 221184B，cannsim 提供，无硬编码） |
| 测试数据 | **ST fixture**（`../build-mock/fixtures/`，gen_l2n_fixture.py 从 L0 CSV 真值源确定性生成） | 输入 fp16 bin + FP64 golden bin + manifest |
| 精度判据 | spec `numerical_tolerance.per_dtype[FLOAT16]`：rtol=atol=2^-9，matched_ratio≥0.99，max_abs_error≤0.1（与 ST `CompareWithTolerance` 同口径） | 逐元素混合容差 + 双门槛 |
| 用例筛选 | 驱动脚本复刻主线判定表（合轴 CollapseDims python 镜像）：AR 路由 = segCount==1 且 a0Size==1；FULLLOAD/SPLIT_D 阈值由 host 运行时判定（exit 2 → SKIP） | 20 条 fp16 子集中 AR 路由 11 条，其中 3 条为 SPLIT_D 路由（正确 SKIP） |

工程结构：`CMakeLists.txt`（对齐 probe 邻居约定）/ `op_host/l2n_arfullload.asc`（host main）/
`op_kernel/l2n_arfullload_entry.asc`（直调入口）/ `scripts/run_st_arfullload.py`（驱动+比对）/
`run.sh`（cannsim 环境注入）。执行：`bash run.sh`（编译 -j16 → fixture 校验 → 逐用例仿真）。

## 2. 结果

**状态：✅ 通过（AR_FULLLOAD 路由 8 条执行用例 8 PASS / 0 FAIL / 0 pending）**

| # | 用例 | dims | axis | a1Size | rSize | eps | 结果 | maxAbs | matched_ratio |
| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| 1 | l2_normalize_L0_001 | [5] | [0] | 1 | 5 | 9.43e-4 | **PASS** | 3.13e-06 | 1.000000 |
| 2 | l2_normalize_L0_005 | [27,352,4,2,8] | [-1] | 76032 | 8 | 0.815 | **PASS** | 2.44e-04 | 1.000000 |
| 3 | l2_normalize_L0_006 | [13,7,11,35,1,1,4] | [-1] | 35035 | 4 | 0.0587 | **PASS** | 2.44e-04 | 1.000000 |
| 4 | l2_normalize_L0_007 | [3,2943,4,1,4,2,2,3] | [-1] | 565056 | 3 | 4.15e-4 | **PASS**（2026-09-03 验收复跑转 PASS，见 §3） | 2.44e-04 | 1.000000 |
| 5 | l2_normalize_L0_013 | [1,1,11] | [-1] | 1 | 11 | 1e-4 | **PASS** | 8.70e-05 | 1.000000 |
| 6 | l2_normalize_L0_015 | [1069,3,17] | [-1] | 3207 | 17 | 9.68e-4 | **PASS** | 1.22e-04 | 1.000000 |
| 7 | l2_normalize_L0_tk_ar_full_128x768 | [128,768] | [-1] | 128 | 768 | 1e-4 | **PASS** | 3.05e-05 | 1.000000 |
| 8 | l2_normalize_L0_tk_ar_full_16x16_neg1 | [16,16] | [-1] | 16 | 16 | 1e-4 | **PASS** | 1.18e-04 | 1.000000 |

- 全部 PASS 用例 matched_ratio = 1.000000（逐元素全匹配）；maxAbs ≤ 2.44e-04（fp16 半 ulp 量级，
  远低于 0.1 门槛）。
- **l2_normalize_L0_tk_ar_full_128x768 为 PLAN 迭代一主线 shape**（R=768、ubFactorN=15、多核+行块），
  主线 kernel 全链（DataCopyPad→VF 寄存器 Cast→AR ReduceSum→DIST_BRC_B32 广播→Maxs→Sqrt→Div→
  CAST_RINT 收缩写回）kernel 级验证通过。
- 3 条 SPLIT_D 路由用例（L0_009 R=125726 / L0_010 R=5507199 / tk_ar_split_8x65536 R=65536）被 host
  阈值判定正确拒绝（exit 2 SKIP），与 CSV 路由备注一致 —— 佐证 host FULLLOAD/SPLIT_D 阈值判定正确。
- 9 条非 AR 路由用例（ELEWISE/ARA/MULTI_SEG）由驱动脚本按判定表自动排除：主线对应模板为迭代二
  桩（PLAN 迭代一 scope），其 kernel 逻辑由 4 项穿刺独立验证（PROBE_SUMMARY.md，shape 与对应 ST
  用例同构：[4096]/[8,65536]/[4,64,128]/[2,3,4]×ax[0,2]）。

## 3. L0_007 说明（主轮 cannsim SIGKILL → 验收复跑转 PASS）

- 主轮现象：shape [3,2943,4,1,4,2,2,3]（R=3，a1Size=565056 行，1.7M 元素）在 ESL 仿真两次尝试
  （主轮 + 单独重试）均于 Cycle Count ~270k 处被 SIGKILL 静默终止，当时判定为仿真环境资源限制
  （`issues/issue_20260903_cannsim-large-rows-sigkill_01.md`），标记 pending 真实 NPU。
- **验收复跑（2026-09-03 09:27–09:42）**：同一工程、同一 fixture、同一 kernel 零拷贝引用，L0_007
  完整跑通：matched_ratio=1.000000，maxAbs=2.44e-04（与其余 7 条 PASS 用例同量级），输出
  3,390,336 B（= 1,695,168 × fp16）落盘 `output/l2_normalize_L0_007.output.f16.bin`。
- 结论：主轮 SIGKILL 为**瞬时环境资源竞争**（非 kernel 缺陷、非规模硬上限）；复跑后
  issue_20260903_cannsim-large-rows-sigkill_01 在 cannsim 证据等级下闭环，真实 NPU 实测仍随
  e2e pending 一并执行。

## 4. 复现

```bash
cd tests/st/direct_invoke
bash run.sh                # 编译（-j16）+ fixture 校验 + AR 路由 fp16 用例 cannsim 仿真
# 单用例示例：
#   L2N_A1=128 L2N_R=768 L2N_EPS=1e-4 \
#   L2N_INPUT=../build-mock/fixtures/l2_normalize_L0_tk_ar_full_128x768.input.f16.bin \
#   L2N_OUTPUT=output/xxx.bin ./build/l2n_arfullload   #（需先 source CANN set_env.sh 并注入 camodel LD_LIBRARY_PATH，见 run.sh）
```

依赖：ST fixture 先行生成（`bash tests/st/run.sh --mock`）；CANN 9.2.0（含 Ascend950PR_9599 camodel）。
