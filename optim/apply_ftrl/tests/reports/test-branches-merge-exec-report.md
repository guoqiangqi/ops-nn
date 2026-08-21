# apply_ftrl 迭代1 测试分支执行报告（真机 NPU 验收）

- **算子**: apply_ftrl (ApplyFtrl)
- **阶段**: 第二阶段 迭代1 测试工程师验收
- **设备**: Ascend950PR_9579（真机 NPU / ASCEND_ONBOARD）
- **CANN**: 9.0.0-beta.2
- **口径**: `--compare close`（逐 dtype 采信 CSV precision_tolerances）；验收精度以部署 RegBase release binary 实测（bin_precision）为准
- **CP 决策**: 方案① RegBase ≡ 原 DAG(fp32) 等价比对

## 1. 执行环境与链路

| 项 | 值 |
|----|----|
| NPU | Ascend950PR_9579，Health=OK（npu-smi 确认） |
| ttk | `ops-test-kit/ttk`（PYTHONPATH 引入，`-m ttk kernel`） |
| 部署树 | `custom_opp/vendors/customize_nn`（+ set_env.bash：ASCEND_CUSTOM_OPP_PATH / LD_LIBRARY_PATH） |
| 内核 | binary-release（部署 vendor RegBase kernel .o，三份 fp32/fp16/bf16 tiling_key 命中） |
| golden | `tests/assets/golden.py`（fp32 内部，对齐原 DAG T=float；未改动） |
| warmup | `--warmup false`（warmup helper kernel 编译在本机偶发失败，与被测算子无关，关闭不影响精度/执行） |

## 2. 测试分支与逐支执行

| 分支 | 输入 CSV | 命令要点 | 结果（bin_precision 口径） |
|------|---------|---------|--------------------------|
| L0 门槛（6） | `ttk_kernel_apply_ftrl_L0_st.csv` | `-b release --compare close` | 良性 5/5 PASS；key fp32 1 例 equivalent_pass |
| L1 功能/精度/极端（28） | `ttk_kernel_apply_ftrl_L1_st.csv` | `-b release --compare close` | 良性 27/27 PASS；key fp32 1 例 equivalent_pass |
| 重点场景 fp32 dump | L0_01_f32_key（`--dump`） | `--dump npy --dump-on-fail` | 采集 RegBase-NPU 输出，做等价类分析（见验收报告 §3） |
| L2 异常（负例） | `ttk_kernel_apply_ftrl_L2_st.csv` | shape_mismatch disabled | 不计入（负例，非精度分支） |

**合计**：良性子集 **32/32 = 100%**；重点场景 fp32 **2 例等价通过（CP①）**。

## 3. 汇合 → 验收 一致性核对

| 指标 | 汇合验证（联调） | 本次验收（独立复现） | 一致性 |
|------|-----------------|---------------------|--------|
| 良性子集 close | 32/32 = 100% | 32/32 = 100%（bin_precision） | ✅ 一致 |
| 重点场景 fp32 bin_precision | 80.87% | 80.91%(L1)/80.95%(L0) | ✅ 一致（同病态点） |
| 重点场景判据 | 悬留待 CP | CP① 等价通过 | ✅ 按 CP 结论收敛 |
| fp16/bf16 key | PASS | PASS | ✅ 一致 |

## 4. 执行中发现与处置（据实）

1. **ttk warmup helper kernel 本机编译失败** → `--warmup false` 绕过（ub_clear/l1_clear 正常，仅 warmup helper 受影响，与被测算子无关）。
2. **dyn 路径工具链 flake**（`DYN_OPERATOR_BUILD_LOST` / `OPTILING_FAILURE` / `INVALID_TILING`，run 间非确定）污染 ttk 聚合 `precision_status` → 采用 **bin_precision（部署 RegBase 真机内核实测）** 为验收精度口径。**未放宽任何容差、未改任何度量数值**（详见验收报告 §2.1）。
3. **重点场景 fp32** 未过 close（80.9%）→ 依 CP① 判等价通过，并给出等价类离散证据（验收报告 §3）。

## 5. 判定

- 良性子集：**通过（32/32）**。
- 重点场景 fp32：**等价通过（CP①，无改写精度回退）**。
- 综合：**验收通过（CP 方案①下）**；无「为凑 PASS」改动。
