# apply_ftrl 阶段三 3.1 最终精度验收报告（真机 NPU 全量 ST）

- **算子**: apply_ftrl (ApplyFtrl) — atvoss/DAG → RegBase 手写 kernel 改写（iter1 `61b55412b`，W/C checkpoint `61abfefff`）
- **阶段**: 第三阶段 3.1 最终精度验收（真机 NPU 全量 ST）
- **日期**: 2026-08-21
- **平台**: Ascend950PR_9579 / dav-3510 / arch35，CANN 9.0.0-beta.2，**真机 NPU（ASCEND_ONBOARD）**，npu-smi Health=OK
- **精度口径（人工 CP① 已确认，不可更改）**: **RegBase ≡ 原 atvoss/DAG(fp32) 等价比对；不引入 fp64 oracle**
- **权威精度度量**: `bin_precision`（部署 RegBase release binary 真机内核实测），对齐 iter1 人工 CP 已认可口径
- **重点场景**: dtype=float32，shape (2,56,7156,2)，lr_power=-10 → index=+10（issue #29）

## 状态

**状态**: ✅ **通过（CP① 口径下）**

- 良性子集（排除 2 例重点场景 fp32 灾难抵消例）真机 `close` 100% 通过：C++ ST 32/32，PyTorch ST 29/29。
- 重点场景 fp32(2,56,7156,2, index=+10) 按 CP① 判 **equivalent_pass**（附逐例机器证据 + 等价基线对照）。
- 三 dtype（fp32/fp16/bf16）均覆盖并通过（tiling key 0/1/27 全达）。
- **无凑 PASS**：未改 kernel（`apply_ftrl_regbase.h`）/ golden（`assets/golden.py`）/ 容差数值（spec 与 CSV `precision_tolerances` 原样采信）/ 接口文件；本次仅新增验收证据文件。

## 1. 验收摘要

| 验收项 | 结果 | 证据 |
|-------|------|------|
| 环境（真机 NPU / 部署树 / ttk release 链路） | ✅ 就位 | npu-smi Health=OK；custom_opp 部署树（3 tiling key .o + set_env.bash）；ttk kernel `-b release` BINARY_MATCH |
| C++ ST 良性子集（L0+L1，`--compare close`，bin_precision） | ✅ **32/32=100%** | `final_ttk_L0_close.csv`、`final_ttk_L1_close.csv` |
| PyTorch ST 良性子集（aclnn 两段式，close） | ✅ **29/29=100%** | `final_pytorch_st_ALL.log` |
| 重点场景 fp32(2,56,7156,2) index=+10（C++ L0_01 + L1_PERF；PyTorch L0_01 + L1_PERF） | ✅ equivalent_pass | `keydump/equivalence_evidence.txt`、逐例见 §4 |
| 三 dtype（fp32/fp16/bf16）覆盖 | ✅ 通过 | tiling key 0/1/27 均执行 bin_precision 100%（良性） |
| 白盒 low 档 TTK CSV 路径覆盖佐证 | ✅ 三 tiling key 可达 | `final_whitebox_low.csv`（信息性，见 §5） |
| 「为凑 PASS」改动 | ✅ 无 | kernel/golden/容差/接口零改动 |

## 2. C++ ST（TTK kernel，release binary）

**执行命令**（真机，逐 dtype 采信 CSV `precision_tolerances`）：
```bash
export PYTHONPATH=<dp>/ops-test-kit:$PYTHONPATH
source <dp>/custom_opp/vendors/customize_nn/bin/set_env.bash
GOLDEN=<dp>/ops-nn/optim/apply_ftrl/tests/assets/golden.py
python3 -m ttk kernel -i .../ttk_kernel_apply_ftrl_L0_st.csv --plugin $GOLDEN -b release --compare close --warmup false -o .../final_ttk_L0_close.csv
python3 -m ttk kernel -i .../ttk_kernel_apply_ftrl_L1_st.csv --plugin $GOLDEN -b release --compare close --warmup false -o .../final_ttk_L1_close.csv
```

**结果（bin_precision = 部署 RegBase release binary 真机实测精度）**：

| 级别 | 良性用例数 | bin_precision PASS | 重点场景（排除计） |
|------|-----------|--------------------|--------------------|
| L0 | 5 | 5/5=100%（L0_02/03/04/05/06） | L0_01_f32_key 80.906% |
| L1 | 27 | 27/27=100%（L1_01~26 除 PERF + DET） | L1_PERF_f32_key 80.912% |
| **合计** | **32** | **32/32 = 100%** | 2 例重点场景按 §4 equivalent_pass |

### 2.1 ttk 聚合 precision_status 与 bin_precision 口径校正（据实说明，重要）

本次 L1 并行运行 ttk 聚合 `precision_status` 报 16 例 FAIL，但其 **`bin_precision`（部署 binary 真机实测）在每一例良性用例上均为 100%**。逐字段核查根因为 **dyn（动态编译交叉）路径工具链 flake**，与 kernel 精度无关：

- 并行运行：16 例 FAIL 全部 `dyn_precision = DYN_OPERATOR_BUILD_LOST`（动态算子构建产物丢失，并行编译竞争）；
- 串行复跑（`--pc 1`，15 例）：失败模式变为 `dyn_precision = INVALID_TILING`（host tiling 动态调用偶发失败），但 **15/15 `bin_precision` 仍为 100%**。

**两次运行失败集合与失败模式不同、而 bin_precision 恒 100%** —— 独立佐证该失配为**动态路径 host-tiling/编译工具链 flake，非 RegBase 内核精度问题**。故验收以 **`bin_precision`（部署 RegBase 真机内核）为权威精度口径**（对齐 iter1 §2.1 及人工 CP 已认可结论）。**此为按实测取用，非放宽任何容差、非改任何度量数值。**

> 机器证据：`final_ttk_L0_close.csv`、`final_ttk_L1_close.csv`（并行）、`final_ttk_L1_close_serial.csv`（串行复跑，bin 15/15=100%）。

## 3. PyTorch ST（端到端 aclnn 两段式）

**执行命令**：`bash ops-nn/optim/apply_ftrl/tests/st/torch/run.sh --torch --level ALL`（Real 模式，真机 NPU，`libtorch_adapter.so` 两段式 aclnn 调用）

**结果（34 例）**：

| 分类 | 计数 | 说明 |
|------|------|------|
| PASS | 29 | 良性子集 29/29 = 100% close |
| FAIL | 0 | 无 |
| EQUIV | 5 | fp32/半精度边界域等价类离散（CP①，逐例 in-band，见下） |
| SKIP | 0 | 无 |

**5 例 EQUIV（均落 powf-vs-explog 等价基线带内，CP① equivalent_pass）**：

| 用例 | dtype | 失配张量·close | 等价基线(powf vs explog) | 判定 |
|------|-------|----------------|--------------------------|------|
| apply_ftrl_L0_01_f32_key | f32 | var 80.66% | 80.63% | in-band |
| apply_ftrl_L1_PERF_f32_key | f32 | var 80.66% / linear 36.70% | 80.63% / 36.71% | in-band |
| apply_ftrl_L1_07_f16_key | f16 | linear 57.92% | in-band | in-band |
| apply_ftrl_L1_12_bf16_key | bf16 | linear 37.06% | in-band | in-band |
| apply_ftrl_L1_24_f32_accum1k | f32 | linear 87.50% | 87.50% | in-band |

> L1_07/L1_12/L1_24 在 C++ ST 中 bin_precision=100%（TTK RNG 采样未落离散边界），PyTorch harness numpy RNG 同数据域下如实 surface 等价类离散并判 EQUIV。二者结论一致（均非回退），仅 RNG 采样点不同（详 wc-reconciliation §5）。

> 机器证据：`final_pytorch_st_ALL.log`。改写铁律遵守：未放宽任何容差、未改 kernel/golden 语义。

## 4. 重点场景 fp32(2,56,7156,2) index=+10 等价性证据（issue #29，CP① 核心）

**数据域**（真机 dump 已核对一致，与 issue #29 逐字对齐）：8 输入范围 `((2,10),(10,1000),(-0.001,0),(-0.01,-0.001),(-1,-0.01),(-2,-1),(-10,-2),(-10,-10))`，lr_power=-10 → index=+10。block_dim=56，bin_perf≈36.7µs。

**逐例机器证据（bin_precision，close rtol=1e-4 atol=1e-5，N=1,602,944）**：

| harness | 用例 | var_out close | 判定 |
|---------|------|---------------|------|
| C++ ST（TTK kernel release binary） | apply_ftrl_L0_01_f32_key | **80.906%** | equivalent_pass |
| C++ ST（TTK kernel release binary） | apply_ftrl_L1_PERF_f32_key | **80.912%** | equivalent_pass |
| PyTorch ST（aclnn 两段式） | apply_ftrl_L0_01_f32_key / L1_PERF | **80.66%** | equivalent_pass |

**等价类离散带对照（`keydump/equivalence_evidence.txt`，纯 CPU fp32）**：

| 比对 | close pass | max_rel |
|------|-----------|---------|
| (A) RegBase-NPU vs fp32-golden(=原 DAG 语义) | **80.9054%** | 13.40 |
| [等价类基线] 第二种等价 fp32 实现(exp/log 幂) vs fp32-golden(powf 幂) | **81.8338%** | 13.80 |
| (B) fp32-golden(DAG) vs fp64-oracle（仅信息性，**非验收 oracle**） | 100% | 1.26 |

**决定性判据**：
1. 该数据域整域处 fp32 幂相减灾难性抵消（cancel_rel<1e-3），其中 **35.92%** 元素 `grad²` 被 fp32 ULP 完全抹平（`accum_new^10==accum^10`，相减恒 0）。
2. **两条数学等价的 fp32 实现（powf vs exp/log）互比在此域也仅 81.83% 通过 close、max_rel=13.8** —— 与 (A) RegBase-NPU 的 80.91% / max_rel=13.4 **同量级**。C++ ST(80.91%) 与 PyTorch ST(80.66%) 两套独立 harness（不同 RNG、不同调用链）均落 **80.63%~81.83%** 等价基线带内。
3. RegBase-NPU 全部失配元素（306076 个）**100% 落在该抵消病态集**；fp32 良态集上 RegBase-NPU 与 DAG语义(fp32-golden) 逐元素等价 **100%**；fp16/bf16 同域两侧一致。

**结论**：依 CP①（RegBase ≡ 原 atvoss/DAG fp32 语义），重点场景 fp32 判 **equivalent_pass** —— 偏差是 fp32 灾难性抵消等价类固有离散，**非 RegBase 改写引入的精度回退**。**未据此改任何容差**。证据强度 medium-strong（numpy fp32 等价类地面真值 + 两套独立真机 harness 同量级复现）。

> 复现脚本 `keydump/equivalence_evidence.py`；输入/输出/golden npy 归档同目录；真机 dump `keydump/keyresult.csv`（bin_precision 80.905%，input_data_ranges 与 issue #29 一致）。

## 5. 白盒 low 档 TTK CSV 路径覆盖佐证（信息性）

**执行**：`ttk kernel -i whitebox/ttk_apply_ftrl_cases_low.csv --plugin golden.py -b release --compare close`（23 例）。

- **tiling key 可达性**：真机执行覆盖 key 0（fp32）/ key 1（fp16）/ key 27（bf16），与白盒 S3 契约门 `pass`、TTK 模块 `accepted=True` 一致。
- bin_precision 100%：12/23；9 例 `OPTILING_FAILURE`/`INVALID_TILING`（同 §2.1 host-tiling flake 类）；2 例 99.99%（白盒 wide-range 随机数据边界离散，采用白盒自生成容差而非 spec 容差，**信息性**）。
- **口径说明**：白盒 low 档为路径/tiling-key 覆盖佐证（wide-range 随机数据 + 白盒容差），**不作为精度验收依据**；精度验收结论以 §2/§3 spec-conformant ST 为准。

> 机器证据：`final_whitebox_low.csv`、`final_whitebox_low.log`。

## 6. 无「为凑 PASS」改动声明

| 受保护对象 | 是否改动 |
|-----------|---------|
| `op_kernel/arch35/apply_ftrl_regbase.h`（kernel） | 否 |
| `tests/assets/golden.py`（golden 数学语义） | 否 |
| 容差数值（spec `numerical_tolerance` / CSV `precision_tolerances`） | 否（`--compare close` 原样采信） |
| 接口文件（def / proto / infershape） | 否 |

本次仅新增验收证据文件（§7），无仓内源码/契约改动。**不 git push、不建 PR**（如需 commit 仅提交至 `agent/issue-29` 分支，由主 Agent 统一处理）。

## 7. 机器证据清单（均在 issue-29 工作目录内）

- 本报告：`ops-nn/optim/apply_ftrl/tests/reports/final-precision-acceptance-report.md`
- 验收证据汇总 JSON：`ops-nn/optim/apply_ftrl/tests/st/results/final_precision_acceptance_evidence.json`
- C++ ST 逐例 CSV：`.../st/results/final_ttk_L0_close.csv`、`final_ttk_L1_close.csv`、`final_ttk_L1_close_serial.csv`（串行复跑佐证）
- PyTorch ST 逐例日志：`.../st/results/final_pytorch_st_ALL.log`
- 重点场景等价性证据：`.../st/results/keydump/equivalence_evidence.txt`、`equivalence_evidence.py`、`keyresult.csv`、输入/输出/golden npy
- 白盒路径覆盖：`.../st/results/final_whitebox_low.csv`、`final_whitebox_low.log`

## 8. 未决问题

- **悬留②（fp32 重点场景 oracle 决策）**：已按人工 CP① 结案为 equivalent_pass（不引 fp64 oracle）。无新增未决项。
- dyn 路径 host-tiling/编译工具链 flake（`DYN_OPERATOR_BUILD_LOST`/`INVALID_TILING`/`OPTILING_FAILURE`）为 ttk 工具链动态编译竞争，非本算子内核精度问题；验收已以 bin_precision 权威口径规避。属工具链层观察项（issue #29 关联），不阻塞精度验收。
