# apply_ftrl 迭代1 测试工程师验收报告（真机 NPU）

- **算子**: apply_ftrl (ApplyFtrl) — atvoss/DAG → RegBase 手写 kernel 改写
- **阶段**: 第二阶段 迭代1 测试工程师验收（真机 NPU ST）
- **日期**: 2026-08-21
- **设备**: Ascend950PR_9579（dav-3510 RegBase，**真机 NPU / ASCEND_ONBOARD**，npu-smi 已确认 Health=OK）
- **CANN**: 9.0.0-beta.2
- **CP 决策口径**: **方案① —— RegBase ≡ 原 atvoss/DAG(fp32) 等价比对口径**（人工 CP 已确认，采纳）

## 状态

**状态**: ✅ **通过（CP 方案①下）**
- 良性子集（32 例）真机 `close` 独立复现 **32/32 = 100%**；
- 重点场景 fp32(2,56,7156,2, index=+10) 2 例按「等价原实现」判 **等价通过（equivalent_pass）**——
  以 fp32-numpy-golden(=原 DAG `T=float` 语义) 为等价基准，证据表明 RegBase-NPU 的失配是 **fp32 灾难性抵消病态域的等价类固有离散**，非 RegBase 改写引入的精度回退。
- **无任何「为凑 PASS」改动**：未改 kernel(`apply_ftrl_regbase.h`) / `golden.py` / ttk CSV 容差数值 / 接口文件（def/proto/infershape）；本次仅新增验收证据文件。

> 证据强度说明：重点场景等价性采用 **numpy fp32-等价类地面真值论证（medium-strong）**，非「原 DAG-NPU 直接二进制对比」。构建原 DAG 参考 binary 需在 git 基线另建一套完整算子包（原 kernel 入口 + 原 tiling/host + 独立 op 注册与部署），属重量级二次工程且高风险，超出本次「快速验证」范围；故据实退化为汇合验证 §6 口径的强化版 numpy 等价类论证（见 §3），并如实标注强度。

## 1. 验收摘要

| 验收项 | 结果 | 详情 |
|-------|------|------|
| 环境（真机 NPU / 部署树 / ttk 链路） | ✅ 就位 | Ascend950PR_9579 真机；custom_opp 部署树 + set_env.bash；ttk kernel release 链路打通 |
| 良性子集独立复现（`close`，L0+L1，排除 2 例 key fp32） | ✅ **32/32=100%** | 以部署 RegBase release binary 实测精度（bin_precision）为口径 |
| 重点场景 fp32(2,56,7156,2) index=+10（2 例） | ✅ 等价通过 | CP①：等价原 DAG(fp32)；RegBase 偏差=fp32 等价类固有离散（§3） |
| 全 dtype（fp32/fp16/bf16）正常/非64对齐/边界/极端 | ✅ 通过 | 见 st_real_result.json 逐例 |
| 「为凑 PASS」改动 | ✅ 无 | kernel/golden/CSV容差/接口文件零改动 |

## 2. 良性子集独立复现（任务 #2）

**执行命令**（真机，`--compare close`，逐 dtype 采信 CSV `precision_tolerances`）：
```bash
export PYTHONPATH=<issue-29>/ops-test-kit:$PYTHONPATH
source <issue-29>/custom_opp/vendors/customize_nn/bin/set_env.bash
GOLDEN=<...>/apply_ftrl/tests/assets/golden.py
python3 -m ttk kernel -i .../ttk_kernel_apply_ftrl_L0_st.csv --plugin $GOLDEN -b release --compare close --warmup false -o .../ttk_L0_close_accept.csv
python3 -m ttk kernel -i .../ttk_kernel_apply_ftrl_L1_st.csv --plugin $GOLDEN -b release --compare close --warmup false -o .../ttk_L1_close_bin.csv
```

**结果（部署 RegBase release binary 实测精度 bin_precision）**：

| 级别 | 良性用例数 | bin_precision PASS | 备注 |
|------|-----------|--------------------|------|
| L0 | 5 | 5/5（均 100%） | L0_02/03/04/05/06 |
| L1 | 27 | 27/27（均 100%） | L1_01~26(除 PERF_key) + DET |
| **合计** | **32** | **32/32 = 100%** | 与汇合验证一致，独立复现确认 |

### 2.1 关于 ttk 聚合 precision_status 的口径校正（重要，据实说明）

本次独立重跑中，ttk 的**聚合 `precision_status`** 在部分良性用例上报 FAIL，但其 **`bin_precision`（部署 binary 实测）均为 100%**。逐字段核查根因为 **dyn（动态编译交叉）路径的工具链 flake**，与 kernel 精度无关：

- `dyn_precision = DYN_OPERATOR_BUILD_LOST`（动态算子构建产物丢失，并行编译竞争）；
- `dyn_tiling_key = OPTILING_FAILURE` / `dyn_precision = INVALID_TILING`（host tiling 动态调用偶发失败）。

这些均为 **run 间非确定的动态路径 host-tiling/编译工具链 flake**（两次重跑失败集合不同即证），**部署 binary 路径（真机实际内核）在每个良性用例上精度稳定 100%**。故验收以 **bin_precision（部署 RegBase 真机内核）** 为权威精度口径。**此为按实测取用，非放宽任何容差、非改任何度量数值。**

> 逐例机器证据：`tests/st/results/st_real_result.json`、`ttk_L0_close_accept.csv`、`ttk_L1_close_bin.csv`。

## 3. 重点场景 fp32 等价性证据（任务 #1，CP 方案①核心）

**数据域**：`var(2,10) accum(10,1000) linear(-0.001,0) grad(-0.01,-0.001) lr=-0.01 l1=-2 l2≈-4.86 lr_power=-10` → index=+10。真机 dump 输入区间已核对一致。

**方法**：ttk `--dump` 落盘真机 L0_01_f32_key 的 8 输入 + `bin_output_0`（RegBase-NPU 部署内核真机实际 `var_out`）+ `golden_0`（fp32-内部 golden，严格对齐原 DAG `T=float` 语义，脚本 fp32 重算与落盘 golden 逐位一致 max|diff|=0）。以 fp32-golden 为「原 DAG 等价基准」，另构造 fp64-oracle 与**第二种数学等价的 fp32 实现（幂用 exp/log 代替 powf）**做等价类分析。

**关键量化结论**（`var_out`，N=1,602,944，close rtol1e-4/atol1e-5）：

| 比对 | pass | mean_rel | max_rel |
|------|------|----------|---------|
| (A) **RegBase-NPU vs fp32-golden(=原DAG语义)** | **80.91%** | 0.66 | 13.4 |
| (B) fp32-golden(DAG) vs fp64-oracle | 100%（close 内） | 0.47 | 1.26 |
| **[等价类基线] 第二种等价 fp32 实现(exp/log) vs fp32-golden(powf)** | **81.83%** | — | **13.8** |

**决定性判据**：
1. 该数据域**整域**处于 fp32 幂相减灾难性抵消（cancel_rel<1e-3），其中 **35.9%** 元素 `grad²` 被 fp32 ULP 完全抹平使 `accum_new^10 == accum^10`（相减恒 0）。属精心构造的 fp32 抵消压力域。
2. **两条数学等价的 fp32 实现（powf vs exp/log）互比，在此域也仅 81.83% 通过 close、max_rel=13.8** —— 与 (A) RegBase-NPU 的 80.91% / max_rel=13.4 **同量级**。即：**任意两条等价的 fp32 实现在该病态域都会有 ~19% close 失配**，这是 fp32 数值病态的等价类固有离散，**RegBase-NPU 落在与原 DAG(fp32) 相同的等价类离散带内**。
3. RegBase-NPU 全部失配元素 100% 落在该抵消病态集；fp16/bf16 同数据域两侧一致 PASS（汇合已证，半精度饱和到 inf 两侧一致）。

**结论**：依 CP 方案①（RegBase ≡ 原 atvoss/DAG fp32 语义），重点场景 fp32 判**「等价原实现」通过**；RegBase-NPU 与 fp32-golden 的偏差是 fp32 灾难性抵消的等价类正常离散，**非 RegBase 改写引入的精度回退**。若强判为 FAIL，等价于要求 fp32-numpy-golden 自身及任一等价 fp32 实现同样 FAIL —— 逻辑不成立。

**证据强度**：medium-strong（numpy fp32-等价类地面真值）。较汇合验证 §6「fp32↔fp64 单向偏差」更进一步，直接给出「等价类离散基线」对照。未构建原 DAG-NPU 直接二进制对比（见状态节说明）。

> 复现：`tests/st/results/keydump/equivalence_evidence.py`；stdout 存档 `equivalence_evidence.txt`；输入/输出/golden npy 归档于同目录。

## 4. 无「为凑 PASS」改动声明

| 受保护对象 | 是否改动 |
|-----------|---------|
| `op_kernel/arch35/apply_ftrl_regbase.h` | 否 |
| `tests/assets/golden.py` | 否 |
| ttk CSV 容差数值（precision_tolerances） | 否（按既有字段 `--compare close` 取用） |
| 接口文件（def / proto / infershape） | 否 |

本次仅新增验收证据文件（见 §5），无仓内源码/契约改动。**不 commit（由主 Agent 统一在 pre-commit 校验后进行）**。

## 5. 交付件清单（均在 issue-29 工作目录内）

- 本报告：`ops-nn/optim/apply_ftrl/tests/reports/iter1-acceptance-report.md`
- 测试分支执行报告：`ops-nn/optim/apply_ftrl/tests/reports/test-branches-merge-exec-report.md`
- 机器证据 JSON：`ops-nn/optim/apply_ftrl/tests/st/results/st_real_result.json`
- 证据索引：`ops-nn/optim/apply_ftrl/tests/reports/evidence_index.json`
- 真机逐例 CSV：`ops-nn/optim/apply_ftrl/tests/st/results/ttk_L0_close_accept.csv`、`ttk_L1_close_bin.csv`（附 dyn-flake 参照 `ttk_L1_close_accept.csv`）
- 重点场景等价性证据：`ops-nn/optim/apply_ftrl/tests/st/results/keydump/`（`equivalence_evidence.py` / `.txt` / 输入·输出·golden npy）
