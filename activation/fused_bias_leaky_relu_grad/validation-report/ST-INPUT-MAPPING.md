# FusedBiasLeakyReluGrad 已有 ST 用例评审输入映射

- 任务：只评审已有 ST 用例的覆盖度与质量（`st-review`），不生成/修改用例、不编包、不上板。
- 创建时间：2026-10-23
- 算子资料目录：`/mnt/workspace/gitCode/cann/operator-materials/FusedBiasLeakyReluGrad/`
- ST 用例目录：`/mnt/workspace/gitCode/cann/st-cases/FusedBiasLeakyReluGrad/`
- 用户确认：接入方式 OpenCode＋Cannbot，看板上传关闭；
  WB=ACLNN/L1、kernel_100=Kernel/L1；`previous-hardening-20261020/` 派生用例不纳入本次评审。
- 模型：`cannbot/deepseek-v4-pro`（用户确认）。启动历史：
  1. `...-183939` 用 `cannbot/deepseek-v4-pro` 失败：`Model not found`，提示仅有 deepseek-r1/deepseek-v3/qwen-*；
     根因是 `~/.cannbot/session.json` 过期，入口插件回退到 `cannbot-auth.js` 内置的陈旧静态模型表。
  2. `...-184922` 用 `cannbot/qwen-max` 失败：`Model not found: cannbot/qwen-max. Did you mean: qwen3.8-max?`；
     会话刷新后实时目录为 deepseek-v4-pro/deepseek-v4-flash/deepseek-v4.1-flash/qwen3.8-max/qwen3.8-flash/glm-5.3/glm-5.3-flash。
  3. 本工作区改用实时目录中的 `cannbot/deepseek-v4-pro`，前两个工作区保留为历史证据。

## 一、导入的原始用例套件

| 源文件（绝对路径） | 行数 | 接口判定依据 | 等级判定依据 | 绑定 |
| --- | --- | --- | --- | --- |
| `/mnt/workspace/gitCode/cann/st-cases/FusedBiasLeakyReluGrad/artifacts/aclnnFusedBiasLeakyReluGrad_l1_functional.csv` | 506 | `api_name=aclnnFusedBiasLeakyReluGrad`，`tensor_view_shapes/tensor_dtypes/output_tensor_indexes` 列布局 | `testcase_name` 全部为 `_L1_NNN`，与 `TEST.md` §5.1 L1 文件名一致 | aclnn / L1 |
| `/mnt/workspace/gitCode/cann/st-cases/FusedBiasLeakyReluGrad/artifacts/aclnnFusedBiasLeakyReluGrad_whitebox.csv` | 100 | 同上（`api_name`，3 tensor 视图 + `output_tensor_indexes=(2,)`） | 套件自身未标注等级；`新golden测试报告/精度报告（三方）/new-precision-report.md` 记录“精度级别: L1、100 个用例全部通过 L1 精度标准”，用例 ID `WB_001–WB_108` 与该报告一致 | aclnn / L1 |
| `/mnt/workspace/gitCode/cann/st-cases/FusedBiasLeakyReluGrad/artifacts/fused_bias_leaky_relu_grad_kernel_100.csv` | 100 | `op_name=fused_bias_leaky_relu_grad`，Kernel 列布局（`input_shapes/input_dtypes/input_formats/is_enabled/remark`） | 套件自身未标注等级；`新golden测试报告/new_golden_data/TTK_TEST_REPORT.md` 记录 100 条 TTK Kernel 模式（GEIR 通路）功能用例、100% 通过 | kernel / L1 |

合并后 ACLNN/L1 共 606 行，两组 `testcase_name` 无交集（`_L1_` 与 `_WB_` 前缀互斥），不触发同接口同级别重复 ID GAP。

## 二、排除与去重

| 文件 | 处理 | 原因 |
| --- | --- | --- |
| `artifacts/精度报告-三方/aclnnFusedBiasLeakyReluGrad_whitebox.csv` | 不导入 | 与 `artifacts/aclnnFusedBiasLeakyReluGrad_whitebox.csv` 用例 ID 与字节一致，为跨目录重复副本；若同时导入会触发同接口同级别重复 ID GAP 并叠加计数 |
| `previous-hardening-20261020/input_kernel.csv`（20 条正向）、`negative_kernel.csv`（4 条预期拒绝）、`cases.json`、`binding.json` | 不导入 | 上一轮加固派生件，非交付原始 ST；用户确认本次只评审交付套件 |
| `operator-materials/.../测试用例/*.csv`、`新golden测试报告/new_golden_data/fused_bias_leaky_relu_grad_kernel_100.csv`、`精度报告（两方）/ttk-output.csv` | 不导入 | 资料目录内的同源副本与执行结果表（`ttk-output.csv` 为结果 CSV，非原始用例） |
| GEIR companion | 未提供 | 资料中仅有 `examples` 源码样例，无 GEIR 原始用例套件；GEIR 通路按未导入缺口评审 |

## 三、设计与规格资料（`st_review.materials`）

`TEST.md`（测试设计，含 L0/L1/L2 套件规划与覆盖矩阵）、`spec.yaml`、`REQUIREMENTS copy.md`、`DESIGN copy.md`、
`Golden/cpu_golden.py`、`Golden/gpu_golden.py`、`需求分析/req_analysis.md`、
`interface/torchair_ge_FusedBiasLeakyReluGrad_snippet.txt`、`materials-manifest.md`。

## 四、已知待评审缺口线索（不作为预置结论）

1. `TEST.md` §5.1 规划 ACLNN L0（22 条，`..._l0_functional.csv`）与 L2（20 条，`..._l2_exception.csv`），ST 目录中未见对应文件；实际 L1 交付 506 条 vs 规划 500 条。
2. `materials-manifest.md` 记录上一轮 aclnn 通路为 `NO_VERIFIED_PUBLIC_API_AND_CASE_MAPPING`，本轮 ACLNN 用例通路有效性需结合实际资料判定；不得改用近名算子。
3. 已登记风险线索：`spec.yaml` dtype_set 含 FP16/BF16/FP32/FP64 而 OpDef 仅注册 FP16/FP32；`cpu_golden.py` 无条件 FP32 中间升精度。
4. WB 套件 100 条属性固定为 `negativeSlope=0.2, scale=1.414213562373`；kernel_100 以 `scale` 变化为主，属性覆盖分布是否满足设计矩阵由评审给出证据。
