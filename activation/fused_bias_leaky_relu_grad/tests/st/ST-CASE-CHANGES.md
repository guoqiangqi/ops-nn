# FusedBiasLeakyReluGrad ST 用例修改说明

- 修改时间：2026-10-24
- 依据：`../../validation-report/final-report.md`（已有 ST 用例评审，评审完成度 COMPLETE，设计覆盖 PARTIAL，22 项 P2 发现）
- 输入原件：`/mnt/workspace/gitCode/cann/st-cases/FusedBiasLeakyReluGrad/artifacts/`（副本见 `../../validation-report/originals/`）
- 生成与自检：`tools/generate_st_fixes.py`、`tools/check_st_fixes.py`（脚本内路径为生成环境路径）
- 边界：本次只修改 ST 用例，未改动算子源码、Golden 与接口定义。

## 一、套件清单

| 文件 | 行数 | 来源 | TTK 校验 |
| --- | ---: | --- | --- |
| `aclnnFusedBiasLeakyReluGrad_l0_functional.csv` | 27 | 新增（TEST.md §5.1 规划 L0 22 条，实际按边界与分支补齐 27 条） | `ttk list` 27 条解析通过；`ttk aclnn --validate` 27/27 OP_API_NOT_FOUND |
| `aclnnFusedBiasLeakyReluGrad_l1_functional.csv` | 518 | 原 506 条逐行保留 + 新增 12 条 FIX；606 行容差列补齐 | `ttk list` 518 条解析通过；`ttk aclnn --validate` 518/518 OP_API_NOT_FOUND |
| `aclnnFusedBiasLeakyReluGrad_whitebox.csv` | 100 | 原 100 条逐行保留，仅补容差列 | `ttk list` 100 条解析通过；`ttk aclnn --validate` 100/100 OP_API_NOT_FOUND |
| `aclnnFusedBiasLeakyReluGrad_l2_exception.csv` | 12 | 新增（编号 011/012 保留未生成，见第四节） | `ttk list` 12 条解析通过；`ttk aclnn --validate` 12/12 OP_API_NOT_FOUND |
| `fused_bias_leaky_relu_grad_kernel_l0.csv` | 26 | 新增门槛/边界套件 | `ttk kernel --validate` 26/26 VALID |
| `fused_bias_leaky_relu_grad_kernel_l1.csv` | 143 | 原 100 条逐行保留 + 新增 43 条 | `ttk kernel --validate` 143/143 VALID |
| `fused_bias_leaky_relu_grad_kernel_l2_exception.csv` | 12 | 新增异常拒绝套件 | `ttk kernel --validate` 12/12 VALID |

原始用例的 `testcase_name`、shape、dtype、range、attributes 等字段逐行未改，仅 `precision_tolerances`/`absolute_precision` 由空补齐（fp16 `((0.001, 0.001),)`、fp32 `((1e-05, 1e-05),)`、`1e-08`），与 `spec.yaml numerical_tolerance.per_dtype` 和 kernel 套件既有写法一致。`tools/check_st_fixes.py` 校验原件保留、用例名唯一、正向用例输出等于 numpy 广播结果且 dtype 一致，结果 0 问题。

TTK 命令与逐用例回执见 `../../validation-report/ttk-validate/`（`--plat=Ascend950PR_9579`）。

## 二、按评审发现的修改对应

| 评审发现 | 修改 |
| --- | --- |
| LEVEL.L0 / LEVEL.L2 DEFECT、fmt-exc-001/002、structure:FBLRG-ST-1（异常整段缺失） | 新增 aclnn L0 27 条、aclnn L2 12 条、kernel L0 26 条、kernel L2 12 条，覆盖非法广播、rank>8、dtype 不一致、非 ND format、属性越界、输出 shape/dtype 冲突 |
| values-oracle:F3（aclnn 606 行容差列为空） | aclnn L1 与 whitebox 全部 606 行补齐逐例容差 |
| values-oracle:F1（kernel 仅跨零随机范围） | kernel 新增全正/全负/精确零/-0.0/NaN/±Inf/fp16 65504/最小正规/次正规/fp32 极值共 13 条，L0 另加 5 条极端边界 |
| values-oracle:F2（缺 -0.0）、F4（缺次正规） | aclnn 新增 FIX_001/002（-0.0）与 FIX_003/004/005（次正规），kernel 新增 val_003/004/006/008 与 l0_009/023/024 |
| shape-layout:FBLRG-SL-001/002、impl:F1/F2/F3/F4（kernel 无广播、无大 shape、多核与尾块分支未触达） | kernel 新增 bcast 12 条（含 size=1 轴、ndim 不同、0D 标量、大 shape 广播）、rank 6/7/8 3 条、含 0 维 3 条、big 8 条（4096×4096、4097×4095 余数、8192×8192、8388608 元素 1D 等） |
| structure:FBLRG-ST-2/4、PARAM.OPTIONAL_PRESENT、ATTR_DEFAULT（无省略默认属性用例） | aclnn FIX_008 与 kernel l0_013、attr_003 声明 `attributes` 为空走默认值 |
| structure:FBLRG-ST-3、PARAM.SCALAR_BOUNDS（属性未触及声明域边界） | aclnn FIX_006/007 与 kernel attr_001/002 声明 ±1e38 域内边界；L2 声明 ±1e39 与 inf/nan 域外 |
| dtype:F1/F2（bfloat16、float64 资料冲突） | 不做判定性修复：kernel l2_002/003 与 aclnn L2_005/006 以“能力探测”记录，remark 标明 spec.yaml 与 REQUIREMENTS §4.3/OpDef 冲突，需资料侧裁决 |

## 三、接口与平台口径（补充说明）

- **aclnn 用例有设计依据**：REQUIREMENTS §1 需求背景写明「缺少 AscendC kernel、aclnn API、op-plugin 等交付件，需迁移至 AscendC 实现并补齐交付件」，§3 调用方式表勾选「ACLNN 调用」，§5「ACLNN API 接口定义」给出 `aclnnFusedBiasLeakyReluGradGetWorkspaceSize`／`aclnnFusedBiasLeakyReluGrad` 完整签名；TEST.md §1.2 同签名，§5.1 规划的 L0／L1／L2 三份文件名即 `aclnnFusedBiasLeakyReluGrad_l*.csv`。本次补齐 aclnn L0／L2 属按设计落地，非自造接口。
- **实现侧缺 API，是算子交付缺口**：ops-nn 该算子目录只有 `op_graph`／`op_host`／`op_kernel`／`examples`，无 `op_api`；本机 CANN 9.2.0 仅存在 ES 接口 `EsFusedBiasLeakyReluGrad`（`aarch64-linux/include/es/es_nn/es_FusedBiasLeakyReluGrad_c.h`），全仓检索无 `aclnnFusedBiasLeakyReluGrad` 声明。657 条 aclnn 用例全部 `OP_API_NOT_FOUND`，需算子侧补 aclnn API 后才能执行；在此之前 aclnn 通路只能记为不可执行缺口，不得当作已覆盖或已验收。
- **910B 不在支持范围**：`spec.yaml` `platform_constraints.supported_chips=[Ascend950PR, Ascend950DT]`；ops-nn 算子 README 产品支持表仅「Ascend 950PR&950DT系列产品 √」；`fused_bias_leaky_relu_grad_def.cpp` 的 `AICore().AddConfig` 为 `ascend950`（上游提交 `190b40c5` 追加 `ascend350`）。canndev 旧 TBE 该算子的 `binary_config` 只有 `ascend910` 与 `ascend310p` 两档，**没有 `ascend910b`**；本机 CANN 的 `ascend910b` kernel 目录与 `op_info_cfg` 中也检索不到该算子。结论：910B 不支持，用例不应在 910B 上执行，也不得据 910B 上的失败判定算子缺陷。
- **Golden 侧发现与三方配置（2026-11-02 更新）**：`cpu_golden.py` 公式/升精度顺序与内核一致（fp16 实测 0 偏差），但存在 fp64 被强制降回 FP32、`__golden__` 只注册 kernel 未注册 aclnn、bf16 分支零用例验证三项问题；竞品实现不替换 golden 而是补到 `third_party` 槽——新增 `tests/assets/thirdparty_golden/fused_bias_leaky_relu_grad_spec.py`（仅 kernel 一个键，不配 aclnn），TTK spec 加载器已验证可加载；三方执行仍受限于本机无 NPU/无 `remote.endpoints`，且 TTK 升到 `ea32d02` 后 fused kernel 用例 `--validate` 变为 `SOC_NOT_SUPPORT`（环境回归待确认）。详见 `../../validation-report/GOLDEN-REVIEW-SUPPLEMENT-20261031.md`。
- **平台筛选方式**：存量与新增行的 `soc_series` 列均为空（沿用交付件写法），当前依赖执行时 `--plat=Ascend950PR_9579` 约束。若需在 CSV 内显式钉住 950PR/950DT，需连同存量 606 行一并处理，属套件级一致性改动，本轮未做。

## 四、未修改即保留的缺口

- GEIR 伴随件与 -1/[-2] 动态 shape（geir:F-GEIR-DYN_SHAPE-GAP、F-GEIR-CAST_CHAIN-GAP、shape-layout:SL-003/004）：资料无 GEIR 用例与动态 shape 语义声明，本次不生成 companion。
- int32 / 4G 元素 / 4GiB 字节容量边界与多核阈值（coreNum、ubSize）：arch35 平台参数未在冻结资料中给出，无法构造阈值两侧用例。
- aclnn 公共 API 缺口（657 条用例 `OP_API_NOT_FOUND`）与设计依据、平台范围（950PR/950DT，910B 不支持）统一见第三节，不在此重复。

## 五、TTK 表达限制（已按实际报错调整）

- 缺少必选输入（null_input）无法在 TTK CSV 声明：首版 `fblrg_l2_007` 仅声明 1 个输入时 `ttk kernel --validate` 返回 `INPUT_COUNT_MISMATCH`（摘要见 `../../validation-report/ttk-validate/ttk_validate_summary.txt`，完整日志见 `validation-report/README.md` 标注的工作区路径）。该行改为“输出 shape 与广播结果冲突”用例，null_input 需由 Host/接口层验证。
- aclnn `attributes` 列按严格 JSON 解析：`Infinity`/`NaN` 触发 `ValueError: Invalid value ... for dict`，故 aclnn L2 编号 011/012 保留不生成，属性特殊值由 kernel 通路 `fblrg_l2_010/011` 覆盖。

## 六、验证范围声明

已完成：CSV 字段解析、用例名唯一性、广播与 dtype 关系自检、Kernel 通路 `ttk kernel --validate`（181/181 VALID）。

未完成：本机无 NPU（`ttk info` 报 `libdrvdsmi_host.so` 缺失），全部用例**未上板执行**；ACLNN 通路未通过 `ttk aclnn` 校验；L2 拒绝行为、精度结果与实现路径覆盖均未验证。上板后需按 Kernel L0/L1/L2、ACLNN L0/L1/L2 分别记录执行与精度证据。
