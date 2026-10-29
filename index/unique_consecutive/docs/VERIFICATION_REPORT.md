# UniqueConsecutive 通路补齐 — 验证报告

- 日期：2026-10-29；分支：ops-nn `agent/issue-177`
- 环境：Ascend950PR×1（npu-smi 25.7.rc1.10）、CANN 9.2.0-beta.1、torch 2.7.1+cpu、torch_npu 2.7.1.post6、numpy 1.26.4、ops-test-kit Rev 202675b；**无 CUDA GPU**
- 证据目录：`docs/verification/`（V1–V9 各 .log + .py 复现脚本）

## 1. GOLDEN 编号映射（报告原编号 → 处置 → 文件 → 证据）

| 原编号 | 本次处置 | 代码/文件 | 验证证据 |
|--------|---------|----------|---------|
| GOLDEN.01/1 | Kernel 补显式 `__spec__`（`unique_consecutive` key，GEIR 共用）；ACLNN/E2E 建立真实映射（真实 dim/inverse/counts 计算，非占位套用）；counts 实际进入比较 | `tests/assets/golden.py`：`__spec__` 三 key、`UniqueConsecutiveKernelSpec/AclnnSpec/TorchSpec` | V2 Loader 12/12 命中；V6 ACLNN NPU 33/33（counts 槽逐用例 100%）；V9[perturb_counts] 篡改 counts 单元素→用例 FAIL（证明 counts 真实进入比较） |
| GOLDEN.05/1 | 分组计数、段首索引、输出重建全部迁 Torch（`cumsum - counts`）；NumPy 仅保留容器桥接（dtype 解析、位保真 gather 的索引容器、Kernel idx/count 占位）；大整数不经浮点、BF16 NaN payload 位保真、±0 段首语义保留（!12141） | `golden.py`：`_grouped_starts_t`、`_reference_consecutive`、`unique_consecutive_golden`（torch 化重建） | V1 手算样例 110/110（int64/uint64 满量程、2^53+1、bf16 ml_dtypes 位保真、NaN/±0 语义）；V5 Kernel NPU 回归 12/12 无回归 |
| GOLDEN.13/1 | 三 Spec 各声明独立 `third_party`（native torch 竞品类，无 cast/copy/pad）；Loader 命中、CPU 实测、设备适配分别记录；竞品类合同（complex/越域参数显式 NotImplementedError） | `golden.py`：`UniqueConsecutiveTorchCompetitor/AclnnCompetitor/KernelCompetitor` | V8 third_party CPU 直调 72/72（13 dtype×4 开关 vs torch 官方独立对照 + dim 模式 + out_idx=INT32 + 拒绝域）；**GPU 执行待验证**（无 CUDA 设备，TTK remote XPU endpoint 亦不可用，不以 CPU 冒充） |

## 2. 三类入口执行证据

### 2.1 Kernel（含 GEIR 共用 Spec）

- NPU 实测：现有 `ttk_kernel_unique_consecutive_st.csv` 抽样 12 用例（int8/16/32/64、uint8/16/32/64、bf16、fp32、NaN 输入、空输入、关闭 counts）**12/12 PASS**，逐输出 binary_equal（V5_npu_kernel.log）。
- **旧框架限制未复现**：golden.py 旧 NOTE 记录的"multi-output shape-unknown 比较无法达到值判定（standards 越界 COMPARE_FAILURE）"在当前 ops-test-kit Rev 202675b **已不存在**——`npu/op/profiling.py::_generate_golden` 对 `output_shape_unknown_indexes` 在 golden 生成后重解析 tolerance，实测值判定正常。旧结论已从代码移除，仅在本报告留痕（引用前须重新复现）。
- Kernel 拒绝域保持：`axis≠1000`、`return_idx=True` 在 golden 层显式 ValueError（拒绝域与 CheckSupport/tiling 一致）；(1,) 占位仅为 Kernel 合同的 shape 描述（值无定义，注释明确"不得复制到 ACLNN/E2E"）。

### 2.2 ACLNN（`aclnnUniqueConsecutive`）

- NPU 实测：`ttk_aclnn_unique_consecutive_st.csv` **33/33 PASS**（V6_npu_aclnn.log）。
- 派发记录（l0op 判据 + 执行日志核对）：
  - A 组（AiCore 域，本目录 kernel）：11 dtype × return_counts 开关 × 空输入 × rank2 展平 × 模式化输入（largeint/NaN/±0）——全部落 arch35 kernel；
  - B 组（AICPU）：returnInverse=True（flatten/dim）、指定 dim（0/1/-1）、双开组合；
  - C 组（AICPU dtype 扩展）：float64、bool、complex64、complex128 全 PASS（complex 由 golden 的 torch float-pair 分组参考支撑，torch 官方 API 无 complex 实现）。
- **ACLNN 层合同外（移除并归档）**：int32 inverse/counts 用例被 `aclnn_unique_consecutive.cpp` 的 `CheckDtypeValid1In1OutMatch` 拒绝（"inverseOut expected dtype is DT_INT64 but found DT_INT32"）——公开 ACLNN 接口的 inverse/counts 恒 INT64（头文件+运行时双确认）；`out_idx` 的 INT32 分支是 Kernel/GEIR 层属性（由 kernel CSV 的 out_idx 用例覆盖），不经 ACLNN 公开接口暴露。
- 动态输出：TTK 按 `aclGetViewShape` resize 后与 golden 有效长度对齐比较（valueOut/counts 逐用例 100%）；关闭开关槽位 golden 返回 None→SUPPRESSED（无参考值不比较，符合 ACLNN 合同）。

### 2.3 E2E（`torch.unique_consecutive`）

- NPU 实测：`ttk_torch_eager_unique_consecutive.csv` **18 PASS / 8 FAIL**（V7_npu_e2e.log，逐用例状态见下）。
- PASS 覆盖：11 dtype 全开组合（values+inverse+counts 三输出全部比较）、dim=0/1/-1 切片去重、空输入、单输出结构、模式化输入（order/NaN/±0/largeint）。
- **8 个 FAIL = torch_npu binding 位置传参裁剪缺陷（复现并绑定版本）**，非算子数值错误：
  - 复现：`torch.unique_consecutive(x_npu, True, False, None)`（位置传参，TTK e2e 执行器方式）返回 `(values, {0}哑元)`，真实 inverse/counts 丢失；关键字传参返回正确 `(values, inverse)`。
  - 组合矩阵（位置传参）：(F,F)→单值✓；(T,F)→(values,{0})✗；(F,T)→(values,{0})✗；(T,T)→三元真值✓。
  - 归因：TTK e2e 按 aten schema 位置传参（`plan.build_args` 标量属性走位置槽），torch_npu 2.7.1.post6 binding 位置路径对 op-plugin 恒三元（哑元 defined tensor）的返回裁剪错位。
  - 处置：golden 保持 ATen Python 层裁剪语义（可变结构），双输出用例**如实 FAIL**（哑元 vs 真实值 shape 不匹配），CSV remark 标注缺陷与版本；不删检查、不以哑元对齐绕过、不宣称通过。真实 inverse/counts 的验证闭环由 (T,T) 全开用例（E2E）与 ACLNN 通路（B/C 组 returnInverse=True 全 PASS）完整覆盖。
  - 待 torch_npu binding 修复位置路径裁剪后，8 用例应直接转 PASS（golden 无需改动）。

## 3. 比较器防漏自检（V9）

| 场景 | 结果 | 证明 |
|------|------|------|
| 篡改 valueOut 单元素 | FAIL ✓ | 值比较生效 |
| 篡改 counts 单元素 | FAIL ✓ | **counts 实际进入比较**（非只比 valueOut） |
| 交换 values/counts 槽位 | FAIL ✓ | 槽位对齐生效 |
| golden 槽位置 None | PASS（SUPPRESSED） | None→SUPPRESSED 为关闭开关槽位的合同行为；真实 golden 仅在开关关闭时置 None |

## 4. 分类记录

### 已修
- Kernel 显式 Spec + third_party（GOLDEN.01/13）；cumsum→Torch 迁移（GOLDEN.05）；ACLNN/E2E 注册与用例（GOLDEN.01/13）；±0 同值归一化 pre_compare（IEEE 值相等，!12141 语义）；E2E 三 Spec 可发现可加载。

### 仍需整改（非本任务范围，已如实暴露）
- torch_npu 2.7.1.post6 binding 位置传参双输出裁剪缺陷（E2E 8 用例 FAIL 的根因，CSV remark 已标注；修复后应直接转 PASS）。

### 契约待确认（已按源码+运行时实测记录）
- ACLNN 公开接口 inverse/counts dtype 恒 INT64（int32 组合被 CheckDtypeValid1In1OutMatch 拒绝，实测 errno 161002）——out_idx INT32 仅 Kernel/GEIR 层属性。
- AICPU 域（returnInverse=True、dim≠1000、DOUBLE/BOOL/COMPLEX）实测可执行且数值正确，但**不属本目录 kernel 交付域**（用例单列归属，B/C 组标注）。

### 环境待验证
- third_party 的 GPU（CUDA/XPU）执行：本机无设备、无 remote XPU endpoint → **待验证**；已交付 CPU 直调证据（V8 72/72）与注册命中证据（V2）。
- ascend960dt / ascend350 平台：未实测。

## 5. 验收清单对照

| 验收项 | 结论 | 证据 |
|--------|------|------|
| 三类入口 Spec 可发现、可加载、绑定正确 | ✓ | V2（12/12 命中）；V4（ACLNN golden 生成 35→33/33）；V6/V7 NPU 实际调用 |
| Kernel 维持 axis=1000、return_idx=False 合法域 | ✓ | golden 拒绝域 ValueError（V1）；未改 def.cpp/tiling/CheckSupport（产品代码零改动） |
| ACLNN/E2E 实际支持域生成真实结果并记录派发 | ✓ | V6 33/33（AiCore/AICPU 派发分组记录）；V7 dim/开关组合；缺陷 8 例如实 FAIL 且归因 |
| 空输入/重复/NaN/±0/大整数/输出 dtype 回归 | ✓ | V1 110/110；V6 空输入 2 例、模式化 7 例；V5/V7 各覆盖；out_idx INT32 经 kernel CSV |
| 动态 shape 与有定义输出分别比较 | ✓ | V6 逐槽位 100%+SUPPRESSED；V5 shape-unknown 值判定正常（旧限制未复现） |
| cumsum/重建由 Torch 执行；third_party 有证据 | ✓ | V1；V8 72/72（GPU 待验证如实记录） |
| 执行器/设备/数值错误分别记录 | ✓ | §4 分类：binding 缺陷（执行器侧）、ACLNN dtype 合同（接口侧）、无设备待验证（环境侧） |
| 编号→处置→文件→证据映射 | ✓ | §1 |
| 先 CPU 数学再 NPU；不以 DUT 自比较 | ✓ | V1 手算+官方独立对照先行；V9 证明比较器独立于 DUT |
| 查找 key/加载/dtype/逐输出比较/容差保存；扰动自检 | ✓ | V2/V4/V9；golden.py docstring 固化版本绑定 |
