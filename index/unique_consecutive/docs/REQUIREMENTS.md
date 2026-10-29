# UniqueConsecutive Golden/ACLNN/E2E 通路补齐 — 需求分析

> 任务来源：issue-177。本文档基于 2026-10-29 对 ops-nn 仓 `agent/issue-177` 分支（基线 commit `a92d4ff65`）源码的实测核对，引用位置均以该分支为准。

## 1. 功能描述

为 `index/unique_consecutive` 补齐三类测试入口的可执行参考与验证通路：

1. **Kernel（含 GEIR 共用）**：为现有 `unique_consecutive_golden` 增加显式 `__spec__` 注册与独立 third_party，并将分组后的重建计算（cumsum/索引组装）从 NumPy 迁移到 Torch（GOLDEN.01/05）。
2. **ACLNN**：为公开 API `aclnnUniqueConsecutive` 建立 golden + Spec + third_party 注册与验证用例（GOLDEN.01/13）。
3. **E2E**：为框架候选 `torch.unique_consecutive` 建立真实查找 key 的 Spec + third_party 注册与验证用例（GOLDEN.01/13）。

明确"Kernel 当前合同限制"与"ACLNN/E2E 公开接口支持范围"的差异，各自独立建参考域，不互相套用。

## 2. 三类入口参考域（源码核对）

### 2.1 Kernel `unique_consecutive`（GEIR 共用此 Spec）

依据：`op_host/unique_consecutive_def.cpp`、`op_host/op_tiling/unique_consecutive_tiling_arch35.cpp`、`op_kernel/arch35/*`。

| 维度 | 合同 |
|------|------|
| 输入 x | INT8/16/32/64、UINT8/16/32/64、FP16、BF16、FP32（def.cpp DataTypeXY，去重后 11 种），ND，动态 shape/动态 rank |
| 输出 y | 同 x dtype，OutputShapeDependOnCompute（有效长度 G = 连续分组数） |
| 输出 idx | INT32/INT64（由 attr `out_idx` 决定，默认 INT64）。**return_idx 恒为 False**（CheckSupport 拒绝 True → CheckSupport FAIL）；此时 kernel 不写 idxGm_，idx 的 shape 描述为 (1,)，值无定义 |
| 输出 count | INT32/INT64（out_idx）；return_counts=True 时写真实分组计数（G,），False 时 shape 描述 (1,)、值无定义 |
| 属性 | return_idx(False)、return_counts(Bool)、axis(恒 1000=展平哨兵，tiling 强校验)、out_idx(3=INT32/9=INT64) |
| 空输入 | tiling key 666 → 三输出 dim0=0 |
| 平台 | ascend950 / ascend960dt / ascend350（AiCore），本机实测 Ascend950PR |
| 邻接相等语义 | Reg::Compare<CMPMODE::NE>：整数精确；浮点 IEEE（NaN≠NaN 相邻 NaN 分组、±0.0 同组） |

**边界**：`axis≠1000`、`return_idx=True`、`out_idx∉{3,9}` 属于 Kernel 拒绝域（CheckSupport/tiling 报错），不是 golden 缺陷，不得据此扩大 Kernel 参考域。

### 2.2 ACLNN `aclnnUniqueConsecutive`

依据：`op_api/aclnn_unique_consecutive.h`（签名）、`op_api/aclnn_unique_consecutive.cpp`（dtype 检查）、`op_api/unique_consecutive.cpp`（l0op 派发）。

签名：`aclnnUniqueConsecutiveGetWorkspaceSize(self, returnInverse, returnCounts, dim, valueOut, inverseOut, countsOut, ...)`。

| 维度 | 合同 |
|------|------|
| self dtype（头文件声明） | FLOAT/FLOAT16/DOUBLE/INT8~INT64/UINT8~UINT64/COMPLEX64/COMPLEX128/BOOL；ASCEND910B 列表另含 BF16（aclnn cpp 的 910/910B 支持列表） |
| dim | 1000=None 哨兵（与 op-plugin `NoneN=1000` 一致）；dim≠1000 时按真实维度去重 |
| returnInverse/returnCounts | 布尔开关，True 时输出有意义；False 时 inverseOut/countsOut 为哑元输出不写 |
| inverseOut/countsOut | 头文件声明 INT64；l0op AiCore 路径接受 INT32/INT64 且要求二者同 dtype |
| 动态输出 | valueOut/countsOut 的有效 shape 由计算决定；dim≠None 时 valueOut storage shape 特殊处理 |

**派发实测（Ascend950 关键结论，l0op::UniqueConsecutive）**：
- AiCore（派发到本目录 arch35 kernel）：仅当 `returnInverse=False ∧ dim=1000 ∧ self/value dtype ∈ 950 列表（11 种，含 BF16）∧ counts/inverse dtype ∈ {INT32, INT64}`。
- 否则 → **AICPU fallback**（系统内置 `UniqueConsecutive` AICPU 算子，支持 return_inverse、axis、DOUBLE/COMPLEX/BOOL 等），**不属本目录 kernel 交付域**，其用例单列归属并标注派发。

### 2.3 E2E `torch.unique_consecutive`

依据：op-plugin `UniqueConsecutiveKernelNpuOpApi.cpp`（abd59937）、ATen `unique_consecutive`（三输出 y/inverse/counts，Python 层按开关裁剪返回 1~3 元 tuple）、op_plugin_functions.yaml 的适配登记。

| 维度 | 合同 |
|------|------|
| 签名 | `torch.unique_consecutive(input, *, return_inverse=False, return_counts=False, dim=None)` |
| dim | None → 展平（NPU 分支传 1000）；指定 dim → 按维度 |
| 返回 | tuple，元素数 = 1 + return_inverse + return_counts |
| NPU 分支 | op-plugin → `aclnnUniqueConsecutive`（本目录链路），inverse/counts 为 INT64 |
| 待确认 | 本机 torch_npu 2.7.1.post6 对 BOOL/FP64/复数等 API dtype 的实际支持与派发（运行时实测记录） |

## 3. GOLDEN 整改项与去重边界

| 报告条目 | 本次处置 | 边界 |
|---------|---------|------|
| GOLDEN.01/1 | 补 Kernel 显式 `__spec__` 与 ACLNN/E2E golden 映射；按动态有效长度、返回开关、顺序与整数 dtype 核对所有有定义的输出；counts 实际进入比较 | Kernel 关闭 idx/count 时的 (1,) 占位仅是 Kernel 合同（shape 描述），不得复制到启用 inverse/counts 的 ACLNN/E2E |
| GOLDEN.05/1 | 分组计数、起始索引、输出重建迁到 Torch 张量计算；NumPy 仅保留必要容器桥接（dtype 解析、与 TTK dump 管线的 ndarray 边界） | 实现规范整改；不宣称现有数学结果必然错误；保持大整数（不经浮点）、BF16（NaN payload/位保真）、正负零语义 |
| GOLDEN.13/1 | 为适用 Spec 声明独立 `third_party`（native torch 调用）；Loader 命中、CPU 实测、设备适配分别记录 | 无 CUDA GPU：GPU 三方验证记为"待验证"，不以 CPU 结果冒充；third_party 不代替 NPU E2E |

**复用约束**：复用 !11148 的 torch.unique_consecutive 核心、段首取值、out_idx 适配与 !12141 的段首/正负零语义；不重写。Kernel 的 axis=1000/return_idx=False 与 ACLNN/E2E 的更广域分别核对。

## 4. 支持数据类型（分入口）

- **Kernel/ACLNN(AiCore)/E2E(NPU 分支落在本 kernel 时)**：int8/16/32/64、uint8/16/32/64、float16、bfloat16、float32；idx/counts 为 int32/int64（Kernel/ACLNN-AiCore）或 int64（ACLNN 头文件/E2E）。
- **ACLNN(AICPU)/E2E(其他派发)**：float64、bool、complex64/complex128 仅在 ACLNN/E2E 通路测试并标注派发记录，不计入本 kernel 已支持域。
- **测试覆盖要求**：大整数边界（int64/uint64 满量程、>2^53）、NaN 连续段、正负零、空输入、输出 idx/counts dtype（int32/int64）。

## 5. 芯片类型

- NPU：Ascend950PR（本机，实测）；算子注册面 ascend950/960dt/350，本任务仅实测 950PR。
- third_party CPU：本机 torch 2.7.1+cpu（记录版本）；GPU：无设备，记为待验证。

## 6. 可行性评估

- golden 核心已有（`__golden__` kernel 注册），torch.unique_consecutive（CPU 2.7.1）具备全部 Kernel 域 dtype 的分组能力（bf16 经 float32 精确扩宽代理，已验证语义等价）。
- ACLNN/E2E 注册为纯增量（新 `__spec__` 条目 + golden 函数 + third_party 类），TTK SpecLoader 支持同文件多 key 注册（AST 扫描）。
- ACLNN dim 模式（AICPU 派发）与 return_inverse=True 的参考由 torch 直接计算，能力齐备。
- 风险 1：TTK ACLNN 模式对多输出动态 shape 的比较能力需实测确认（golden.py 旧注释记录过框架 COMPARE_FAILURE 问题，须绑定当前 ops-test-kit 版本复现，不得沿用旧结论，也不得删动态 shape 检查绕过）。
- 风险 2：E2E 多输出可变返回结构（1~3 元 tuple）的收集与比较需实测。
- 无 GPU：GOLDEN.13 的 GPU 三方执行记"待验证"，不宣称全量通过。

## 7. 精度要求

- 整数（含 uint16/32/64、int64 边界）：binary_equal（值抽取保原 dtype 位，不经浮点转换）。
- FP16/BF16/FP32 值输出：binary_equal（含 ±0.0 同值处理、NaN 分组逐段语义——相邻 NaN 互不相等，分组数以邻接比较为准）。
- inverse/counts（有定义时）：binary_equal。
- 动态 shape：逐输出核对有效长度（G 与输入结构）。

## 8. 验收要求（对齐任务验收清单）

1. 三类入口 Spec 可发现、可加载、参数与输出绑定正确（Loader 命中证据）。
2. Kernel 维持 axis=1000、return_idx=False 合法域；其限制不误报为已修复缺陷。
3. ACLNN/E2E 在实际支持域生成真实 axis/inverse/count 结果并记录目标派发（AiCore vs AICPU）。
4. 空输入、相邻/非相邻重复、NaN、正负零、大整数、输出 dtype 有回归覆盖。
5. 动态 shape 与有定义输出值分别比较；关闭可选输出遵循相应通路合同。
6. cumsum/重建由 Torch 执行；third_party 在 CPU 的注册命中/数值结果有证据，GPU 待验证如实记录。
7. 执行器不支持、设备不支持与算子数值错误分别记录；静态注册≠运行成功。
8. 交付"报告原编号→处置→代码/文件→验证证据"映射；先用官方 CPU 参考与小规模手算样例验证数学，再上 NPU 实测各入口；扰动/删输出自检比较能报失败。
