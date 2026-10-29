# [in_training_reduce_grad] 算子质量加固修复 + ascend350 平台适配

## 描述

依据 INTrainingReduceGrad 算子多轮全量验证（静态检查 + ST 用例生成/评审/自验证 + 上板 TTK，最终基线为第十轮全量验证）发现的 25 项问题进行整改，并新增 ascend350 芯片平台支持。

本 PR 仅涉及 `norm/in_training_reduce_grad/` 目录（12 文件，+1172/-93），不影响其他算子。

## 变更概述

### 1. P1 Host 推理双关口校验补齐

- **InferShape**：补齐 rank=4、`x==dy`（逐维相等，未知维跳过）、零长维（空 Tensor）、通道张量 `[N,C,1,1]/[N,1,1,C]` 双模式匹配、五通道互一致性、声明输出 shape 一致性校验，各拒绝分支带 OP_LOGE 诊断日志
- **InferDataType**：补齐 dy∈{fp16,fp32} 白名单、x 同 dtype、通道张量 fp32、声明输出 dtype 一致性校验
- 未知秩（[-2]）早退透传，未知维（-1）跳过逐维比较并传播

### 2. P1 Tiling 校验与流水线安全

- `GetComputeNodeInfo()` 判空（原代码同文件其余指针均判空，唯此处缺失）
- `ValidateShape` 补 dy 零维校验（空 Tensor 任一维为 0）与 pd_x shape 一致性校验
- **V_MTE2 流水线屏障**：NEED_CAST 路径 dy Cast（V 读 B5）与 res_gamma 加载（MTE2 写 B5）间补屏障，消除通道数据竞态

### 3. P1 Kernel 极值/次正规数值精度

| 缺陷 | 现象 | 修复 |
|---|---|---|
| 次正规逐通道 multiplier 被 FTZ 冲零 | `-(res_gamma/num)/data_sqrt` 在 res_gamma 极小时落入次正规区（~1e-40），设备冲零后 `0×(±inf diff)=NaN`（数学应 ±inf），9 例 NaN/Inf mismatch | 结合次序重构：`t=(res_gamma×diff)` 先行，乘积保持正规或 ±inf |
| INTRINSIC 开方 ~2 ULP 近似 | `data_sqrt` 非精确开方在极值场景经两次除法传播放大为 cross_check 比值超限（实测 ds 精确时全链 1 ULP、非平凡 ds 时 3 ULP） | 改用 `SqrtConfig{PRECISION_0ULP_FTZ_FALSE}` 正确舍入开方 |
| 先乘 −1/num 使 t 落入次正规区 | `res_gamma=FLT_MIN` 且 num 较大时 `t≈1e-40` 被冲零，762/7650 元素输出 0（偏离真值最高 4.2e6，6 个数量级） | tds 改为先除后缩放：`(rg×diff)/data_sqrt×(−1/num)`，先除以小 ds 抬回正常区 |

### 4. ascend350 平台适配

CMakeLists + def 注册 ascend350（同为 dav_3510 架构，共享 arch35 内核与 tiling），`config/ascend350/` 二进制配置（fp16/fp32 × NCHW/NHWC 4 组）。

### 5. TTK golden 验证插件（新增）

`tests/assets/golden.py`——真值 + 三方标杆双角色：
- **golden（真值）**：计算链全程 fp64（含开方），出口窄回输入 dtype；规避 fp32 上溢级联（inf+−inf=NaN）、精确消融假象、torch fp32 开方偏差三类假阳性
- **ThirdPartyImpl（三方标杆）**：torch fp32 逐算术路径，镜像内核结合序（竞品自然精度）
- 双拼写注册（opInterface 名 + GE 类型名）

### 6. UT 测试基建

- UT 编入 op_graph InferDataType 注册（原 ophost UT 不链接 op_graph 产物导致用例空转）
- InferDataType 用例 `SetOutputDataType` 种子化（faker 丢弃 dtype 参数致断言依赖未初始化内存）
- 新增用例：跨模式通道变异 REJECT、`[-2]` 未知秩触达 Tiling 拒绝、零维/输出 shape/通道不匹配 REJECT

### 7. 资料与样例

- README：调用表对齐模板（"调用样例"→"样例代码"、"图模式调用"→"GE图模式"）
- 样例：输入缓冲 `SetData` + deleter 所有权移交（不依赖构造器拷贝语义），`nothrow` new 判空，AddGraph/RunGraph 返回值检查，失败路径 GEFinalize，Session 释放
- clang-format / ruff-format 合规（pre-commit 全钩子通过）

## 测试

**第十轮全量（最终基线，HEAD 含内存初始化与 VF 链合并修复，Ascend950PR，seed 42，全内核冷缓存新编译）**

| 通路 | 例数 | 结果 |
|---|---:|---|
| Kernel L1 | 520 | **520/520 PASS（100%）** |
| GEIR L1 | 520 | **520/520 PASS（100%）** |
| Kernel L0（`op_debug_config=oom` 全量插桩） | 53 | 53/53 PASS |
| Kernel L1（oom 全量插桩） | 520 | 519/520 PASS（1 例为 cross_check rmse 比值阈值边缘判例，插桩组合下判据敏感波动，无插桩主通路同例 PASS，非算子缺陷） |
| spec 边界集 | 31 | 23 PASS + 8 负向用例受控拒绝（预期） |
| L2 负例（oom 插桩） | 63 | 63/63 受控拒绝：Tiling 错误码链（EZ9999→E19999→E90003）与编译期 E80001 逐例给出明确诊断消息，零崩溃 |
| 确定性 Kernel ×10 轮 | 53 | 精度与确定性双 53/53 PASS，输出 MD5 全一致 |
| 确定性 GEIR ×10 轮 | 53 | 精度与确定性双 53/53 PASS，输出 MD5 全一致 |

- 汇总：功能精度 **1612/1613**；负向校验 **71/71** 受控拒绝；确定性 **106 例次 ×10 轮** MD5 零漂移；oom 插桩 **636 例次** 零设备级异常
- **op_host UT**：29/29 通过（含新增跨模式 1 例、[-2] 拒绝 1 例、零维 2 例、输出 shape 2 例、通道不匹配 3 例、InferDataType 拒绝 4 类）
- **包构建**：`bash build.sh --pkg --soc=ascend950/ascend350 --ops=in_training_reduce_grad` 通过（双平台）
- **Issue #7370 用例**：2/2 PASS（Kernel dyn + GEIR cst 双通路复验）
- **样例 ASAN 真机验证**：GE IR PASS、无 use-after-free、样例帧 0 泄漏

## 关联 Issue

- [cann/ops-nn#7370](https://gitcode.com/cann/ops-nn/issues/7370)

### Issue 报告用例修复说明（GEIR 通路 2 例失败）

| 用例 | 根因 | 修复 |
|---|---|---|
| L0_023（mare 比值超限 12.8~27.7×） | 双重开方精度缺陷：内核 INTRINSIC 开方 ~2 ULP 近似经两次除法传播放大；golden 参考使用 torch fp32 开方（~20% 输入偏离正确舍入 1 ULP）且与三方镜像共享偏差，cross_check 比值分母趋零放大分歧 | 内核两处 `data_sqrt` 改 `SqrtConfig{PRECISION_0ULP_FTZ_FALSE}`（隔离实测全链 3 ULP→0 ULP）；golden 开方改 fp64 计算后降回工作精度，三方保持 torch 自然精度恢复健康分母 |
| L0_006（NaN/Inf mismatch ~1494 元素） | max-float 精确消融假象：`offset` 与 `t/data_sqrt`（商 ~e35）在 fp32 下恰好完全抵消，旧 fp32 golden 得 ±0.0；fp64 真值下该位置本为 ±inf——NPU 输出更接近精确值，缺陷在参考实现而非算子 | golden 真值链升级为全程 fp64（含开方），出口窄回输入 dtype，消除 fp32 精确消融、上溢级联（inf+−inf=NaN）与开方偏差三类假阳性；内核配合精确开方使失败元素收敛至零 |

当前代码复跑（Kernel dyn + GEIR cst 双通路，Ascend950PR，seed 42）：L0_006 **PASS**（NPU 全量 ±inf 与 fp64 真值主分布逐符号一致；注：修复后该用例 golden 99.9% 为 ±inf，已无逐位鉴别力，`gamma=3.4e38`/`mean=−3.4e38` 类全溢出构造的数据域治理属 ST 资产后续项）；L0_023 **PASS**（mare=1.0 / mere=0.36 / rmse=1.0，阈值 10/2/2）。

## 类型标签

- [x] Bug修复
- [x] 新特性
- [ ] 性能优化
- [x] 文档更新
- [ ] 其他，请描述：

## AI/Agent生成声明

- [x] AI辅助编写
