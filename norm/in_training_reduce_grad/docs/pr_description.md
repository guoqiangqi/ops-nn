# [in_training_reduce_grad] 算子验证整改：Host 校验 / 数值精度 / 平台适配 / 性能 / 资料声明 / 测试基建

## 描述

依据 INTrainingReduceGrad 算子七轮全量验证（静态检查 + ST 用例生成/评审/自验证 + 上板 TTK）发现的 25 项问题进行整改，并在整改闭环后补充 ascend350 平台适配与内核热路径冗余清理。覆盖 Host 推理校验、Kernel 数值精度、平台适配、内核性能、TTK golden 验证插件、README/proto 资料声明、UT 测试基建七个层面。

本 PR 仅涉及 `norm/in_training_reduce_grad/` 目录（13 文件，+1232/-145），不影响其他算子。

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
| 次正规逐通道 multiplier 被 FTZ 冲零 | `-(res_gamma/num)/data_sqrt` 在 res_gamma 极小时落入次正规区（~1e-40），设备冲零后 `0×(±inf diff)=NaN`（数学应 ±inf），9 例 NaN/Inf mismatch | 结合次序重构：`t=(res_gamma×diff)×(−1/num)` 先行，乘积保持正规或 ±inf |
| INTRINSIC 开方 ~2 ULP 近似 | `data_sqrt` 非精确开方在极值场景经两次除法传播放大为 cross_check 比值超限（实测 ds 精确时全链 1 ULP、非平凡 ds 时 3 ULP） | 改用 `SqrtConfig{PRECISION_0ULP_FTZ_FALSE}` 正确舍入开方 |
| 先乘 −1/num 使 t 落入次正规区 | `res_gamma=FLT_MIN` 且 num 较大时 `t≈1e-40` 被冲零，762/7650 元素输出 0（偏离真值最高 4.2e6，6 个数量级） | tds 改为先除后缩放：`(rg×diff)/data_sqrt×(−1/num)`，先除以小 ds 抬回正常区 |

### 4. ascend350 平台适配（新增）

参照 in_training_update_grad 适配模式，ascend350 与 ascend950 同为 dav_3510 架构，共享 arch35 内核与 tiling：

- `CMakeLists.txt`：`SUPPORT_COMPUTE_UNIT` / `add_kernel_sources` 扩展 ascend350
- `op_host/in_training_reduce_grad_def.cpp`：`AICore().AddConfig("ascend350", aicoreConfig)` 复用同一 aicoreConfig
- `op_host/config/ascend350/in_training_reduce_grad_binary.json`（新增）：4 组 dtype+format 组合（fp16/fp32 × NCHW/NHWC）的二进制配置
- README 产品支持表同步更新

### 5. Kernel 热路径冗余清理（性能）

删除 Phase A 死代码 S1（variance→B0 预取 + Adds + 0ULP 开方）：multiplier 结合次序重构删除逐通道 multiplier 后，S1 写入 B0 的 data_sqrt 在 S10（x 搬入 B0）被覆盖，全函数无消费者；实际消费的 data_sqrt 由 S11d 计算（B5）。原实现每个 tile 白做一次 variance GM 搬运 + 一次 `PRECISION_0ULP_FTZ_FALSE` 补偿型开方，大 shape 下数千 tile 构成热路径冗余。

板级 A/B（31 例 spec 用例集，seed 42，新旧二进制各一轮）：功能零回归（23 PASS / 8 负向边界用例被 Host 关口正确拒绝，两侧一致）；大 shape 性能提升 16%~22%（fp32_nchw_large 2549→2085us，fp16_nhwc_large 2591→2166us）。

### 6. TTK golden 验证插件（新增）

`tests/assets/golden.py`——真值 + 三方标杆双角色：
- **golden（真值）**：计算链全程 fp64（含开方），出口窄回输入 dtype；极值中间量在 fp32 会产生上溢级联（inf+−inf=NaN）、精确消融假象（fp32 恰好抵消得 ±0.0 而真值为 ±inf）、torch fp32 开方 ~1e-7 相对偏差三类假阳性，fp64 链保持精确
- **ThirdPartyImpl（三方标杆）**：torch fp32 逐算术路径，镜像内核结合序（竞品自然精度）
- 双拼写注册（opInterface 名 + GE 类型名），消除每轮执行的 op_name 归一化适配

### 7. 资料声明（README/proto）

- 产品支持表修正（仅 Ascend 950PR&950DT 交付）、调用表对齐模板（样例代码/GE 图模式）
- 全输入同格式约束、受控拒绝行为与错误码链（`EZ9999→E19999→E90003` / `E80001`）
- 动态标记（-1/-2）语义、容量上限（2^31）、布局存储（仅连续 Tensor）、GEIR 动态描述符支持范围、前置算子（INTrainingUpdateGrad）与 Cast 链路约束
- 极值 FTZ 语义声明（次正规中间量冲零条件与回避建议）
- format 域外为 Tiling 单关口（Host 回调不可见 format）
- proto 注释 pd_x 语义修正（offset→gradient）
- 样例：AddGraph 返回值检查、内存泄漏修复、失败路径 GEFinalize

### 8. UT 测试基建

- UT 编入 op_graph InferDataType 注册（原 ophost UT 不链接 op_graph 产物导致用例空转，README 补充 `--soc=ascend950` 必需说明）
- InferDataType 用例 `SetOutputDataType` 种子化（faker 丢弃 dtype 参数致断言依赖未初始化内存）
- 新增用例：跨模式通道变异 REJECT、`[-2]` 未知秩触达 Tiling 拒绝、零维/输出 shape/通道不匹配 REJECT

## 测试

- **ophost UT**：29/29 通过（含新增跨模式 1 例、[-2] 拒绝 1 例、零维 2 例、输出 shape 2 例、通道不匹配 3 例、InferDataType 拒绝 4 类）
- **包构建**：`bash build.sh --pkg --soc=ascend950 / --soc=ascend350 --ops=in_training_reduce_grad` 双平台均通过
- **上板精度（七轮）**：最终 Kernel L0+L1 526/527 PASS、GEIR L0 55/55 PASS、确定性 55×10 轮双模式 MD5 全一致、L2 负例 58/58 受控拒绝、内存 OOB 全过
- **修复前后对比**：Kernel 精度 551/577（26 失败）→ 526/527（1 失败），P1 发现 3→0 项已确认缺陷
- **回归验证**：60 例随机抽样 60/60 PASS，历史失败用例（L0_006/L0_023/L0_028/L1_058/L1_344）全部 PASS
- **S1 清理 A/B（第八轮）**：ascend350 适配 + S1 删除后 31 例 spec 用例集新旧二进制对跑，功能零回归，大 shape 性能 -16%~-22%；nan_dy 单次 38ms 离群经 10 次重跑证伪（80.3us）

### Kernel 唯一 1 例失败（L1_191）原因分析

shape=(1,1,1,11) fp32 NHWC、num=1，构造为 `res_gamma 随机遍历 ±FLT_MAX` × `x=FLT_MIN` × `mean∈(−10,−2)`，输出落在 ~1e33 量级（fp32 ULP≈1e27）。失败模式为 rmse 比值 3.79>2.0（mare/mere 远低于阈值），**两侧（NPU 与 torch 镜像）相对 fp64 真值偏差均在 ~1e-7（标准 fp32 末位舍入量级）**，无系统性偏离。多种子复跑（5 个种子）1 FAIL / 4 PASS——失败随数据抽签翻转，非确定性实现错误。具体机制：

1. **溢出通道**（`|rg×diff|>FLT_MAX`）：NPU 与 torch 镜像均输出 ±inf，cross_check 特殊值规则（NPU 与 golden **或 third** 一致即通过）正确吸收，不参与 rmse
2. **有限通道**：fp32 末位舍入"掷骰子"——每个元素 NPU 和镜像各自独立舍入，比值随数据在 ~0.5~4 波动；验证轮原始数据恰好多个元素舍入运气差叠加致 rmse 超限

结论：属 cross_check rmse 比值指标对极值量级单元素舍入运气的敏感性（测试判据问题），非算子数值缺陷。三模式结果一致，无 Inf/NaN 传播，内存/性能全过。

## 类型标签

- [x] Bug修复
- [x] 新特性（golden 插件、ascend350 适配）
- [x] 性能优化（S1 死代码清理，大 shape -16%~-22%）
- [ ] 文档更新
- [ ] 其他，请描述：

## AI/Agent生成声明

- [x] AI辅助编写
