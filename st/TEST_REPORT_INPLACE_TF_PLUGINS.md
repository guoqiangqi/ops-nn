# Inplace 优化器 TF 插件通路测试报告

| 项 | 内容 |
|---|---|
| 最近测试轮 | 2026-10-20（三算子重测：adadelta/adam_with_amsgrad/rms_prop + rms_prop 新入范围与 opp 安装） |
| 历史轮次 | 2026-10-16 基线（回退态）→ 10-19 仓内用例全量轮 → 10-20 修复验证轮 → 10-20 三算子重测轮 |
| 测试环境 | 8×Ascend950PR_957b，CANN 9.2.0-beta.2，TF 2.6.5 + npu_device（tf-npu venv） |
| 被测代码 | HEAD `e1d3c8835` + 工作区未提交变更（adadelta 子图展开撤回、adam_with_amsgrad 用例重构为 10 f32 + 2 f16 已知失败、rms_prop 新插件与全套资产） |
| 部署状态 | liboptf_plugin_nn.so 从工作区重建部署（681920 字节）；15 算子中 14 注册 InplaceApply\*（AdagradV2 保持 plain）；rms_prop 内核经 opp 手工安装（原包未含） |
| 用例来源 | 仓内 e2e CSV（15 算子 × 10~12 用例）+ 仓内 atc V1 冒烟（13 算子 × 10 镜像 pb；keras_momentum/adam_with_amsgrad 仅认领 Resource 无 V1 资产） |
| golden 来源 | 11 算子仓内 e2e golden（--plugin）；4 算子 ttk 内建"同 API 跑 CPU"golden（momentum/keras_momentum/centered_rms_prop/adadelta） |
| 精度标准 | mixed（生态算子开源精度标准） |
| 路由取证 | 全部通过算子 e2e 实际 kernel 均为 InplaceApply\*（profiling） |

## 测试结果总表

| # | 算子插件 | TF通路用例 | 950测试结果 | 非950测试结果 | 文档改动 | 失败原因 |
|---|---|---|---|---|---|---|
| 1 | InplaceApplyAdagradDA | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、golden.py、atc_smoke | — |
| 2 | InplaceApplyFtrl | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、golden.py、atc_smoke | — |
| 3 | InplaceApplyMomentum | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、golden.py、atc_smoke | — |
| 4 | InplaceApplyKerasMomentum | e2e×10（仅 Resource 变体） | e2e 10/10 | （待填） | e2e CSV、golden.py | — |
| 5 | InplaceApplyCenteredRMSProp | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、golden.py、atc_smoke | — |
| 6 | InplaceApplyFtrlV2 | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、golden.py、atc_smoke | — |
| 7 | InplaceApplyProximalAdagrad | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、golden.py、atc_smoke | — |
| 8 | InplaceApplyProximalGradientDescent | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、golden.py、atc_smoke | — |
| 9 | InplaceApplyAdaMax | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、golden.py、atc_smoke | — |
| 10 | InplaceApplyPowerSign | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、golden.py、atc_smoke | — |
| 11 | InplaceApplyAddSign | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、golden.py、atc_smoke | — |
| 12 | InplaceApplyAdamWithAmsgrad | e2e×12（仅 Resource 变体；10 f32 + 2 f16 已知失败记录） | e2e 10/12 | （待填） | e2e CSV、golden.py | 2×fp16：infer 要求 6 标量 DT_FLOAT vs TF 同 dtype（`inplace_apply_adam_with_amsgrad_graph_infer.cpp:82`，`_def.cpp:78-107`，结构性不支持，按决策保留失败记录） |
| 13 | InplaceApplyAdadelta | e2e×10 + atc V1×10 | e2e 0/10；atc V1 0/10 | （待填） | e2e CSV、kernel CSV、atc_smoke、golden.py | tiling C3 标量非零秩 vs TF 0-d origin（`inplace_apply_adadelta_tiling_arch35.cpp:168,211`）——子图展开修复已入库（`e1d3c8835`，曾验证 10/10）后按决策撤回，10 例为已知失败记录 |
| 14 | InplaceApplyAdagradV2 | e2e×10 + atc V1×10 | e2e 0/10；atc V1 0/10 | （待填） | e2e CSV、golden.py、atc_smoke | 未路由（epsilon REQUIRED 属性 vs TF 输入张量不对齐，AutoMappingByOpFn 无法映射）；ApplyAdagradV2 无 950 引擎（EZ3003） |
| 15 | InplaceApplyRMSProp | e2e×10 + atc V1×10 | e2e 0/10；atc V1 0/10 | （待填） | e2e CSV、golden.py、atc_smoke（内核经 opp 手工安装） | tiling C3 标量 origin 严格 (1,) 校验 vs TF 0-d origin（`inplace_apply_rms_prop_tiling_arch35.cpp:168-175`）——与 adadelta 同类；opp 安装链路已打通（EZ3003→E40021→EZ0009 逐层取证） |

**汇总**：15 插件——12 算子 e2e + atc V1 双通路全过（kernel 取证全部 InplaceApply\*）；adam_with_amsgrad 10/12（f16 已知失败）；adadelta / rms_prop / adagrad_v2 各双通路 0/10（已知失败 / 未路由）。

## 历轮结果演进

| 算子 | 基线（10-16 回退态） | 全量轮（10-19） | 修复验证轮（10-20） | 三算子重测轮（10-20，最新） |
|---|---|---|---|---|
| 11 个通过算子 | 8 过 / 3 无引擎失败 | 仓内 10 用例 | ftrl 6→10、power_sign 9→10（golden 修复）；其余 10/10 | 沿用 10/10 |
| adadelta | 4/4（经 ApplyAdadelta） | e2e 0/10（C3） | **10/10**（插件子图展开，`e1d3c8835`） | **0/10**（子图展开按决策撤回，回已知失败） |
| adam_with_amsgrad | 0/4（无引擎） | e2e 8/10（2×f16 infer 失败） | 10/10（fp16 用例移除） | **10/12**（fp16 2 条恢复为已知失败记录） |
| adagrad_v2 | 0/4（无引擎） | 0/10 | 0/10 | 0/10（未路由，持续已知项） |
| rms_prop | 未在范围 | 未在范围 | 未在范围 | **0/10**（新入范围；opp 安装后定位至 tiling C3） |
| atc V1 冒烟 | 无资产 | 自报 0/10（om 检查模式缺陷，人工复核真实通过） | 自报准确（模式修复） | 12 算子 10/10；adadelta/rms_prop/adagrad_v2 0/10 |

### 已修复问题归档（修复验证轮确认）

| # | 问题 | 根因 | 修复 | 验证 |
|---|---|---|---|---|
| 1 | ftrl golden 精度分歧（e2e 6/10） | ttk 内建原生 fp16 golden 与算子 fp32 内部计算策略性分歧 | 仓内补升精度 e2e golden（子进程 TF worker，fp16→fp32） | e2e 10/10 |
| 2 | power_sign golden 精度分歧（e2e 9/10） | 同上 | 同上 | e2e 10/10 |
| 3 | adam_with_amsgrad fp16 结构冲突（e2e 8/10） | infer 要求 6 标量 DT_FLOAT vs TF 同 dtype 结构性冲突 | 产品决策：fp16 TF 通路不支持 | 10/12（f16 保留为已知失败记录） |
| 4 | atc 冒烟 om 检查误报（12 算子自报 0/10） | 检查模式匹配串缺 "Apply"（`inplace<Op>` → `inplaceApply<Op>`） | 修正 12 个 run_atc_smoke.sh | 自报准确 |
| 5 | GE 会话污染（adam 批量 f16 失败后后续用例 E19999 连带） | f16 infer 失败后 GE 会话状态损坏（环境级） | fp16 用例调整后现象消失；rms_prop 轮再次出现并经隔离复跑确证为传染性假象 | 已归档，建议 ttk/GE 侧排查 |

## 测试失败插件总结

### 1. InplaceApplyRMSProp（e2e 0/10；atc V1 0/10）——新入范围，opp 安装链路已打通
- **现象**：全部用例编译失败于 tiling 阶段
- **环境准备**（本轮完成）：内核构建（`--opkernel --soc=ascend950 --ops=inplace_apply_rms_prop`）+ opp 手工安装（kernel .o×3 dtype、per-op config json、tiling impl .py、AscendC 内核源码、ops-info 注册合并、聚合 binary_info_config 合并）——原 CANN 包未含该算子产物，后续随正式包发布后无需此步骤
- **取证链**：EZ3003（无引擎）→ [安装注册后] E40021（缺内核源码）→ [安装源码后] **EZ0009（tiling 标量形态）**——插件路由（kernel 解析至 InplaceApplyRMSProp）与编译链路均通，仅剩算子约束
- **根因**：`inplace_apply_rms_prop_tiling_arch35.cpp:168-175` `IsScalarShape` 要求标量 origin **恰为 `(1,)`**，TF 通路唯一可送达形态为 origin `()`（storage `{1}`）→ 拒绝；与 adadelta C3 同类
- **批量现象**：f16 用例批量报 E19999（AssignVariableOp）系 f32 失败后 GE 会话污染，隔离复跑确证同为 EZ0009
- **修复方向**：与 adadelta 相同——tiling 放宽双兼容（0D 或单元素，对齐 `apply_ftrl_tiling.cpp:46`）或插件子图展开（adadelta 曾验证有效的方案）

### 2. InplaceApplyAdadelta（e2e 0/10；atc V1 0/10）——已知失败记录（按决策）
- **现象**：e2e 与 atc V1 全部失败于 tiling C3（`C3: lr must be a non-zero-rank 1-element Tensor`，`inplace_apply_adadelta_tiling_arch35.cpp:168,211`）
- **决策记录**：子图展开修复（`e1d3c8835`，修复验证轮 e2e 10/10 + atc 10/10 全过）已按决策**撤回**，插件回到 plain 直映射；10 例保留为已知失败记录
- **修复方向**（沿用前结论）：tiling 放宽双兼容，或恢复子图展开

### 3. InplaceApplyAdamWithAmsgrad（e2e 10/12，2×fp16 已知失败）
- fp32 10/10 全过（rank1-5 × 对齐/非对齐矩阵，kernel=InplaceApplyAdamWithAmsgrad）；fp16 2 条为**结构性不支持**的已知失败记录（infer 要求 6 标量 DT_FLOAT vs TF 同 dtype，`graph_infer.cpp:82`）
- 修复需产品决策：放宽算子标量契约，或维持不支持

### 4. InplaceApplyAdagradV2（e2e 0/10；atc V1 0/10）——未路由
- **根因**：插件保持 plain 注册 `ApplyAdagradV2`（未路由）——决策依据：InplaceApplyAdagradV2 接口与 TF 不对齐（epsilon 为 REQUIRED **属性**，TF `ResourceApplyAdagradV2` 为输入**张量**，AutoMappingByOpFn 无法映射）；plain 目标无 950 引擎（`EZ3003`）
- **解除条件**：算子侧接口对齐（epsilon 改输入或 TF 侧适配）后按同模式路由，复跑仓内 e2e CSV + atc V1 冒烟即可

## 残余事项（如实记录，未修改）

1. **atc 冒烟 om 检查重试窗口偏短**：脚本重试 3×2s，atc 异步落盘偶发超窗 → 自报结果偶现波动（ftrl 8~9/10、ftrl_v2 6/10、ada_max 7/10）；人工 `strings` 复核均确认真实通过。建议重试窗口扩至 6×5s
2. **GE 会话污染**：失败用例后同批后续用例偶发 `E19999: Internal error`（AssignVariableOp Push 连带失败），隔离复跑即恢复——建议 ttk/GE 侧排查
3. 非950 列待非950环境填写（本机 `rtGetSocVersion` 恒返回 950，atc 交叉编译无法触发回退注册验证）

## 附录

### V1 变体覆盖说明
- V1（ref 张量）TF2 无法执行（eager/tf.function 均被拒，实测），atc 离线编译为其唯一通路
- 13 算子插件认领 V1+Resource 双变体 → atc V1 冒烟覆盖；keras_momentum / adam_with_amsgrad 仅认领 Resource（无 V1 冒烟资产）

### 复现命令
```bash
# e2e（11 算子带仓内 golden）
cd /home/s00984941/code/ops-test-kit && /home/s00984941/venvs/tf-npu/bin/python3 -m ttk e2e \
  -i <repo>/optim/inplace_apply_<op>/tests/st/ttk_e2e_inplace_apply_<op>_st.csv \
  -o <out>.csv --plugin <repo>/optim/inplace_apply_<op>/tests
# e2e（4 算子内建 golden：momentum/keras_momentum/centered_rms_prop/adadelta，去掉 --plugin）

# atc V1 冒烟
bash <repo>/optim/inplace_apply_<op>/tests/st/atc_smoke/run_atc_smoke.sh \
  --soc_version=Ascend950PR_957b --python=/home/s00984941/venvs/tf-npu/bin/python3
```

### 结果文件位置
- e2e 结果：`st/log/inplace_apply_<op>/ttk_e2e_inplace_apply_<op>_st_result.csv`
- 逐用例日志：`ops-test-kit/log/e2e/<testcase_name>/ttk.log`
- atc 产物：`optim/inplace_apply_<op>/tests/st/atc_smoke/atc_out/`（gitignored）
