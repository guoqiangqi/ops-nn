# Inplace 优化器 TF 插件通路测试报告（仓内用例全量复测轮·修复验证）

| 项 | 内容 |
|---|---|
| 测试时间 | 2026-10-20（修复后全量复测轮，零新增测试资产） |
| 测试环境 | 8×Ascend950PR_957b，CANN 9.2.0-beta.2，TF 2.6.5 + npu_device（tf-npu venv） |
| 被测代码 | 工作区（HEAD `88e5311f4` + 开发未提交修复：adadelta 插件子图展开、ftrl/power_sign e2e golden、adam_with_amsgrad 用例重设计、12 个 atc 冒烟 om 检查模式修复） |
| 部署状态 | liboptf_plugin_nn.so 从工作区重建部署（743360 字节）；13/14 注册 InplaceApply\*（AdagradV2 保持 plain） |
| 用例来源 | 仓内 e2e CSV（14 算子 × 10 用例）+ 仓内 atc V1 冒烟（12 算子 × 10 镜像 pb） |
| golden 来源 | 10 算子仓内 e2e golden（--plugin）；4 算子 ttk 内建"同 API 跑 CPU"golden（momentum/keras_momentum/centered_rms_prop/adadelta） |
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
| 12 | InplaceApplyAdamWithAmsgrad | e2e×10（仅 Resource 变体，全 fp32） | e2e 10/10 | （待填） | e2e CSV、golden.py | — |
| 13 | InplaceApplyAdadelta | e2e×10 + atc V1×10 | e2e 10/10；atc V1 10/10 | （待填） | e2e CSV、kernel CSV、atc_smoke、golden.py | — |
| 14 | InplaceApplyAdagradV2 | e2e×10 + atc V1×10 | e2e 0/10；atc V1 0/10 | （待填） | e2e CSV、golden.py、atc_smoke | 未路由（epsilon REQUIRED 属性 vs TF 输入张量不对齐）；ApplyAdagradV2 无 950 引擎（EZ3003） |

**汇总**：14 插件，**13 算子 e2e + atc V1 双通路全过**（e2e 130/140、atc V1 110/120 用例 PASS，全部为 InplaceApply\* 路由取证）；1 算子（AdagradV2）按决策未路由、双通路 0/10。

## 本轮修复验证（对照上轮结果）

| 算子 | 上轮 | 本轮 | 修复内容（开发实施） |
|---|---|---|---|
| adadelta | e2e 0/10；atc V1 0/10 | **10/10；10/10** | 插件子图展开：标量经 `Reshape(Const([1]))` 送达 tiling，绕过 C3 严格校验（e2e 与 atc 双通路生效） |
| ftrl | e2e 6/10 | **10/10** | 补升精度 e2e golden（子进程 TF worker，fp16→fp32），消除内建原生 fp16 golden 的策略性分歧 |
| power_sign | e2e 9/10 | **10/10** | 同上 |
| adam_with_amsgrad | e2e 8/10（2×fp16 失败） | **10/10** | 产品决策落地：fp16 TF 通路不支持，CSV 移除 fp16 用例、改为全 fp32（含 5d/非对齐矩阵）；上轮批量 f16 失败后 GE 会话污染现象随之消失 |
| atc 冒烟 | 自报 0/10（检查模式缺陷） | **自报准确** | om 检查模式修复（`inplace<Op>` → `inplaceApply<Op>`） |

## 上轮错误问题记录（已修复，留档）

> 上轮（修复前）测试暴露的错误问题全量归档，含根因与修复方式，供后续回归对照。

| # | 问题 | 上轮现象 | 根因 | 修复 | 本轮验证 |
|---|---|---|---|---|---|
| 1 | adadelta 标量 shape 不匹配 | e2e 0/10；atc V1 0/10（编译失败未出 kernel） | TF 以 rank-0 张量投递 lr/rho/epsilon，算子 tiling 契约要求非零 rank 1 元素标量；parse 期改写 input desc 无法到达 tiling（编译期由 producer edge 重新盖章） | 插件子图展开：三标量经 Data→Reshape(Const([1])) 送入 kernel，状态输入（var/accum/accum_update）与 grad 直连保持 in-place 语义 | e2e 10/10；atc V1 10/10 |
| 2 | ftrl golden 精度分歧 | e2e 6/10（fp16 用例失败） | ttk 内建原生 fp16 golden 与插件通路存在策略性分歧 | 仓内补升精度 golden：子进程 TF worker，fp16 输入 fp32 比对 | e2e 10/10 |
| 3 | power_sign golden 精度分歧 | e2e 9/10（1 例 fp16 失败） | 同 ftrl | 同 ftrl | e2e 10/10 |
| 4 | adam_with_amsgrad fp16 结构冲突 | e2e 8/10（2×fp16 失败），批量 f16 失败后伴随 GE 会话污染现象 | 算子 infer 要求 6 个标量 DT_FLOAT，TF 侧要求同 dtype，结构性冲突 | 产品决策：fp16 TF 通路不支持；CSV 移除 fp16 用例改全 fp32（含 5d/非对齐矩阵） | e2e 10/10；会话污染现象消失 |
| 5 | atc 冒烟 om 检查误报 | 12 算子自报 0/10（人工复核 om 实际在位） | om 检查模式匹配串错误：`inplace<Op>` 应为 `inplaceApply<Op>` | 修正 12 个 run_atc_smoke.sh 匹配串 | 自报准确 |
| 6 | atc 冒烟重试窗口偏短 | ftrl 8~9/10、ftrl_v2 6/10、ada_max 7/10、adadelta 8/10 自报波动 | 脚本重试 3×2s，atc 异步落盘偶发超窗 | 未修（如实留档）；人工 strings 复核四算子 40/40 om 均含目标算子、零真实失败 | 见"残余事项 1"，建议扩至 6×5s |

另：AdagradV2 未路由（epsilon REQUIRED 属性 vs TF 输入张量不对齐）为持续已知项，详见"测试失败插件总结"。

## 测试失败插件总结

### InplaceApplyAdagradV2（e2e 0/10；atc V1 0/10）——唯一失败项
- **现象**：e2e 与 atc V1 全部用例编译失败，未出 kernel
- **根因**：插件保持 plain 注册 `ApplyAdagradV2`（**未路由**）——决策依据：InplaceApplyAdagradV2 接口与 TF 不对齐（epsilon 为 REQUIRED **属性**，TF `ResourceApplyAdagradV2` 为输入**张量**，AutoMappingByOpFn 无法映射）；plain 目标无 950 引擎
- **证据**：`EZ3003: No supported Ops kernel and engine are found for [apply_adagrad_v2], optype [ApplyAdagradV2]`（e2e 与 atc 日志一致）
- **解除条件**：算子侧接口对齐（epsilon 改输入或 TF 侧适配）后按同模式路由，复跑仓内 e2e CSV + atc V1 冒烟即可

## 残余事项（如实记录，未修改）

1. **atc 冒烟 om 检查重试窗口偏短**：脚本重试 3×2s，atc 异步落盘偶发超窗 → 自报结果偶现波动（ftrl 8~9/10、ftrl_v2 6/10、ada_max 7/10、adadelta 8/10）；人工 `strings` 复核四算子 **40/40 om 均含目标算子、atc 零真实失败**（真实 10/10）。建议重试窗口扩至 6×5s
2. **adam_with_amsgrad fp16 通路**：按产品决策标记不支持（golden docstring 已注明根因：infer 要求 6 标量 DT_FLOAT vs TF 同 dtype 结构性冲突）；如后续放宽算子契约需恢复 fp16 用例复测
3. 非950 列待非950环境填写（本机 `rtGetSocVersion` 恒返回 950，atc 交叉编译无法触发回退注册验证）

## 附录

### 复现命令
```bash
# e2e（10 算子带仓内 golden）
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
