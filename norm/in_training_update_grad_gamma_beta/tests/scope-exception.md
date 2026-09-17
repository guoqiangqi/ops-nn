# Golden 覆盖范围例外记录（Scope Exception Record）

- 算子：INTrainingUpdateGradGammaBeta（norm/in_training_update_grad_gamma_beta）
- 批准人：算子交付所有者（本验证 campaign 的用户所有者）
- 批准日期：2026-09-17
- 批准动作：static 验证复验（campaign ituggb-20260917-v3，修复提交 136607192）后，在剩余
  findings 决策点明确批准选项 A——"ACLNN/E2E 通路不在本算子交付范围"，本记录即该批准的留痕。

## 例外范围（按工作流验收政策"用户明确批准的范围例外"登记）

本算子仅交付 Kernel（AscendC，arch35）与 GEIR（GE 图模式）两条通路。以下通路按设计不存在，
其 golden TestSpec / third_party 交付义务经上述用户批准豁免：

1. **ACLNN 单算子通路**：`op_host/CMakeLists.txt` 声明 `ACLNNTYPE=aclnn_exclude`；算子目录内无
   op_api 资产；README 公开声明不提供 aclnn 单算子接口；`docs/zh/op_list.md` 登记 aclnn 调用 ✗。
   上游 canndev 同族算子亦无 aclnn API（同族 norm/in_training_update_grad 同约定）。
2. **E2E Torch 通路**：仓内无 framework/ 插件、无 torch_npu / op-plugin 映射（检出全树零命中）；
   torchair 检出中的命中（auto_generated_ge_raw_ops.py 的 GE raw op 构造、其 vendored CANN 头
   reduce_ops.h 的 REG_OP 声明）均属 GE IR 级材料，不构成 torch.ops 直达通路或 E2E 框架映射。
3. **E2E TF 通路**：仓内无 TensorFlow framework 插件与端到端样例。

## 未豁免的 golden 覆盖（正常交付）

Kernel/GEIR 通路交付完整 TestSpec：`tests/assets/golden.py`（`__spec__` / `__golden__` 注册、
fp64 golden、torch third_party、cross_check 容差）与
`tests/st/arch35/ttk_kernel_in_training_update_grad_gamma_beta_st.csv` 用例集。

本记录随源码冻结进入验证材料，供 static 检查（SCOPE.02 / GOLDEN.01 / GOLDEN.13 / GOLDEN.16）
核对豁免依据。按工作流验收政策（checklist GOLDEN：「只有用户明确批准的范围例外可以免检，
并保留批准记录」），本记录即为该批准记录：上述三条通路依本记录免检，各相应检查项对这三条
通路不应再报告交付缺失 issue；Kernel/GEIR 两条实际交付通路不在豁免之列，其 golden
TestSpec / third_party / ST 用例交付义务不变。
