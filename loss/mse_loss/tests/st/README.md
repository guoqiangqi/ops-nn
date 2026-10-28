# mse_loss ST 测试资产与上板验证事实说明

本文件记录 mse_loss ST 资产结构与 CannBot 验证平台（任务 upload-20260923075940-mseloss-720e4e85，执行环境 A5/Ascend950PR）上板验证的执行事实，供后续复测与问题跟踪对照。本文件为验证事实记录，不代表用例执行结果均可通过；任何用例不得因失败被删除或标记为不执行。

## 资产结构

- `aclnnMseLoss/atk_aclnnMseLoss.json`、`aclnnMseLossOut/atk_aclnnMseLossOut.json`：aclnn 通路 ST 用例定义（ATK 配置）。
- `aclnnMseLoss/executor_aclnnMseLoss.py`、`aclnnMseLossOut/executor_aclnnMseLossOut.py`：aclnn 通路执行器（golden 对照参考实现，属 golden 排除项不在本次整改范围）。
- `arch35/ttk_kernel_mse_loss_st.csv`：kernel 直调通路 ST 用例（86 行，覆盖 fp16/bf16/fp32 与 none/mean/sum；表头含 is_enabled/remark/soc_series/priority 标注列，全部 is_enabled=1）。
- `arch35/l2_exception/mse_loss_l2_exception.csv`：kernel 直调通路 L2 异常用例（19 条），预期错误码按公开文档错误码表回填；kernel 直调路径不返回 aclnn 错误码，上板实测表现为编译/tiling 阶段失败（见下文），回填码仅作 aclnn 语义对照。
- `aclnnMseLoss/l2_exception/aclnnMseLoss_l2_exception.csv`：aclnn 通路 L2 异常用例（19 条），预期错误码按公开文档错误码表回填（161001 空指针、161002 参数非法等），该通路因 a5-aclnn 节点超时未上板执行，回填码未经实测。

## 上板执行事实（验证报告口径）

1. 空Tensor编译失败（FR-10）：空 tensor 输入 + reduction="none" 的 kernel 用例（mse_loss_L0_empty_043/044、mse_loss_L1_empty_269/270）在编译阶段失败，报错 "elewiseTiling dim can not be 0"（经 op_host/arch35/mse_loss_tiling_arch35.cpp 的 elewise tiling 路径触发）。该场景为当前实现的已知限制，已在 README 与两份 aclnn 文档约束说明中声明；是否改为"空进空出"属行为变更，与 P1 批次（FR-04）协调处理。
2. 精度失配（FR-09）：kernel 直调通路 101/493 行（L0 7/51、L1 82/442）、GEIR 通路 12/51 行 TTK 精度失配，dyn=cst=bin 三模式一致失败、memory_oob 通过。失配行均为大数值输出，其输出 dtype 的 ULP 超过 mix_tolerance 非尺度不变的绝对误差上限（float32 0.01、float16 0.1、bfloat16 1.0）；kernel 计算路径（Cast→Sub→Mul 的 FP32 提升、reduce 树形累加顺序）与参考实现存在 ULP 级差异在大数值下被放大。验证报告将 operator-vs-tolerance-vs-case-range 归因记为 GAP，本仓库保留该归因结论，不放宽容差、不修改 golden、不删除失配用例。
3. 确定性验证对象错位（FR-13）：a5-determinism 节点在配置的 CANN root 安装了平台内置 Ascend-cann-950-ops 9.2.0，其 aclnn L0 批次 48 行非空用例实际调用内置 MSELossV2（本交付算子未被该路由覆盖，属 FR-01/P1 范畴）。该节点的 deterministic_status=PASS 只能代表平台内置算子，不得作为本交付 MseLoss 的确定性结论。
4. ACLNN 通路未执行（FR-14）：a5-aclnn 节点以 CODEX_PROGRESS_STALL_TIMEOUT 失败，无分支报告与结果 CSV，ACLNN 常规验证 L0 74 行、L1 527 行未执行。Torch eager（1/54 smoke）、Torch graph（54 行，全模式 FAIL）、TF（1/54 smoke）为覆盖缺口（E2E 通路无交付，属 FR-08/golden 排除与范围外）；GPU 对比因 gpu_enabled=false 延后。上述未执行项按未执行身份如实记录，不补造数据。
5. L2 异常用例预期码（FR-12）：原平台生成用例的预期码为 ERROR_CODE_UNSPECIFIED；本仓库已按公开文档错误码表回填为具体错误码（161001/161002）。其中 aclnn 通路 L2 未上板（见第 4 条），回填码未经实测；kernel 通路 L2 已上板，其实测表现为编译/tiling 失败而非返回 aclnn 错误码（dtype 非法行多为 DYN_COMPILE_FAILURE/OPTILING_FAILURE，format 非法行为PROFILE_CRASH 等，原始执行 CSV 见验证平台工件 runtime-evidence/a5/results/a5-exceptions/L2-batch/）。"format不支持"行需注意：当前实现 CheckFormat 对非 ND 输入格式仅告警不拒绝，错误预期以实测为准。
6. 与报告描述的差异：验证报告 FR-12 称 ttk_kernel_mse_loss_st.csv "无 is_enabled/priority/remark 列"，与当前 master 不符——现表头已含 is_enabled/remark/soc_series/priority/dump_file_prefix/manual_input_binaries/manual_golden_binaries 列，86 行全部 is_enabled=1，具备隔离与未执行身份标注能力。

## 复测状态

本次整改（文档、仓库卫生、L2 预期码回填）在无 NPU/TTK 环境下完成，上板复测标记为**未验证**。复测时请以本文件记录的事实为基线，重点回归：空 tensor + reduction="none" 行为、大数值精度失配行、aclnn L2 预期码实测值与本仓库回填值的一致性。
