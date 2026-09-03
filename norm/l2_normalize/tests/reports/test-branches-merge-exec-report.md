# L2Normalize 黑盒/白盒/真机用例汇合执行报告（test-branches-merge-exec）

**状态**: ✅通过

## 执行证据总览

| 证据链 | 规模 | 结果 | 运行环境 | 证据文件 |
|---|---|---|---|---|
| 黑盒 ST Mock（开发期） | 620 断言（正向 606 + 负向 14）+ probe 9 登记 | 全 PASS | x86 host（CPU FP64 golden） | tests/st/results/st_dev_result.json、iter2_mock_results.json |
| 黑盒 ST 真机（全量） | 620 条 | 全 PASS | **真实 NPU**（Ascend950PR） | tests/st/results/st_real_result.json |
| 白盒 pytest（high 全量） | 738 条 | 738 PASS | x86 host + cannsim 抽样 19 | tests/whitebox/results/pytest_result.json |
| 白盒 st_result | 738 条 | 738 PASS（route=st_cpp） | — | tests/whitebox/results/st_result.json |
| UT（host gtest） | 72 条 | 72 PASS | x86 host | tests/ut/test-report.json |
| TTK kernel binary-only（真机） | 601 启用条 | 601 PASS（BINARY_MATCH，mere=0.0） | **真实 NPU** | tests/reports/ttk_kernel_binary_full_result.csv |
| TTK geir 动态图（真机，-d） | 49 抽样 | 49 PASS | **真实 NPU** | tests/reports/ttk_geir_dyn_batch_result.csv |
| GE IR e2e L0（真机） | 30 条 | 30 PASS（ratio=1.0） | **真实 NPU** | tests/st run.sh --real --all |
| GE 动态维 e2e（真机） | 5 条 | 5 PASS（shape 传播正确 + ratio=1.0） | **真实 NPU** | tests/st/probe/dyn_result.md |
| L2 负向真机（逐条独立进程） | 14 条 | 11 拒绝断言 PASS + 3 框架级定性记录 + 0 失败 | **真实 NPU** | tests/st/probe/negative_result.md |
| probe 探测战役（真机） | 9 条 | 9/9 调用成功、行为已记录并回写 REQUIREMENTS/spec | **真实 NPU** | tests/st/probe/probe_result.md |

## 真机证据映射（st_real_result.json 620 条）

- **L0（30）**：GE IR e2e 真机 30/30（fp16/fp32、全 TilingKey 分支 shape、canndev 基线形态）。
- **L1（576）**：TTK kernel binary-only 真机 571 条（BINARY_MATCH + mere=0.0）+ GE 动态维 e2e 5 条（dyn_*，desc -1 + shape range，一进一出传播 + 精度全对）。
- **L2（14）**：GE 调用级拒绝断言 11 条 PASS（axis 越界/rank9/fp64/int32 均被 RunGraph 拒绝）；3 条框架级行为定性记录（rank0 标量 ×2 —— GE 框架规整绕过算子校验面；BF16 ×1 —— GE 路由到 built-in legacy 实现，实测输出 bf16 正确值 1/√8，非本算子行为面），算子侧校验完备性由 UT 证明（tiling rank∈[1,8] 检查 + CheckDtype 拒绝非 fp16/fp32）。

## 结论

黑盒 620/620 + 白盒 738/738 + UT 72/72 全部通过；真机（NPU）证据覆盖全量黑盒用例（kernel binary 路径 601 + GE e2e 35 + 负向 14 + 探测 9）。三链（Mock/cannsim/NPU）证据一致，无回归。
