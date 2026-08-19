# ApplyCamePart3 精度调试总结

## 本次调试信息

- 算子：ApplyCamePart3（Ascend 950 RegBase）
- 日期：2026-08-19
- 环境：CANN 9.0.0，Ascend950PR_9589 V100；GPU 对照为 A100-PCIE-40GB、PyTorch 2.5.1+cu121
- 症状：固定输入三方比较中，104 条 case 有 2 条 FP32 case 的 `sum_u_rc` 不满足“相对 CPU fp64 的 MARE 不劣于 A100 10 倍，或 max-abs 小于精度门限”的标准。

## 1. 根因

1. workspace partial、分片合并和跨核总和均使用普通 FP32 顺序累加，分层归约放大了舍入误差。
2. 统计量先计算 `updatedMoment = beta1 * moment + (1 - beta1) * hatU`，再做
   `hatU - updatedMoment`，会对两个已舍入且接近的 FP32 数产生消减误差。数学等价式
   `beta1 * (hatU - moment)` 在 FP32 下更稳定。

## 2. 最终解决方案

- 在 `op_kernel/arch35/apply_came_part3.h` 中：
  - workspace partial 的向量合并改为 Kahan 补偿累加；
  - tile 间与跨核标量合并改为 Kahan 补偿累加；
  - 保留 NaN 传播语义；
  - 统计量差值改为 `beta1 * (hatU - moment)`，first-moment 输出仍按原公式更新。
- 在 `op_host/arch35/apply_came_part3_tiling.cpp` 中为新增 FP32 compensation buffer 计入 UB 预算。
- 更新 host tiling UT 的 UB factor 期望，并在算子 CMake 中保证 scoped host-UT 链接 arch35 tiling 注册。

## 3. 调试过程

1. 使用原始 NPU dump 固定全部输入，并在 `gpu-20102` 上生成 416 个 A100 输出。
2. 初始三方报告为 102/104 case、414/416 output 通过；失败稳定复现于：
   - `ApplyCamePart3_perf_s21_v4_float32_g0_m0`，shape 129x127；
   - `ApplyCamePart3_perf_s23_v6_float32_g0_m1`，shape 64x1024。
3. 第一版仅补偿分层归约：第一条通过，第二条仍失败。
4. 对第二条逐阶段 FP32 仿真后确认主要误差来自差值形成；改用数学等价式后，两条最小回归及三方比较均通过。
5. 从空 build 目录重新构建 release 包、安装至隔离 OPP，再固定输入串行回放全量 104 条。
6. host-UT 首次运行在公共执行器处空函数崩溃。GDB backtrace 证明 scoped UT 未链接 arch35 tiling 注册；补齐本算子测试链接后标准命令 8/8 通过。

## 4. 验证结果

- fresh package：构建成功；包内 `apply_came_part3.h` 与工作树逐字节一致。
- 输入一致性：最终回放的 676 个 `.npy` 输入文件与原始 NPU 输入逐字节一致，0 缺失、0 不一致。
- TTK 3.0.0（rev `ac745b3`），release-only、`--pc 1`、warmup 0、run 1：
  - 104/104 case PASS，0 FAIL，0 SKIP/NA；
  - 416/416 输出槽 PASS；
  - 520/520 memory/OOB 检查 OK。
- CPU fp64 / Ascend / A100 三方严格报告：104/104 case、416/416 output PASS；407 个输出直接满足误差比不超过 10，另 9 个满足对应 max-abs 门限。
- 覆盖：FP32 35 条、BF16 35 条、FP16 34 条；13 种 shape；global shape 有/无各 52 条；first moment 开/关各 52 条，四种可选分支组合各 26 条。
- 两条原失败 case 的 `sum_u_rc`：
  - 129x127：NPU/GPU MARE 比为 1，NPU max-abs `4.42074015155e-05`；
  - 64x1024：NPU/GPU MARE 比为 1，NPU max-abs `3.44238042089e-05`。
- 标准 host-UT：`bash build.sh -u --ophost --ops=apply_came_part3 --ut_mode=fast -j32`，8/8 PASS。

最终证据目录：`/tmp/apply_came_part3_precision_closure_final_20260819_1422`。

## 5. 文档、工具和 Skill 改进建议

- TTK 的 `--dump` 在目标目录不存在时会静默形成无有效 dump 的测试结果，建议在工作流中明确要求预创建并校验 dump 文件数。
- 三方比较不能只看 MARE 比值：当 GPU MARE 为 0 时比值会非常大，需要保留 max-abs 兜底并同时报告特殊值一致性。
- `ascendc-precision-debug` 可增加“数学等价变换消除 cancellation”和“固定输入 CPU/NPU/GPU 三方门限”的快速分支。
- scoped host-UT 遇到 `DISABLE_IN_OPP TRUE` 时可能不链接 tiling 注册，公共执行器在调用前也未校验 `functionStruct->tiling`；建议框架增加空指针断言并统一收录架构 tiling 源。

## 6. 可复用经验

- 对优化器中的 `hat - (beta * moment + (1 - beta) * hat)`，优先评估等价式 `beta * (hat - moment)`，它能避免两个接近的已舍入数相减。
- 分层 FP32 reduction 需要同时检查 tile 内、tile 间、workspace partial 和跨核四个累加层级；只修最后一层未必能消除偏差。
- 精度修复必须使用原始输入 bitwise replay，并以 fresh release 包和隔离 OPP 验证，避免把随机输入变化或旧二进制误认为修复效果。
