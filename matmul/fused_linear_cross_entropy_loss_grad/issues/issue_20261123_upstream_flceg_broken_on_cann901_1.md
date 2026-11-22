# issue_20261123_upstream_flceg_broken_on_cann901_1.md

## 问题标题

库上（origin/master @cb558e80d）fused_linear_cross_entropy_loss_grad 的 ascend950 实现在 CANN 9.0.1 + Ascend950PR_958b 环境下输出系统性损坏（NaN/乱值/漏写），aclnn 仍返回 SUCCESS。

## 现象

- 部署环境：容器 t00951754（cann:9.0.1-950 镜像，x86_64，Ascend950PR_958b），从 cb558e80d 构建（构建产物 vendors md5 858/858 OK）。
- 任何 shape / 两模式（highPerf/memSave）/ mask dtype（uint8 位图、bool 逐元素）/ 单发或重复调用，输出均损坏：
  - `vecbound`（8192/16384/64）wg：**全部偶数行为全 NaN（输出区域未写入）、全部奇数行为 ±1~4 量级乱值**；
  - ig：约半数行 NaN 散布；最小形状（BT=128）HP 输出**全零未写入**、MS 输出 NaN+乱值；
  - `small_hp`（1024/2048/1024）golden 对拍：ig 72% 元素 NaN，wg 恰一半 NaN。
- 我方实现（flceg-a5-redev @d95005321，同环境同设备）同数据 CPU golden 对拍 **max_abs=6.1e-05、mismatch 0**，ST 56 + torch 560 基线 PASS——排除环境不可用。

## 定位证据链

1. plog：SelectBin 按 dtype 签名正确选中二进制（fp16/uint8/int64 → `…_2b13bfe8…_high_performance.o`），tilingKey 100/101 内核正常 launch；tiling .so 为其自身源码编译，自洽。
2. 8 个预编译二进制均含 tilingKey {100,101}；ops-info dtype 注册集完整（bool/uint8 × int64/int32 × fp16/bf16）。
3. **注册缺口（实锤差异）**：cb558e80d 本算子 950 注册为裸 `AddConfig("ascend950")`，缺仓内其余全部 950 matmul 族算子（transpose_batch_mat_mul / mat_mul_v3 / gemm_v3 / batch_mat_mul_v3 / flat_quant / rotate_quant / matmul_emu_split_weight / transpose_quant_batch_mat_mul）均有的 `ExtendCfgInfo("softsync.flag", "true")`。
4. **实验**：给库上 def.cpp 补齐 softsync 注册（仅注册信息，零逻辑改动）重编重装——**输出依旧损坏**（形态相同），softsync 缺口是差异但非充分修复。
5. **环境代际证据**：cb558e80d matmul 族依赖闭包（mat_mul_v3/batch_mat_mul_v3/fused_mat_mul/mat_mul_v2）kernel 在 CANN 9.0.1 bisheng 下**编译即失败**（`cache_ctrl_intf_impl.h: CACHELINE_UB`、`ub_gather_intf_impl.h: vgatherb` 签名缺失）；仓内 `swiglu_hi_f4_quant: CANN 9.0.1 < 9.3.0, skip` 版本门亦旁证代码基线面向更新 CANN 世代（9.2/9.3 weekly）。
6. 推断根因：库上 kernel 形态为 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)` + 跨核计数屏障 + `SetScheduleMode(1)`（批调度，其 tiling 注释自述"950 上 stream 调度可能派发不全导致计数不齐而挂死"）——该形态在 CANN 9.0.1 运行时下核间协作失效（部分核未产出/写出错位），但 aclnn 仍返回 SUCCESS。**需在库上目标 CANN（9.2/9.3 weekly + 对应设备）上复核其本征行为后方可定论是否代码缺陷；本仓按"环境不兼容"记录。**

## 影响

- 库上 vs 我方性能对比的正确性前提在本环境不成立（性能计时本身仍为真实全流水线工作量，MS 耗时随 V 线性等旁证，见 `tests/reports/perf-compare-upstream.md` §2.4）。
- 若库上后续在 950 上发布（面向 CANN 9.0.x 存量环境），该算子将不可用；建议库上补 softsync 注册并复核批调度形态在目标 CANN 的兼容性。

## 复现

```bash
# t00951754（库上 cb558e80d 部署）
cd /home/t00951754/flceg-upstream/ops-nn/matmul/fused_linear_cross_entropy_loss_grad/tests/perf/build-real
./mini_flceg          # 任意 shape 即现 NaN/乱值（tests/perf/mini_flceg.cpp）
./probe_flceg probe_lib.csv ../pdumps_lib   # 单发对拍口径
# 对照（w30038782 我方部署）同工具同数据 → golden 全对
```

- 相关产物：`tests/perf/{mini_flceg.cpp, probe_flceg.cpp, compare_flceg.cpp, probe_input_hashes.txt}`、`tests/reports/perf-compare-upstream.md` §2。
- 库上构建口径：`build_trimmed.sh`（依赖闭包裁剪至本算子，因闭包算子 kernel 在 9.0.1 编译失败；不触碰本算子自身编译路径）。
