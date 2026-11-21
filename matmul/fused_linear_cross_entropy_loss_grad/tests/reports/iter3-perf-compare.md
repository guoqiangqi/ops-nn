# fused_linear_cross_entropy_loss_grad 迭代三性能对比（cb 256→1024 tile 扩满）

- **任务**: PLAN.md `iterations[3].wave1.a1_main` —— 性能优化落地（tile 扩满）
- **改动**: host tiling `VEC_V_TILE_MAX` 256 → **1024**（`op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp`）；kernel 侧无代码改动（tile 参数经 tiling 数据下发）。Vector 段 UB 峰值 51KB → **196.4KB**（≤ 248KB，DESIGN §3.10）
- **运行环境**: **NPU**（docker 容器 w30038782，Ascend950PR_958b，CANN 9.0.1 x86_64）
- **测量口径**: aclnn 两段式端到端（`GetWorkspaceSize + Call + SynchronizeStream`），每 shape warmup 3 + 连续 10 轮，取中位数（min/mean/max 备查）；测量程序 `tests/perf/perf_aclnn_flceg.cpp`
- **对比基线**: 迭代二验收版（flceg-a5-redev @f948f8a0f，vendors 部署 417/417 md5 对账一致）= BEFORE；本迭代重编 .run → 官方安装器安装 → 417/417 md5 对账一致 = AFTER
- **日期**: 2026-11-21

## 1. 优化前后耗时（NPU 实测，10 轮中位数，ms）

| case | shape（BT/V/H） | 模式 | BEFORE（cb=256） | AFTER（cb=1024） | Δ 中位数 |
|---|---|---|---|---|---|
| hp_big | 8192/16384/4096 | highPerf | 9.4728 | 9.2257 | **−2.61%** |
| ms_big | 8192/16384/4096 | memSave | 17.3858 | 16.9867 | **−2.29%** |
| hp_vecbound | 8192/16384/64 | highPerf | 1.7700 | 1.5255 | **−13.81%** |
| hp_mid | 4096/4096/2048 | highPerf | 0.5650 | 0.5313 | **−5.97%** |
| hp_small | 1024/2048/1024 | highPerf | 0.0773 | 0.0704 | **−8.93%** |

- 原始数据：`tests/perf/perf_flceg_before.csv` / `tests/perf/perf_flceg_after.csv`（归档副本；轮次明细见容器 `tests/perf/build-real/perf_flceg_*.csv` 与运行输出）
- 每例 10 轮 min–max 离散 <1%（hp_small 均值受 1 次离群影响，中位数稳健）；轮次明细见容器日志

## 2. 结论

1. **cb=1024 tile 扩满全 shape 正收益**：Vector 主导形态（hp_vecbound，H=64 使双 GEMM 占比最小）**−13.8%**，与穿刺 tile 扫描方向一致（幅度介于穿刺 DB 全工作量口径 −3.2% 与其 SB 口径 −13.8% 之间——主线串行消费形态的实际落点，实测即准绳）；典型画像（BT=8192/V=16384/H=4096）双模式 **−2.3%~−2.6%**（Vector 段占端到端比重小，GEMM 主导）；常规 BT 形态 −6.0%/−8.9%。
2. **改动不引入数值回归**：cb 仅改变 Vector 段 tile 遍历粒度，数值链不变；ST 21 条迭代二基线用例输出与迭代二验收轮 **逐字节一致**（matched/max_abs 指纹 md5 `510e578f…` 相同），全量 52/52 PASS。
3. **未采纳项留痕**（按实证依据，见 issue_20261121_probe_sb_missing_copy_1 与 DESIGN §3.9/§4.2 修订）：
   - **双缓冲预取流水**：穿刺"DB 劣化 2.1×"对比因 SB 组缺拷贝**无效**；主线本为串行消费（TQue 双槽仅 MTE3 排空余量），未引入流水机制——无正向实证收益；
   - **Vector 段 RegBase 替换**：穿刺 A/B 同配置对比有效——B1 同构 +14~31%、B2 融合持平，MemBase 定稿（DESIGN §3.1）；
   - **GEMM 任务映射**：复核主线 ProcessDualGemm/ProcessFwdWave/ProcessHighPerf 均已是轮转分块（`t += aivStride`），与穿刺"统一任务池连续分块劣化 +55.2%、轮转零失衡"结论一致，**保持不动**；
   - 扩列（cb=2048）：穿刺全工作量口径无收益（0.6571 vs 0.6606ms 持平），不采纳。

## 3. 采信口径说明（迭代三复核更正）

本对比的 tile 依据按穿刺**全工作量口径**采信（DB 预取链完整拷贝数据：16×512→16×1024 提速 ~3.2%）；穿刺 SB 计时组存在列块拷贝缺失（只拷 1/colCnt，`issue_20261121_probe_sb_missing_copy_1`，NPU 复现 matched_ratio=0.7075），其"提速 13.8%/DB 劣化 2.1×"数字无效。主线实测为本报告表 1，为最终裁定数据。

## 4. 复现

```bash
# 容器内（算子包已按被测版本安装并 source set_env）
cd /home/w30038782/flceg/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/tests/perf
bash run.sh before   # cb=256 基线包 → perf_flceg_before.csv
bash run.sh after    # cb=1024 新包   → perf_flceg_after.csv
```
