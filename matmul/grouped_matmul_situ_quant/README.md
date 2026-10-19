# GroupedMatmulSituQuant（更新：2026-10-19 10:36:36 CST）

更新时间：2026-10-19 10:36:36 CST（Asia/Shanghai）。本轮性能优化尚待 Ascend950 上板复测。

Ascend 950/arch35 融合算子：`MXFP8(E4M3) × MXFP4(E2M1) Grouped Matmul + SituMxQuant`。当前只保留 A5 MX 路线，不再支持历史 `x=INT8` 或将 FP4 预展开为 INT8 的路线。

## 输入输出

| 张量 | 逻辑 shape | dtype / format | 说明 |
| --- | --- | --- | --- |
| `x` | `(M,K)` | FLOAT8_E4M3FN / ND | 按 expert 拼接 |
| `weight` | `(E,K,N)` | FLOAT4_E2M1 / FRACTAL_NZ | 物理 FP4 元素视图 `(E,K/32,N/16,16,32)` |
| `deq_scale` | `(E,N,K/64,2)` | FLOAT8_E8M0 / NCHW | MX scaleB，最后两维等价于 `K/32` |
| `per_token_scale` | `(M,K/64,2)` | FLOAT8_E8M0 / ND | MX scaleA，最后两维等价于 `K/32` |
| `group_list` | `(E,)` | INT64 / ND | `group_list_type=1` 时为每个 expert 的行数 |
| `y` | `(M,N/2)` | FLOAT8_E4M3FN / ND | Situ 后的 MXFP8 结果 |
| `y_scale` | `(M,ceil((N/2)/64),2)` | FLOAT8_E8M0 / ND | 每 32 个 `y` 值一个 scale |

`K` 和 `N` 必须是 64 的倍数；无 bias；支持 `group_list_type=0/1`。Torch 扩展为了兼容某些没有暴露 MX `torch.dtype` 的 torch_npu 版本，允许用 `uint8` 携带原始编码；ACL descriptor 仍然使用真实 MX dtype，不是将计算改成 UINT8。

A5 业务 shape 对应关系：

```text
x              [1539, 3584]
weight storage [28, 112, 384, 16, 32]  # 112=3584/32, 384=6144/16
scaleB         [28, 6144, 56, 2]       # 56=3584/64
scaleA         [1539, 56, 2]
GMM BF16       [1539, 6144]
y              [1539, 3072]
y_scale        [1539, 48, 2]           # 48=3072/64
```

## 执行流与 tiling

单次 mixed AIC/AIV launch，逐个 gate/up 配对块执行（当前 v5）：

```text
  AIV: FP4 weight / scaleB -> ops-tensor prologue -> L1
  AIC: FP8 x / scaleA + L1权重 -> gate/up 两个 L0C 累加区
  交接: prologue drain / UB release -> 单目标 Fixpipe ×64 -> BF16 UB
  AIV: ops-tensor SiTU -> MX quant -> E4M3 y / E8M0 y_scale
  DONE: 本块输出完成后，再开始下一个配对块
```

生产路径使用 ops-tensor 的 epilogue，不 include standalone 算子的私有 kernel。
fusion-local standalone 文件保留但不是本路径入口；未改动其他算子。GMM 搬出先恢复 FP4 展开的
×64 再取 BF16，SiTU/MX 保持已通过版本的逐元素运算顺序、分组和舍入。

ops-tensor 提供设备组件，不自动生成算子的 host tiling。32 AIC、N6144 时：

- 基线源码：baseM256、完整 N6144 重切分得到实际 N192（不等于已读取安装包 tiling）。
- 默认 `GMSQ_TILE_POLICY=aligned`：小 M、全局任务充足且基线宽度可均匀配对时，baseM128 / N192，半宽 H3072 共16个 gate/up 配对块。1539/E28 的实际 M55/54 与基线一致。
- 大 M、极小任务数、不规则基线分块：保留 baseM256 / 半宽重切分；H3072 为32个 N96 配对块。
- `legacy`：强制旧切块，供同包 A/B；`wide`：符合小 M 和任务数条件时试 N256。切换须新进程，三者均为内部调试选项。
- prologue 输入4槽保留，只有此融合实例的展开输出改为2槽，完整 UB 预留181KiB；其他实例默认4槽不变。

权重预处理与 Cube 的 K 片流水存在；SiTU/MX 与下一配对块 Cube 的完整掩盖仍未实现。
当前不落 BF16 GM workspace，也没有阶段间 SyncAll；保留共享 UB 的安全交接。
workspace 为运行时预留16MiB。不能仅凭“融合”保证总时间等于 Cube time。

## 构建和验证

```bash
# 独立自定义算子包：编译、安装并加载环境
bash build.sh --pkg --ops=grouped_matmul_situ_quant,situ_mx_quant --soc=ascend950
./build_out/*.run --install-path=/home/custom
source /home/custom/vendors/custom_nn/bin/set_env.bash

# 安装 Torch 扩展；注意选项是 --force-reinstall
pip install /home/ops-nn/torch_extension --no-deps --force-reinstall

# 编译并运行仓内 ACLNN example。run_example 的 mode/pkg_mode 不能省略；
# 使用安装根目录，包含 eager/cust 两个位置参数。
bash build.sh --run_example grouped_matmul_situ_quant eager cust \
  --vendor_name=/home/custom --soc=ascend950

# host tiling UT
bash build.sh -u --ophost --ops=grouped_matmul_situ_quant \
  --vendor_name=/home/custom --soc=ascend950

# empty expert、M tail、linear_beta=0 等边界精度
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite regression

# 快速业务集：包含 A5 M=1539/E=28 和历史小 shape
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite business

# 一键所有业务 shape，大 shape 需要数 GiB 内存
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite all-business

# 所有边界 + 所有业务 shape
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite all

# 单独验证 A5 shape
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only a5_business_m1539_e28

# 性能
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only a5_business_m1539_e28 --benchmark --warmup 20 --repeats 100
```

Pytest 可设置 `GMSQ_MX_SUITE=regression|business|all-business|all`。精度判定对齐仓内 SituMxQuant 基线：E4M3 输出不超过 1 ULP（相对误差 0.112），E8M0 scale code 差不超过 1。

## 30次性能采样（2026-10-19 10:36:36 CST）

性能脚本默认先对照 CANN GMM + 仓内 SituMxQuant 校验，再做 NPU event 测量；输出新增 mean，
event 时间不等于 msprof kernel Task Duration。指定 `--profile-target gmm|situ|fused|sequential`
时，正确性预检、warmup 后，仅在 MSTX `gmsq_measure` 范围调用目标30次，然后退出，不再运行 event benchmark。
`sequential` 每次包含两个算子。msprof op 支持 MSTX 区间筛选，例如：

```bash
GMSQ_TILE_POLICY=aligned msprof op --mstx=on --mstx-include=gmsq_measure --launch-count=30 \
  python3 matmul/grouped_matmul_situ_quant/tests/perf/benchmark_cann92_single_vs_fused.py \
  --profile-target fused --profile-launches 30
```

具体 CANN9.2 工具参数以服务器 `msprof op --help` 为准；普通 `msprof` 不可直接照搬 `msprof op` 参数。
完整原因、限制、对照和复测步骤见
[2026-10-19性能审计](../../Anotes/sg/1014/2026-10-19_10-35-00_performance_baseline_alignment_v5.md)。
