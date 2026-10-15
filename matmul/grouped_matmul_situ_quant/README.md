# GroupedMatmulSituQuant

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

单次 mixed AIC/AIV launch 分两段：

```text
Stage 1（ops-tensor MX GMM 组件）
  AIV: FP4 weight + E8M0 scaleB -> tile-local prologue -> L1
  AIC: FP8 x + E8M0 scaleA -> MX MMAD -> BF16 workspace
  组件内部用 ready/free flag、4 个 UB slot 和 L1 ping-pong 做 AIV/AIC 流水

AscendC::SyncAll()

Stage 2（融合目录内的 A5 SituMxQuant 等价实现）
  BF16 -> Situ -> 每 32 值共享指数 -> E4M3 y + E8M0 y_scale
```

Stage 2 的 RegBase 计算代码与 `quant/situ_mx_quant` A5 基线逐行对齐，但源码保存在本算子的
`op_kernel/arch35/gmsq_situ_mx_quant_*.h`。这是构建边界要求：每个算子只打包自己的
`op_kernel`，不能 include 另一个算子的私有 `op_kernel` 路径。该本地化不增加额外 launch，
也不改变设备端指令序列。

ops-tensor 组件负责设备端 scheduler、weight prologue、MMAD 和同步，但不生成算子的 host tiling DTO。因此本算子的 host tiling 必须显式对齐 A5 单算子：

- GMM 固定 `baseM=256`；
- N 主块为 256，尾块在可能时保持 128–256，并结合 AIC 数和 expert 数重切分；
- `N=6144` 且有 32 个 AIC 时，分成 32 个 `N=192` 任务；
- SituMxQuant 按单算子的 `M×N` AIV 网格和 `1×256` UB 基本块分工。

Stage 1 内部实现了 Cube/Vector 流水掩盖；Stage 1 和 Stage 2 之间仍有全核屏障，因而还不是 GMM 与 SituMxQuant 的 tile 级跨阶段流水。融合版仍需要 `M*N*sizeof(BF16)` 作为两阶段之间的 workspace。

## 构建和验证

```bash
# 独立自定义算子包：编译、安装并加载环境
bash build.sh --pkg --ops=grouped_matmul_situ_quant --soc=ascend950
./build_out/*.run --install-path=/home/custom
source /home/custom/vendors/custom_nn/bin/set_env.bash

# 安装 Torch 扩展；注意选项是 --force-reinstall
pip install /home/ops-nn/torch_extension --no-deps --force-reinstall

# 编译并运行仓内 ACLNN example。run_example 的 mode/pkg_mode 不能省略；
# --vendor_name 接受 vendor 名，不是安装目录。
bash build.sh --run_example grouped_matmul_situ_quant eager cust \
  --vendor_name=custom --soc=ascend950

# host tiling UT
bash build.sh -u --ophost --ops=grouped_matmul_situ_quant \
  --vendor_name=custom --soc=ascend950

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
