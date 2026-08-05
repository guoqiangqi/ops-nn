# l2norm_gated（带门控权重的 RMS/LayerNorm）

将 Triton 算子 `vllm_ascend/ops/triton/layernorm_gated.py` 的 `layer_norm_fwd_npu`
迁移为 AscendC 单算子，参考 `x_ops/src/attention/x_chunk_gated_delta_rule/op_kernel/
x_chunk_gated_delta_rule_l2norm.h` 的 GM→UB→GM 流水与多核按行切分方式实现。

> 目录 `l2norm_gated/` 为**新增**，未修改任何参考算子源码（仅向共享的
> `torch_ops_extension` 注册文件**追加**了本算子的 schema/import 行）。

## 语义（对齐 Triton）

输入 `x`（flatten 为 2D `[M, N]`）、`weight [N]`、可选 `bias [N]`、可选门控 `z [M, N]`；
输出 `y [M, N]`（与 `x` 同 dtype）。属性：`eps`、`group_size`（默认 `-1`=N，单组）、
`norm_before_gate`（默认 `False`=pre-gate）、`is_rms_norm`（默认 `True`）。

```
gate = z * sigmoid(z)
# pre-gate(normBeforeGate=False, 默认)：先 x <- x*gate 再归一化
# post-gate(normBeforeGate=True)：归一化+weight 后再 y <- y*gate
RMSNorm : rstd = 1/sqrt( sum(x²)/groupSize + eps );  x_hat = x * rstd
LayerNorm: mean = sum(x)/groupSize; var = sum((x-mean)²)/groupSize; x_hat = (x-mean)/sqrt(var+eps)
y = x_hat * weight (+ bias)
```
> 注：算子虽名为 l2norm_gated（沿用参考实现的代码结构），但数值上做 RMS/LayerNorm
> （var = sum/N + eps），而非参考实现的 L2 归一化（不除以 N）。这是为对齐 Triton golden。

## 目录结构

```
l2norm_gated/
├── CMakeLists.txt
├── op_host/
│   ├── l2norm_gated_def.cpp        # OpDef + OP_ADD
│   ├── l2norm_gated_proto.cpp      # InferShape/DataType（y 同 x）
│   ├── l2norm_gated_tiling.h
│   └── l2norm_gated_tiling.cpp     # 行切分 tileRows 推导、SetBlockDim、memcpy_s
├── op_kernel/
│   ├── l2norm_gated_utils.h
│   ├── l2norm_gated_tiling_data.h
│   ├── l2norm_gated.h              # L2normGated<lowType> 类（核心流水）
│   └── l2norm_gated.cpp            # extern "C" __global__ __aicore__ 入口（AIV_ONLY）
└── tests/
    ├── test_functional.py
    ├── verify_accuracy.py            # Triton layer_norm_fwd_npu 为 golden
    └── run_verify.sh
```

torch 绑定（追加到共享文件，非本目录）：
- `torch_ops_extension/xops/csrc/ops_def_registration.cpp`：新增 `m.def(...)`
- `torch_ops_extension/xops/csrc/npu_l2norm_gated.cpp`：`EXEC_NPU_CMD_V1(aclnnL2normGated, ...)`
- `torch_ops_extension/xops/converter/npu_l2norm_gated.py`：`torchair.ge.custom_op("L2normGated", ...)`
- `torch_ops_extension/xops/__init__.py`：新增 import

## 关键 AscendC 用法（已与代码库内核对齐）

- 行内归约：`ReduceSum<float, Pattern::Reduce::AR, true>(rstd, xSq, {numRows, groupSize}, true)`
- rstd/mean 跨列广播回 2D：`BroadCast<float, BROADCAST_AXIS=2, 1>(dst, src, {R,W}, {R,1})`（展开末维）
- weight 跨行广播：`BroadCast<float, BROADCAST_AXIS=2, 0>(dst, src, {R,W}, {1,W})`（展开首维）
- rsqrt：`Rsqrt` + `Mul`（方案3 优化：原 `Sqrt`+`Div` 替换为 `Rsqrt`+`Mul`，乘法比除法快）
- 门控：`Silu` 单指令融合（方案3 优化：原 `Sigmoid`+`Mul` 替换为 `Silu` API，减少 VEC 指令数）
- Cast：bf16/fp16→fp32 用 `CAST_NONE`；fp32→bf16 用 `CAST_RINT`；fp32→fp16 用 `CAST_NONE`

## 约束与限制

- `group_size` 必须整除 `N` 且为 16 的倍数（典型 hidden_size 均满足）。
- 输入 `x/weight/z/bias` 最后一维需连续（adapter 已 `.contiguous()`）。
- dtype 仅 bf16/fp16；fp32 未支持（D6）。
- 多核按行切分，纯 vector（`KERNEL_TYPE_AIV_ONLY`）。

## 构建与运行

前置：已 source CANN `setenv.bash`，已安装 `torch` / `torch_npu`，NPU 可见。

```bash
cd <x_ops_root>
bash build.sh -n l2norm_gated -c ascend910b           # 构建 CANN 算子库（产出 kernel .o + REG_INFO）
bash build/xops_aarch64.run --quiet --install-path=/usr/local/Ascend/cann-9.1.0/opp
source /usr/local/Ascend/cann-9.1.0/opp/vendors/xops/bin/set_env.bash
bash torch_ops_extension/build_and_install.sh           # 构建并安装 torch 扩展
cd src/norm/l2norm_gated/tests
python3 test_functional.py                               # 功能验证
python3 verify_accuracy.py --tolerance 2e-2              # 精度验证（PyTorch 参考 golden，bf16 现实阈值）
python3 verify_accuracy.py --tolerance 1e-3 --triton-golden   # 小 shape 用 Triton golden 交叉校验
# 或一键：bash run_verify.sh
```
