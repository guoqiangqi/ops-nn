# SwigluGatedMlp（方案三 · 零拷贝真融合）

融合算子：`gate_proj + up_proj + SiLU + Mul`（SwiGLU 门控 MLP 前向）。

```
[gate | up] = x @ weight (+ bias)     # x:[M,K], weight:[K,2N]
y = SiLU(gate) * up                    # [M,N], SiLU(g)=g*sigmoid(g)
```

本目录是**方案三**实现：gate / up 两路 matmul 的输出块在 `L0C→UB` 内**同块驻留**并就地完成 SwiGLU，**不把 `[M,2N]` 中间结果落回 HBM**。相对方案一（GM 暂存 `[M,2N]` + 向量二次读写）省去一次 HBM 往返，是性能目标实现。

## 目录结构

```
swiglu_gated_mlp/
├── op_host/
│   ├── swiglu_gated_mlp_def.cpp          # 原型定义 (x, weight, bias?, attr transpose_weight)
│   ├── swiglu_gated_mlp_infershape.cpp   # y=[M,N], N=2N/2
│   ├── swiglu_gated_mlp_tiling.h         # TilingData: 块尺寸 baseM/baseN + 单边 TCubeTiling
│   ├── swiglu_gated_mlp_tiling.cpp       # 单边[M,N,K] matmul tiling + N 轴分块, workspace 仅系统
│   └── config/ascend910b/swiglu_gated_mlp_binary.json
├── op_kernel/
│   ├── swiglu_gated_mlp.cpp              # 入口: 双 matmul 对象注册 + 按 TilingKey 分发
│   └── swiglu_gated_mlp_impl.hpp         # 双 matmul (mmGate/mmUp) + GetTensorC->UB + SwiGLU
├── op_graph/swiglu_gated_mlp_proto.h
├── examples/test_aclnn_swiglu_gated_mlp.cpp
├── docs/aclnnSwigluGatedMlp.md
└── tests/                                # UT + numpy golden (与打包GEMM+SwiGlu基线对齐)
```

## 方案三实现要点

1. **双 matmul 对象**：`mmGate`、`mmUp` 共享激活 `A=x`，分别取 `weight` 的 gate 列段 `[0,N)` 与 up 列段 `[N,2N)`。通过 `REGIST_MATMUL_OBJ(..., op.mmGate, &mmTiling, op.mmUp, &mmTiling)` 一次注册两路（仓内 `rnn/dynamic_rnn` 的 LSTM 即用双 matmul 对象）。
2. **打包权重寻址**：`SetOrgShape(M, 2N, K, K, N)` —— 第 2 参给 B 的列 stride `2N`，第 5 参给 C 的列 stride `N`，二者解耦后即可在同一 `[K,2N]` 缓冲上分别寻址 gate/up 子块（`SetTensorB(wGm[nOff])` 与 `SetTensorB(wGm[N+nOff])`）。
3. **N 轴分块 + 同块驻留**：按输出块 `[baseM × baseN]` 遍历，每块对 gate/up 各 `Iterate()` 一次，`GetTensorC` 把 L0C 结果搬到 UB 的 `gateUb`/`upUb`（两路同块同时在 UB），就地 `Sigmoid→Mul→Mul` 得 `SiLU(gate)*up`，再直接 `DataCopyPad` 写 `y`（目的行间隔 N）。
4. **无 `[M,2N]` 中间**：workspace 仅 `GetLibApiWorkSpaceSize()`。
5. **块到核映射**：`totalBlockCnt = ceil(M/baseM)*ceil(N/baseN)`，在 cube 核间按 `b % usedCoreNum == blockIdx` 轮转。

## 编译 / 安装 / 测试

放入 ops-nn 仓（建议 `matmul/swiglu_gated_mlp/`），然后：

```bash
cd <ops-nn>
rm -rf build output build_out
bash build.sh --pkg --soc=ascend910b --ops=swiglu_gated_mlp
cd build && make package
<...>/build_out/cann-ops-nn-custom-linux.aarch64.run     # 安装自定义包
# UT
pip3 install -r tests/requirements.txt
bash build.sh -u --ops=swiglu_gated_mlp
```

精度基准：用「打包权重一次 `aclnnMatmul` + `aclnnSwiGlu(dim=-1)`」产出 golden 与本算子对齐。`tests/assets_golden.py` 的 numpy 参考已自检与该基线 max abs err = 0。

## 需要在真机环境核对/调优的点（方案三特有）

1. **L0/L1 预算**：双 matmul 对象会占用两份 L0A/L0B/L1。若 `mmGate`+`mmUp` 同时驻留超出 L0/L1，需调小 `baseN`/`baseK` 或用 `SetFixSplit`，必要时改为「单对象顺序算 gate 再算 up + 一块 UB 暂存 gate」的折中。
2. **UB 预算**：epilogue 每块需 `gate+up+sig`(3×fp32) + `y`(xType) = `(12+sizeof(xType))*baseM*baseN`，必须 ≤ UB。tiling 里已对超限打 `OP_LOGW`，真机据此收缩 `baseN`。
3. **`SetOrgShape` 第 5 参语义**：不同 CANN 版本 `SetOrgShape` 的重载/第 5 参（C 的 orgN）行为需以头文件为准；若该重载不可用，改为「gate/up 各用一份独立 `[K,N]` 连续权重」或自定义 B 的 `layout`。
4. **`GetTensorC`→UB 同步**：`GetTensorC(localUb)` 后到 `Sigmoid` 之间的 cube→vector 依赖，确认是否需要显式 `SetFlag/WaitFlag`（高阶 API 通常已处理）。
5. **尾块 UB 行 stride**：`GetTensorC` 写入 UB 时尾块（`curN<baseN`）是否按 `curN` 紧密排布或按 `baseN` 对齐，决定 epilogue 是否要按行 stride 处理；本参考按紧密排布处理。
6. **fp32 路径**：fp32 matmul 需确认 `cubeMathType`（如 `KEEP_DTYPE`/`MATMUL_PRECISION`）及对应精度模式。
7. **`REGIST_MATMUL_OBJ` 双对象签名 / 最后一参 `&`**：按目标 CANN 版本报错调整（`&tilingData.mmTiling` 或值传递）。
8. **`*_binary.json` 的 `bin_filename`**：示例为占位名，按编译产物或交由 build 流程生成。

## 与方案一的关系

方案一（GM 暂存 `[M,2N]` + `SyncAll` + 向量二次处理）实现更稳、最易跑通，建议先用方案一产出精度基线，再切到本方案三对齐精度与性能。仓内 `matmul/fused_quant_mat_mul` 的 `fused_quant_matmul_swiglu` 是「matmul+swiglu」融合（量化版）的现成参考，`matmul/mat_mul_v3` 的 `MatmulBaseKernel`（`Iterate()`+`GetTensorC`）是 L0C→UB epilogue 的范式来源。
