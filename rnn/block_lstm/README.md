# BlockLstmV2 / BlockLstmGradV2

## 概述

TensorFlow `BlockLSTMV2` / `BlockLSTMGradV2` 的 Ascend C 实现，面向 Ascend 950PR (dav_3510)，fp32。

采用 RegBase 范式的持久递归 kernel：`W_hh^T` 常驻 L1，`h`/`c` 常驻 UB，整个 T 步递归收进一次 launch，全程不落 GM。

## 签名

与 TF `BlockLSTMV2` 逐字一致（从 TF `op_def_registry` 读出）：

```
BlockLstmV2  IN : seq_len_max(int64), x[T,B,I], cs_prev[B,H], h_prev[B,H], w[I+H,4H], wci[H], wcf[H], wco[H], b[4H]
              OUT: i, cs, f, o, ci, co, h    各 [T,B,H]
              ATTR: cell_clip=0.0, use_peephole=false

BlockLstmGradV2  IN : 上面 9 个 + i,cs,f,o,ci,co,h + cs_grad, h_grad    共 18 个
                 OUT: x_grad, cs_prev_grad, h_prev_grad, w_grad, wci_grad, wcf_grad, wco_grad, b_grad
                 ATTR: use_peephole
```

- `wci/wcf/wco` 声明为 REQUIRED（即使 `use_peephole=false`），保持与 TF 输入列表位置一致
- `cell_clip != 0` 和 `use_peephole=true` 被拒绝而非忽略
- `w [I+H, 4H]` 是 TF 融合权重布局：`w[0:I]` 为输入投影操作数，`w[I:]` 为 `W_hh^T`，零拷贝

## 权重布局

```
w[0:I]  是 [I, 4H]  —— 输入投影的操作数
w[I: ]  是 [H, 4H]  —— W_hh 的转置，持久 kernel 要的常驻矩阵
```

## Kernel 三相结构

### 前向 (BlockLstmV2)

| 相 | 内容 | 实现 |
|---|---|---|
| A | 输入投影 `igates = x @ w[0:I] + b` | `proj_impl.h`（自写 GEMM） |
| B | 持久递归 T 步，`W_hh^T` 常驻 L1，h/c 常驻 UB | `fwd_loop_impl.h` |
| C | 散出七个 TF 平面 | kernel 内联 |

### 反向 (BlockLstmGradV2)

| 相 | 内容 | 实现 |
|---|---|---|
| A | 反向递归 -> dG, dh/dcs, db 在 UB 累加 | `blstm_grad_impl.h` |
| B | `dX = dG @ w[0:I]^T` | `blstm_grad_impl.h` |
| C | `dW += xh^T @ dG`（GM 原子加）+ db 落盘 | `blstm_grad_impl.h` |

## 芯片约束

- MIX_AIC_1_2 kernel（1 AIC : 2 AIV）
- 前向 H 上限 128（L0B 64KB 约束）
- 反向 H 上限 168（L1 512KB 约束，`4H^2*4 <= 512KB`）
- 按 batch 行切分，无跨 cluster 依赖（反向 dW/db 除外，走 GM 原子加）
- 编译宏：`-DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2`

## 目录结构

```
rnn/block_lstm_v2/                    前向算子
├── CMakeLists.txt
├── op_host/
│   ├── block_lstm_v2_def.cpp         OpDef + InferShape + TilingFunc
│   └── proj_budget.h                 Phase A 片上预算
├── op_kernel/
│   ├── CMakeLists.txt
│   └── arch35/
│       ├── block_lstm_v2.cpp         Kernel 入口
│       ├── block_lstm_v2_tiling.h    TilingData 结构体
│       ├── proj_impl.h               Phase A 实现
│       └── common/                   共享 helpers
│           ├── cube_helper.h         Cube 侧 (ch::)
│           ├── vec_helper.h          Vector 侧 (vh::)
│           ├── sync_helper.h         跨核同步 (sh::)
│           ├── fwd_loop_impl.h       持久前向递归 (fwd::)
│           ├── bwd_loop_impl.h       持久反向递归
│           ├── fwd_layout.h          前向布局 (fwd::Layout)
│           └── onchip_budget.h       片上容量常量
├── examples/
│   ├── test_aclnn_block_lstm_v2.cpp  aclnn 精度测试
│   └── blstm_oracle.h                CPU 双精度 oracle
└── docs/

rnn/block_lstm_grad_v2/               反向算子
├── CMakeLists.txt
├── op_host/
│   ├── block_lstm_grad_v2_def.cpp    OpDef + InferShape + TilingFunc
│   └── grad_budget.h                 反向 tiling 预算
├── op_kernel/
│   ├── CMakeLists.txt
│   └── arch35/
│       ├── block_lstm_grad_v2.cpp    Kernel 入口
│       ├── block_lstm_grad_v2_tiling.h  TilingData 结构体
│       ├── blstm_grad_impl.h         三相实现
│       └── blstm_grad_layout.h       反向片上预算
└── docs/
```

## 构建

```bash
# 编译前向 + 反向
bash build.sh --pkg --soc=ascend950 --ops=block_lstm_v2,block_lstm_grad_v2

# 或只编译前向
bash build.sh --pkg --soc=ascend950 --ops=block_lstm_v2
```

## 精度

真机 Ascend 950PR, CANN 9.1.0, fp32, 9 个形状全 PASS：

| T B I H | 前向 worst | 反向 worst |
|---|---|---|
| 8 16 32 64 | 2.682e-07 | 3.920e-07 |
| 32 64 128 128 | 1.609e-06 | 9.339e-07 |
| 100 32 256 128 | 2.220e-06 | 8.501e-07 |
| 4 8 16 32 | 1.788e-07 | 2.675e-07 |
| 5 1 16 32 | 1.192e-07 | 3.621e-07 |
| 1 8 16 64 | 1.788e-07 | 4.474e-07 |
| 6 12 24 64 | 2.980e-07 | 6.345e-07 |
| 8 16 32 64 s=5 | 2.682e-07 | 4.249e-07 |
| 8 8 64 128 | 6.557e-07 | 8.376e-07 |
