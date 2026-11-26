# SoftmaxCrossEntropyLoss

分类交叉熵损失算子（兼容 ONNX `SoftmaxCrossEntropyLoss`，op_proto 见 `nn_norm_ops.h:2232`）。
对 `scores` 做数值稳定的 log_softmax 后按 `labels` 收取负对数概率，支持 `weights` 每类加权、
`ignore_index` 样本掩蔽与 `none`/`sum`/`mean` 三种归约；双输出 `loss` + `log_prop`（log 概率，
恒物化，可直接服务反向差分与训练监控/蒸馏）。

**本算子 kernel 由 PyPTO DSL 编写**（`op_kernel/softmax_cross_entropy_loss.py`），host 侧 tiling 为
AscendC 方式，与 kernel 共享 PyPTO 生成的 tiling 布局与 tiling key 位分配。

## 算子接口

| 侧 | 名称 | 形状 | 数据类型 | 说明 |
|---|---|---|---|---|
| 输入 | scores | (D0, ..., Dk-2, C) | FLOAT16 / FLOAT | 未归一化 logits，最后一维为类别维 C，高位维度展平为 N |
| 输入 | labels | (D0, ..., Dk-2) | INT32 / INT64 | 类别索引，取值 [0, C) 或等于 ignore_index |
| 可选输入 | weights | (C,) | 同 scores | 每类权重，缺省不加权 |
| 属性 | ignore_index | - | Int，默认 0 | 被掩蔽的标签值，命中样本 loss 置 0 且不计入归约分母 |
| 属性 | reduction | - | String，默认 "mean" | none / sum / mean；mean 分母为非 ignore 的有效元素数（有 weights 时为 Σ weights[y_i]） |
| 输出 | loss | labels 形状（none）或 (1,) | 同 scores | 归约损失 |
| 输出 | log_prop | 同 scores | 同 scores | log_softmax(scores) |

数值策略：FP16 输入内部 FP32 累加（在线 max 减法 + rescaled log-sum-exp，`s >= 1` 保证 log 安全）；
输出单次收窄回输入 dtype。

## 编译

本算子的编译适配需要 CMake 3.19 或更高版本。算子目录中的
`op_host/softmax_cross_entropy_loss_adapter.py` 在生成本算子的 Python 编译入口后追加
weights 占位处理，使缺省权重也保留空指针参数，与 PyPTO kernel 的固定签名一致。

```bash
source <ascend-toolkit>/set_env.sh
bash build.sh --pkg --ops=softmax_cross_entropy_loss --soc=ascend950
```

## 接入方式

本算子目录下的 `CMakeLists.txt` 以 `ASCEND_COMPUTE_UNIT` 平台门控组织（对齐 pdist 等仓内 PyPTO 算子的
接入方式），仅 ascend950 生效：

```cmake
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950")
    require_pypto_pro(softmax_cross_entropy_loss)
    enable_pypto_kernel(softmax_cross_entropy_loss)
    add_all_modules_sources(OPTYPE softmax_cross_entropy_loss ACLNNTYPE aclnn
                            COMPUTE_UNIT ascend950 TILING_DIR arch35)
else()
    return()  # 非 950 平台本算子无实现，不参与编译
endif()
```

- `require_pypto_pro(<op_name>)`：环境中没有 pypto_pro 时告警并跳过本算子，不会让整个 configure 失败。
- `enable_pypto_kernel(<op_file>)`：configure 阶段对 `op_kernel/softmax_cross_entropy_loss.py` 做 codegen，
  生成 `SoftmaxCrossEntropyLossTiling_tiling.h`（tiling 结构体）、`SoftmaxCrossEntropyLossTilingKey_tilingkey.h`
  （ASCENDC_TPL tiling key 声明）与 `softmax_cross_entropy_loss_pypto_infer.cpp`（`.i` infer 用自包含源码）。
  host tiling 源文件（位于 `op_host/arch35/`）**显式 include** 生成的头文件（顺序：tilingkey 在前，tiling 在后），
  与 kernel 共享同一份 tiling 布局与 tiling key 位分配，无需手写副本；kernel 保留在 `op_kernel/` 根目录，
  `enable_pypto_kernel` 的 codegen 与 opc 交付路径均按根目录定位。
- `ACLNNTYPE aclnn`：aclnn 两段式接口（`aclnnSoftmaxCrossEntropyLossGetWorkspaceSize` / `aclnnSoftmaxCrossEntropyLoss`）
  由构建系统自动生成，无需手写 `op_api` 目录。
- `COMPUTE_UNIT ascend950 TILING_DIR arch35`：tiling 按 arch35 子目录布局收集（`op_host/arch35/*_tiling*.cpp`）；
  平台门控保证非 950 构建不执行 PyPTO codegen、不产生无意义的其它平台产物。

约束：`opFile.value`（def 文件）、`op_kernel/<op_file>.py` 文件名、`enable_pypto_kernel(<op_file>)` 与
`@pl.jit` 函数名四者保持一致，均为 `softmax_cross_entropy_loss`。

## 芯片与 arch

仅注册 `ascend950`；PyPTO kernel 显式指定 `arch="a5"`（与 DAV_3510 匹配）。

## 切分与同步策略

- 行条带切分：`blockDim = min(AIV核数, N)`，每核 grid-stride 处理若干行；每行两遍流式处理
  （第一遍在线 max + rescaled exp 求和得 lse，第二遍写 log_prop 并收取标签位置损失）。
- `reduction != none` 时使用核间同步：每个 AIV 线程将 (loss 偏和, weight 偏和) 两组 FP32 partials 写入
  workspace（运行时按 tiling 申请字节数精确分配并直接传分配基址，partials 从元素偏移 0 开始），
  `bar_all` + `sync_all(AIV_ONLY)` 栅栏后由 0 号 AIV 线程归约出标量 loss。
- blockDim 为 MIX_AIC_1_2 执行组数（每组 1 AIC + 2 AIV），tiling 按物理核上限
  `min(AIC核数, AIV核数/2)` 裁剪，保证 sync_all 核间栅栏所需的全部 block 物理共驻
  （kernel json 的 intercoreSync=1 元数据由 binary 自动携带）。

## 调用说明

| 调用方式 | 调用样例 |
|---|---|
| aclnn 调用 | [test_aclnn_softmax_cross_entropy_loss.cpp](./examples/test_aclnn_softmax_cross_entropy_loss.cpp) |

编译、安装并运行该样例：

```bash
bash build.sh --pkg --soc=ascend950 --ops=softmax_cross_entropy_loss -j16
./build_out/cann-ops-nn-*linux*.run
bash build.sh --run_example softmax_cross_entropy_loss eager cust --vendor_name=custom --soc=ascend950
```

样例内置 float 双精度 golden 对拍（loss 与 log_prop），预期输出 `RESULT: PASS`。
