# SingleLayerLstm

## 支持范围

仅注册 Ascend 950（`ascend950`）。内部算子执行单层、单方向 LSTM；多层、布局转换和物理维度补齐由公共 `aclnnLSTM` 编排。

公共 950 路径接受 FP32、FP16、BF16，支持 time-first / batch-first、可选 bias、多层和 train / eval；要求单向、dropout=0、非 packed 输入。未支持的组合明确报错，不回落到 DynamicRNN。

## 计算与张量契约

门序为 `ifjo`：

```text
[i_hat, f_hat, j_hat, o_hat] = concat(x_t, h_prev) @ w + b
i = sigmoid(i_hat); f = sigmoid(f_hat); j = tanh(j_hat); o = sigmoid(o_hat)
c = f * c_prev + i * j
h = o * tanh(c)
```

| 张量 | 内部形状 | dtype |
| --- | --- | --- |
| x | [T,B,I] | 与 w 相同 |
| w | [I+H,4H]，输入权重在前、循环权重在后 | FP32 / FP16 / BF16 |
| b | [4H]，input bias；未传 bias_hh 时为融合 bias | 与 w 相同 |
| bias_hh（可选） | [4H]，hidden bias | 与 w 相同 |
| init_h、init_c | [B,H] | 与 w 相同 |
| y | [T,B,H] | 与 w 相同 |
| output_h、output_c、i、j、f、o、tanhc | 各为 [T,B,H] | 与 w 相同 |

所有浮点 IO 使用同一声明类型，整数 `seq_length` 除外。kernel 在私有 workspace 中拓宽 x、w、b，以 FP32 进行输入投影和递推，写出八个输出时收窄。跨层和跨正反向传递的状态不保留 FP32 副本。

公共 API 分别传入两份原始 bias，kernel 在私有 FP32 workspace 中相加，避免融合后转回 FP16/BF16 的额外舍入或溢出。省略 bias_hh 的内部调用仍使用 b 作为融合 bias；该可选输入不改变输出及保存状态的 dtype。

内部 I/H 按 8 元素补齐。公共 API 保留逻辑尺寸，按门分别补齐权重，最终切片回公开形状。I=0 仍有非空递推；B=0/H=0 的公开结果为空。不能用输入 `IsEmpty()` 把 I=0 当成无需计算。

## 实现

```text
aclnnLSTM
  → dynamic_rnn/op_api/lstm_single_layer_adapter.h
  → l0op::SingleLayerLstm
  → op_kernel/arch35/single_layer_lstm.cpp
```

kernel 依次完成输入投影、全时间轴递推、输出散布。片上布局由 host/device 共用；权重和状态是否常驻取决于预算，不保证全形状都不访问 GM。长 K 归约使用分段补偿累加，分块会影响浮点加法顺序。

内部只接受 `direction=UNIDIRECTIONAL`、`gate_order=ifjo`。可选的标量 `seq_length` 表示最大有效步数，尾部输出置零，不等同于 packed sequence。

反向由公共 `aclnnLstmBackward → l0op::SingleLayerLstmGrad` 完成，消费相同声明类型的保存状态；其 950 kernel、类型配置与旧架构入口分开维护。

## 测试

- `tests/ut/op_host`：形状推导、tiling 与片上预算。
- `tests/ut/op_kernel`：现有 CPU 模拟测试；projection-only 构建不代表完整递推数值验证。
- `tests/st/golden.py`：TTK 正向参考；同目录 CSV 包含 500 条精度用例与 40 条独立拒绝用例。
- Grad 的 API UT 在 `single_layer_lstm_grad/tests/ut/op_api`；host stub 只验证规划和契约，不能证明设备 kernel 已执行。

CSV 使用 `npu_vf_testkits.lstm` 入口，运行前需安装该 Python 包。NPU 测试调用链为 `torch.ops → aclnnLSTM → l0op → packaged kernel`；golden 是 CPU FP64，CUDA 参考使用相同声明 dtype，允许 TF32，不限定 cuDNN。H=0 明确切换到 CUDA ATen 并记录提示。

将 `tests/st` 作为 TTK 自定义 spec 路径。输入先按 CSV 声明 dtype 舍入，再拓宽到 FP64；拒绝用例不纳入精度分母。反向用例及参考位于 `single_layer_lstm_grad/tests/st`。
