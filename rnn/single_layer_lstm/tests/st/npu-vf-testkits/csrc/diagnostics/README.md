# 显式诊断工具，不是第二套验收实现

默认 `aclnn` 构建完全不编译本目录。仅 `--backend=l0op` 或
`--backend=raw_diagnostic` 选择它；不允许在 ACLNN 失败后切换过来报 PASS。

| 文件/目录 | 实际职责 | 未覆盖的生产边界 |
| --- | --- | --- |
| `lstm_diagnostic.cpp` | VF 参数整理、padding、bias 融合、逐层组合、autograd/测试命名空间注册 | 公共 ACLNN 的同类逻辑及上游 op-plugin dispatch |
| `lstm_l0.{h,cpp}` | 已整理输入 → 生产 L0/executor；仅诊断正向 | 公共 ACLNN 入参/多层处理；C++ ABI 必须匹配 |
| `tiling/` | gert-free host planner，复用生产预算/布局头 | 生产 gert tiling 入口；共享头不证明两路径等价 |
| `direct_launch/lstm_launch_*.cpp`、`lstm_launch.inc` | 按 DTYPE_W include 生产 forward 源码，提供改名入口、GM tiling 读取和 host `<<<>>>` 调用 | OPP 注册、框架 tiling、packaged binary 选择 |
| `direct_launch/lstm_grad_launch.cpp` | 自有小型 device entry 实例化生产 backward 类，再由 host 下发 | 生产 backward entry 的 tiling-key dispatch 和公共 API |

这里没有生产 LSTM 数学实现的拷贝，但仍有独立的测试参数整理和 planner；
这正是它们必须与默认验收隔离的原因。
生产源码由顶层 `SLL_ROOT` 指向 `rnn/single_layer_lstm`，
反向类来自同级 `rnn/single_layer_lstm_grad`。

`direct_launch/` **不是纯 device 目录**：`<<<>>>` 是 host 调用，
`__global__ __aicore__` 是 device entry，bisheng 以 `-xasc` 编译同一 TU 的两部分。
同源 kernel 不意味着与 OPP 产物相同，也不意味着公共 API 已覆盖。

## 诊断能力与限制

- 正向有 FP32 / FP16 / BF16、单层/多层及两种 `batch_first` 布局。
  层间沿用 FP32 保存态，对外输出回到用例 dtype；bias、x 和七个保存输出为 FP32，
  `DTYPE_W` 描述 w、初始 h/c 和 y 的 dtype。
- 默认补齐将 I/H 补到 8 的倍数，逻辑 I=0 使用零填充输入。
  物理尺寸与逻辑 I/H 分别保留；实际 launch 数应查 trace，不从层数推断。
- 两种诊断 backend 的 backward 都经 raw launcher，不经过公共 backward API。
  FP32 / FP16 / BF16 梯度实例和 autograd 节点存在，planner 按 UB 预算搜索分块；
  **源码能力不等于已验证：本轮范围仍为 500 条正向及相关单测，不含 backward。**
- 不提供 packed `lstm.data`、seq_length 掩码或双向组合；
  要求 `has_biases=True`、`dropout=0`，超预算/非法组合报错，不静默 fallback。

这些是诊断源码的能力说明，不是默认 ACLNN 支持或通过率声明。
