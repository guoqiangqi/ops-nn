# ConfidenceHeadFused

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| Ascend 350 | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

融合置信度头的特征投影与激活。hidden 和可选 markov_emb 在最后一维逻辑拼接，与一维 weight 做 GEMV，再加可选 bias[N]，经 temperature 缩放、clamp 和 Sigmoid 后输出 FP32 置信度。

```text
features = cat([hidden, markov_emb], dim=-1)  # markov_emb 缺省时 features=hidden
z = features @ weight + bias                # bias 缺省时为 0，按 N 在 batch 间广播
T_eff = 1 if temperature is None or temperature[0] == 0 else temperature[0]
u = -z / T_eff                             # +0/-0 均按温度 1 计算
L = FP32(clamp_low) if clamp_low is not None else -CLAMP_LIMIT
H = FP32(clamp_high) if clamp_high is not None else CLAMP_LIMIT
if L != -CLAMP_LIMIT: u = max(u, L)
if H != CLAMP_LIMIT: u = min(u, H)
out = 1 / (1 + exp(u))
```

`CLAMP_LIMIT = FP32(INT32_MAX) = 2147483648.0`。未传入的上下限分别用 `-CLAMP_LIMIT`、`CLAMP_LIMIT` 表示，跳过对应截断；显式传入相同约定值也跳过该侧，显式传入 0 则正常截断。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| hidden | 输入 | [N,K1] 或 [B,N,K1]。 | FLOAT16、BFLOAT16 | ND；三维支持 NCL |
| weight | 输入 | [K1+K2]；与 hidden 同类型。 | FLOAT16、BFLOAT16 | ND |
| markov_emb | 可选输入 | [N,K2] 或 [B,N,K2]；rank、前导维和类型与 hidden 一致。 | FLOAT16、BFLOAT16 | ND；三维支持 NCL |
| temperature | 可选输入 | [1] Tensor；缺省或值为 +0/-0 时按 1 计算，其他值使用当前值。 | FLOAT32 | ND |
| bias | 可选输入 | [N]，在所有 batch 之间广播。 | FLOAT32 | ND |
| clamp_low | 可选属性 | 指数输入下限；未传入时不做下限截断，ACLNN/Torch 传 Scalar。 | Float | - |
| clamp_high | 可选属性 | 指数输入上限；未传入时不做上限截断，ACLNN/Torch 传 Scalar。 | Float | - |
| out | 输出 | [N] 或 [B,N]。 | FLOAT32 | ND |

## 约束说明

hidden 和 markov_emb 的三维输入支持 ND、NCL，两者可分别选择格式；二维输入及其他 Tensor 仅支持 ND。ACLNN 在调用内部算子前统一为 ND，shape 和维度含义不变，Torch 使用公共 Tensor 转换逻辑。

不支持混合 FP16/BF16 特征、FP32 特征、二维 bias 或 batched weight。各维度、B*N 和 K1+K2 须在 UINT32 范围内，非空 GEMV 还受 weight 全量驻留 L1 的容量约束。K1+K2=0 时保留后处理，B=0 或 N=0 时输出为空。temperature 缺省或当前值为 +0/-0 时按 1 计算，其他值（含负值）按当前值计算，不修改输入 Tensor。ACLNN、Torch 和 Tiling 仅检查 temperature 的类型、形状等元数据，不在 Host 读取温度数值；非空计算由 Kernel 从 GM 读取并处理当前值，空输出不读取其数值。完整边界和接口约束见 [aclnnConfidenceHeadFused](docs/aclnnConfidenceHeadFused.md)。

## 调用方式

- ACLNN：[aclnnConfidenceHeadFused](docs/aclnnConfidenceHeadFused.md) 两段式接口。
- Torch：[confidence_head_fused](docs/torchapi_confidence_head_fused.md)，也可调用 `torch.ops.cann_ops_nn.confidence_head_fused`。Meta 仅辅助推导输出元数据；本期提供 ACLNN 和 Torch 单算子两条执行通路。

```python
import torch
import torch_npu
import cann_ops_nn

hidden = torch.ones((2, 3, 2), device="npu", dtype=torch.float16)
markov_emb = torch.ones((2, 3, 1), device="npu", dtype=hidden.dtype)
weight = torch.full((3,), 0.5, device="npu", dtype=hidden.dtype)
bias = torch.tensor([-1.0, 0.0, 1.0], device="npu", dtype=torch.float32)
temperature = torch.tensor([2.0], device="npu", dtype=torch.float32)
out = cann_ops_nn.confidence_head_fused(
    hidden, weight, markov_emb=markov_emb, temperature=temperature, bias=bias
)
# out: FP32 [2,3]；每个 batch 约为 [0.5621765,0.6791787,0.7772999]
```
