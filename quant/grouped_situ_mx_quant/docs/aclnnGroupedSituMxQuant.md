# aclnnGroupedSituMxQuant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>     |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：稀疏 SiTU 激活（gate/up 拆分，expert_tokens 决定有效行数）与
  MXFP8（e4m3fn，group_size=32）尾轴动态量化融合。对输入 x 每行的前半（gate）与
  后半（up）做 SiTU 激活，再按 32 元素组做 MX 动态量化，输出 y（FP8_E4M3FN）与逐组
  scale（E8M0，相邻两组交错的 [.., ceil(ceil(EPR/32)/2), 2] 布局）。仅
  sum(expert_tokens)（钳位到总行数）之前的有效行被计算与写出。

- 计算公式：

  $$
  g' = \beta \times \tanh(gate / \beta) \times sigmoid(gate)
  $$

  $$
  u' = \alpha \times \tanh(up / \alpha)
  $$

  $$
  act = g' \times u', \quad y = cast\_to\_fp8\_e4m3fn\_sat(act \times recip(mxscale))
  $$

- **示例**（Kimi K3 MoE）：x[128, 6144]，expert_tokens[1]=[128]，beta=alpha=1.0，
  high_precision=false → y[128, 3072]（FP8_E4M3FN），mxscale[128, 48, 2]（E8M0）。

## aclnnGroupedSituMxQuantGetWorkspaceSize

- **参数说明：**

  | 参数名 | 输入/输出 | 类型 | 说明 |
  |---|---|---|---|
  | x | 输入 | aclTensor* | 设备侧 Tensor，FLOAT16/BFLOAT16，1-8 维，最后一维为 2\*EPR（gate/up 拼接，须为偶数；EPR 须为 256 的倍数且 ≤ 3072），不支持空 Tensor，ND 格式。 |
  | expertTokens | 输入 | aclTensor* | 设备侧 Tensor，INT64，shape [E]，各 expert 的 token 数，不支持空 Tensor，ND 格式。 |
  | beta | 输入 | double | SiTU 激活 gate 分支的 beta 参数，必须 > 0，默认 1.0。 |
  | alpha | 输入 | double | SiTU 激活 up 分支的 alpha 参数，必须 > 0，默认 1.0。 |
  | highPrecision | 输入 | bool | false（默认）：激活结果按输入 dtype round-to-input 回写（与两小算子链位一致）；true：保留 fp32 精度直至最终量化。 |
  | yOut | 输出 | aclTensor* | 设备侧 Tensor，FLOAT8_E4M3FN，shape 为 x.shape[:-1] + [EPR]（EPR = x.shape[-1]/2），ND 格式。 |
  | mxScaleOut | 输出 | aclTensor* | 设备侧 Tensor，FLOAT8_E8M0，shape 为 x.shape[:-1] + [ceil(ceil(EPR/32)/2), 2]，ND 格式。 |
  | workspaceSize | 输出 | uint64_t* | 返回需要在 device 侧申请的 workspace 大小。 |
  | executor | 输出 | aclOpExecutor** | 返回 op 执行器。 |

- **返回值：**

  aclnnStatus：返回状态码，具体参见 aclnn 错误码。

  - ACLNN_SUCCESS：调用成功。
  - ACLNN_ERR_PARAM_NULLPTR（161001）：必填参数为空。
  - ACLNN_ERR_PARAM_INVALID（161002）：dtype/shape/attr 校验失败（末维偶数、%512、≤6144、
    beta/alpha > 0、dtype 组合、空 Tensor 等确定性校验在本层拦截，快速失败）。

## aclnnGroupedSituMxQuant

- **参数说明：**

  | 参数名 | 输入/输出 | 类型 | 说明 |
  |---|---|---|---|
  | workspace | 输入 | void* | 在 device 侧申请的 workspace 内存地址。 |
  | workspaceSize | 输入 | uint64_t | workspace 大小，由第一段接口计算。 |
  | executor | 输入 | aclOpExecutor* | op 执行器，包含了算子计算流程。 |
  | stream | 输入 | aclrtStream | 指定执行任务的 stream。 |

- **返回值：**

  aclnnStatus：返回状态码，具体参见 aclnn 错误码。

## 约束说明

- 确定性 shape/attr 约束（末维偶数、EPR % 256 == 0、EPR ≤ 3072、beta/alpha > 0、
  dtype 组合）在 aclnn 外层校验拦截（错误码 161002）；图模式（GE 成图）路径不经过
  该层，由 tiling 同口径兜底。
- 有效行数 validRows = min(sum(expert_tokens), x 总行数)，仅前 validRows 行的 y/mxscale
  被写出，其余行内容为输出 buffer 的未定义值。
- 非连续输入由算子定义侧 AutoContiguous 自动处理。
