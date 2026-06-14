# S2P3 测试设计：apply_adam_d (ascend910b / DAV_2201)

## 1. 算子概述
- OpType=ApplyAdamD，Adam 优化器单步融合更新。10 输入（var/m/v 张量 + 6 标量 + grad 张量）/ 3 输出（var/m/v 原地）/ 2 属性（use_locking, use_nesterov）。
- 范式：Elementwise（同形张量 + 标量参数，逐元素独立计算）。无张量间广播。
- 内部统一 FP32 计算；fp16/bf16 经 Cast-up→FP32→Cast-down(RINT)。
- 公式（spec.math_semantics，两分支分母均用更新后 v_new）：
  - `lr_t = lr*sqrt(1-beta2_power)/(1-beta1_power)`
  - `m_new = beta1*m + (1-beta1)*grad`，`v_new = beta2*v + (1-beta2)*grad²`
  - `numerator = m_new*beta1 + (1-beta1)*grad`（nesterov） 或 `m_new`
  - `var_new = var - lr_t*numerator/(epsilon + sqrt(v_new))`

## 2. 路由维度与 TilingKey
| group | dtype | use_nesterov | TilingKey | compute_path |
|-------|-------|--------------|-----------|--------------|
| nesterov_off | float32 | false | 0 | FP32 no-cast |
| nesterov_off | float16 | false | 1 | FP16 cast-up |
| nesterov_off | bfloat16 | false | 27 | BF16 cast-up |
| nesterov_on | float32 | true | 256 | FP32 + nesterov |
| nesterov_on | float16 | true | 257 | FP16 cast-up + nesterov |
| nesterov_on | bfloat16 | true | 283 | BF16 cast-up + nesterov |

**TilingKey 与 shape 无关**（SelectTilingKey 仅读 var.dtype + use_nesterov）。

## 3. 分支覆盖矩阵
| 分支维度 | 取值 | 覆盖用例 |
|---------|------|---------|
| dtype 路径 | FP32(no-cast) / FP16,BF16(cast-up) | case00001-6 全 dtype |
| use_nesterov | 0 / 1 | nesterov_off / nesterov_on 各 3 |
| 空 tensor 早退 | blockLength_<=0 | case00007_empty（shape=[0]） |
| tail-block + multi-loop | shape>ubFactor(256) 且非 32B 对齐 | case00002/00003/00006(shape=4093)、network00001(4096) |
| 单 loop 小 shape | shape<ubFactor | case00001/00004/00005(shape=[2,3]) |

## 4. 数据形态（data_range）设计（high 档位）
全统一展开覆盖 9 形态：normal / zero / extreme / negative / tiny_pos / all_ones / near_zero / with_inf / with_nan。
- v（二阶矩 variance）语义恒 >=0：normal/extreme/negative/near_zero 取绝对值；with_inf/with_nan 注入单元素特殊值（NaN/Inf 非负数，按 spec.extreme_inputs NaN 传播语义）。
- 6 标量固定受控 normal 值（beta1=0.9/beta2=0.999/lr=1e-3/eps=1e-8/beta1_power=0.9/beta2_power=0.999），不参与 data_range 展开，保证 lr_t、分母良态。

## 5. 精度标准（spec.yaml numerical_tolerance.per_dtype, max_relative）
| dtype | rtol | atol |
|-------|------|------|
| float32 | 1.22e-4 | 1.22e-4 |
| float16 | 9.77e-4 | 9.77e-4 |
| bfloat16 | 7.81e-3 | 7.81e-3 |
判据：MERE < rtol 且组合容差 `|a-g|<=atol+rtol*|g|`，且 NaN/Inf 位置结构一致。

## 6. 执行路径
- 本算子无 aclnn（图模式优化器算子），torch=+cpu → 白盒 pytest 不走 aclnn/torch_npu。
- 复用 **kernel 直调真机路径**（tests/st/real 的真实 NsApplyAdamD 内核类，经 `<<<>>>` 在 NPU Atlas 910B3 执行），golden=numpy FP32-internal CPU oracle（逐步镜像 op_kernel/apply_adam_d.h）。

## 7. 验证结论（Step 3 交叉验证）
- S3_verification_report.json：status=pass，7 项检查全过，0 disputed。
- 用例规模：low=9（path 6 + network 2 + empty 1，全 normal）；high=73（path/network × 9 data_range + empty）。high>low、high>=minimum_gate(25)、6 TilingKey 全覆盖。
