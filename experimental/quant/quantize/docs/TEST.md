# Quantize (ascend910b) 测试设计

真值源：spec.yaml。golden：numpy/torch CPU 参考 `round((x/scales)+zeroPoints)` 后饱和 cast（无 NPU 相对基线）。

## 测试层次
- **op_host UT**（tiling/infershape，CPU twin）：`bash build.sh -u --ophost --ops=quantize`
- **op_api UT**（aclnn GetWorkspaceSize，dtype/错误码矩阵）：`bash build.sh -u --opapi --ops=quantize`
- **op_kernel UT**（ICPU_RUN_KF 真跑 __global__，CPU twin）：`bash build.sh -u --opkernel --soc=ascend910b --ops=quantize`
- ST（ATK aclnn）：由流水线步骤 3 驱动（本步不做），预置在 tests/st/aclnnQuantize/。

## 测试因子
| 因子 | 取值 |
|------|------|
| mode | per-tensor(scalesSize=1) / per-channel(scalesSize=shape[axis]) |
| x dtype | FP32 / FP16 / BF16 |
| scales dtype | FP32 / BF16(仅 x=BF16) |
| zero_points | none / INT8 / UINT8 / INT32 / BF16(仅 x=BF16) |
| y dtype | INT8 / UINT8 / INT32 |
| axis | 0 / 1 / -1 / 中间维 |
| shape | 1D / 2D / 高维；小/中；含 32B 非对齐末维 |
| 边界 | 空 tensor；饱和越界（大 x / 小 scale）；半整数 round |

## L0（冒烟必过）
- per-tensor：x=FP32, scales=FP32, zp=none, y=INT8, shape=[32]
- per-channel：x=FP16, scales=FP32, zp=INT32, y=INT8, axis=1, shape=[2,4,8]

## L1（覆盖矩阵）
- 三种 x dtype × 三种 y dtype × {per-tensor, per-channel} × {有/无 zp}
- BF16 全一致组合（x=scales=zp=BF16）
- axis 变体（0 / 1 / -1）
- 饱和：INT8 越界 clamp [-128,127]；UINT8 [0,255]
- 空 tensor：workspaceSize=0

## op_api 错误码矩阵（仅校验 GetWorkspaceSize 返回码）
- 非法 dtype（如 y=FLOAT）→ ACLNN_ERR_PARAM_INVALID
- scales 非 1D → ACLNN_ERR_PARAM_INVALID
- scales/zp numel 不等 → ACLNN_ERR_PARAM_INVALID
- per-channel scales numel != x.shape[axis] → ACLNN_ERR_PARAM_INVALID
- axis 越界 → ACLNN_ERR_PARAM_INVALID
- x/scales/out 空指针 → ACLNN_ERR_PARAM_NULLPTR
- 正常 per-tensor / per-channel → ACLNN_SUCCESS

## 精度门限
INT 输出：stand_quantize（对 CPU golden 逐元素，允许 rint 硬件半整数取整差异 ≤1 ULP 于边界）。
