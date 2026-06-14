# S2P0 Scout-K：ApplyAdamD kernel 侦察报告

- 平台：ascend910b（DAV_2201）。kernel dispatch 文件（P0）：`op_kernel/apply_adam_d.cpp`（入口）+ `op_kernel/apply_adam_d.h`（实现类）。

## dispatch 模式
- **模式：模板实例化 dispatch（ASCENDC_TPL，非 TILING_KEY_IS 宏）**。
  - `apply_adam_d.cpp`：`template <typename D_T, int USE_NESTEROV> __global__ __aicore__ void apply_adam_d(...)` 入口。
  - `apply_adam_d_tiling_key.h`：`ASCENDC_TPL_ARGS_DECL(ApplyAdamD, D_T{FLOAT16,BF16,FLOAT}, USE_NESTEROV{0,1})` + 3 个 `ASCENDC_TPL_ARGS_SEL`。
  - host `ASCENDC_TPL_SEL_PARAM(context, dtypeKey, useNesterov)` 选键。
- **二级 if constexpr 分支**（`apply_adam_d.h::Compute`）：
  - `if constexpr (!IS_FP16)`：FP32 reinterpret，无 Cast。
  - `else (IS_FP16)`：FP16/BF16 → Cast-up FP32 → 计算 → Cast-down(RINT)。
  - `if constexpr (USE_NESTEROV == 1)`：numerator = m_new*beta1 + (1-beta1)*grad；else numerator = m_new。

## key 数量统计
| dtype (D_T) | C_DT 值 | USE_NESTEROV=0 | USE_NESTEROV=1 |
|-------------|---------|----------------|----------------|
| FLOAT16 | 1  | key 1   | key 257 |
| BF16    | 27 | key 27  | key 283 |
| FLOAT   | 0  | key 0   | key 256 |

→ **6 TilingKey**（INTEGRATION_REPORT §2 实测 `nm -C` 确认 6 个 `__global__` 函数出二进制）。

## 计算流水（CopyIn→Compute→CopyOut，double buffer）
- LoadScalars：6 个 GM[1] 标量经 DataCopyPad→UB→（fp16/bf16 向量 Cast 升 FP32）→GetValue，一次性。
- Process：loopCount=ceil(blockLength_/ubFactor)，末 loop 尾块 + DataCopyPad；blockLength_<=0 早退（空 tensor）。

## 关键结论
- dispatch 完全由 (D_T, USE_NESTEROV) 模板参数决定，与 shape 无关；6 key 全可达。
- 平台不相关文件：无（单一 ascend910b kernel）。
