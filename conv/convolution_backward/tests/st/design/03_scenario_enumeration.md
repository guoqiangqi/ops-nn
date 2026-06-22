# 3D 卷积反向 outputPadding 场景枚举（aclnnConvolutionBackward）

> 本表与 `04_constraints.py` 中的 @solves 函数一一对应。
> 限制条件：transposed=[false,true]，outputPadding 覆盖零值与非零值。

## 约束关系清单

| ID  | 约束描述 | 涉及参数 | 关键词 | 需要枚举 | @solves target |
|-----|---------|---------|--------|---------|---------------|
| C1  | gradOutput / input / weight 数据类型一致 | gradOutput, input, weight | 一致 | 否 | input.dtype / weight.dtype |
| C2  | gradInput.dtype == input.dtype | input → gradInput | 一致 | 否 | gradInput.dtype |
| C3  | gradWeight.dtype == weight.dtype | weight → gradWeight | 一致 | 否 | gradWeight.dtype |
| C4  | gradBias.dtype == gradOutput.dtype | gradOutput → gradBias | 一致 | 否 | gradBias.dtype |
| C5  | input/gradOutput shape 由 transposed 条件推导 | intermediates + transposed → shapes | 公式 | **是** | input.shape / gradOutput.shape |
| C6  | weight.shape 由 transposed 条件推导 | intermediates + transposed → weight | 公式 | **是** | weight.shape |
| C7  | gradOutput/input shape 公式（transposed=false 正向公式 / transposed=true 转置公式） | all intermediates → shapes | 公式 | **是** | gradOutput.shape / input.shape |
| C8  | gradInput.shape == input.shape | input → gradInput | 一致 | 否 | gradInput.shape |
| C9  | gradWeight.shape == weight.shape | weight → gradWeight | 一致 | 否 | gradWeight.shape |
| C10 | gradBias.shape == [Cout] | intermediates → gradBias | 公式 | 否 | gradBias.shape |
| C11 | biasSizes.value=[Cout] 长度=1 | intermediates → biasSizes | 公式 | 否 | biasSizes.value |
| C12 | stride.value=[sD, sH, sW] | _sD,_sH,_sW → stride | 公式 | 否 | stride.value |
| C13 | padding.value=[pD, pH, pW] | _pD,_pH,_pW → padding | 公式 | 否 | padding.value |
| C14 | dilation.value=[dD, dH, dW] | _dD,_dH,_dW → dilation | 公式 | 否 | dilation.value |
| C15 | outputPadding 条件约束 | transposed + stride → outputPadding | 条件 | **是** | outputPadding.value |
| C16 | groups.value=groups | _groups → groups | 公式 | 否 | groups.value |
| C17 | outputMask 6 种有效组合 | 强约束 | 条件 | 否 | outputMask.value |
| C18 | 公式一可行性（transposed=false） | 所有空间维 | 公式 | **是** | shape 内 assert |
| C19 | 转置卷积 shape 正值约束（transposed=true） | 所有空间维 | 公式 | **是** | shape 内 assert |

## 子场景枚举

### C7：shape 公式（transposed=false）

| 子场景 ID | 描述 | 变量取值 |
|----------|------|---------|
| C7-S1 | 单位卷积（k=1, s=1, p=0, d=1） | kD=kH=kW=1, sD=sH=sW=1, pD=pH=pW=0, dD=dH=dW=1 |
| C7-S2 | k=3 同尺寸输出（pD=1, sD=1） | kD=kH=kW=3, sD=sH=sW=1, pD=pH=pW=1, dD=dH=dW=1 |
| C7-S3 | stride=2 降采样 | sD=sH=sW=2 |
| C7-S4 | dilation=2 膨胀 | dD=dH=dW=2 |
| C7-S5 | 异构（D 与 HW 不同步长） | sD=1, sH=2, sW=2 |

### C7T：shape 公式（transposed=true）

| 子场景 ID | 描述 | 变量取值 |
|----------|------|---------|
| C7T-S1 | 转置单位卷积（k=1, s=1, p=0, op=0, d=1） | 所有 outputPadding=0，退化为普通卷积反向 |
| C7T-S2 | 转置 stride=2 + outputPadding=1 | sD=sH=sW=2, opD=opH=opW=1 |
| C7T-S3 | 转置 stride=2 + outputPadding=0（无额外填充） | sD=sH=sW=2, opD=opH=opW=0 |
| C7T-S4 | 转置异构（D 与 HW 不同 stride/outputPadding） | sD=1,sH=sW=2, opD=0,opH=opW=1 |

### C15：outputPadding 取值

| 子场景 ID | 描述 | 变量取值 |
|----------|------|---------|
| C15-S1 | transposed=false, outputPadding=[0,0,0] | transposed=false |
| C15-S2 | transposed=true, outputPadding 全零 | transposed=true, opD=opH=opW=0 |
| C15-S3 | transposed=true, outputPadding 非零（边界值 stride-1） | transposed=true, opD=sD-1, opH=sH-1, opW=sW-1 |
| C15-S4 | transposed=true, outputPadding 异构（部分维零/部分维非零） | transposed=true, opD=0, opH=1, opW=0 |

### C18/C19：公式可行性

| 子场景 ID | 描述 |
|----------|------|
| C18-S1 | 边界刚好满足（Din=5, kD=3, dD=2, pD=0 → 5 ≥ 5） |
| C18-S2 | 充裕（Din=16, kD=1, dD=1, pD=0 → 16 ≥ 1） |
| C18-S3 | 含 padding（Din=5, kD=1, dD=1, pD=1 → 7 ≥ 1） |
| C19-S1 | 转置卷积输出尺寸最小正值（gradOutput=5,s=1,op=0,p=0,k=1,d=1 → input=5） |
| C19-S2 | 转置卷积 stride=2 扩展（gradOutput=5,s=2,op=1,p=0,k=3,d=1 → input=11） |

## 场景覆盖验证

由 `generate_test_cases.py --scenarios` 在 L0 阶段自动校验，结果回填到本表。

| 子场景 ID | 是否出现 | 出现次数 | 备注 |
|----------|---------|---------|------|
| C7-S1 | - | - | - |
| C7-S2 | - | - | - |
| C7-S3 | - | - | - |
| C7-S4 | - | - | - |
| C7-S5 | - | - | - |
| C7T-S1 | - | - | - |
| C7T-S2 | - | - | - |
| C7T-S3 | - | - | - |
| C7T-S4 | - | - | - |
| C15-S1 | - | - | - |
| C15-S2 | - | - | - |
| C15-S3 | - | - | - |
| C15-S4 | - | - | - |
| C18-S1 | - | - | - |
| C18-S2 | - | - | - |
| C18-S3 | - | - | - |
| C19-S1 | - | - | - |
| C19-S2 | - | - | - |
