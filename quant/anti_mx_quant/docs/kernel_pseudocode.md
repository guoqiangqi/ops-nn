# AntiMxQuant Kernel 伪代码

## 1. 整体流程

```
Process()
    for 行循环
        for 列循环
            CopyIn(x, scale)
            Compute(x, scale) -> y
            CopyOut(y)
```

## 2. CopyIn

```
从GM搬运当前tile的x数据到UB
从GM搬运当前tile的mxScale数据到UB
```

## 3. Compute（主控）

```
Compute()
    // Step1: scale预处理
    if 输入是FP8
        ComputeScale_FP8(scale原始数据, scale中间Buf)
        // FP8_E8M0 -> BF16 -> FP32，结果存为FP32
    else (输入是FP4)
        ComputeScale_FP4(scale原始数据, scale中间Buf)
        // FP8_E8M0 -> BF16，结果存为BF16

    // Step2: 反量化计算
    if 输入是FP8
        ComputeData_FP8(x数据, scale中间Buf, y输出)
    else (输入是FP4)
        ComputeData_FP4(x数据, scale中间Buf, y输出)
```

## 4. ComputeScale（scale预处理）

### FP8场景
```
循环处理所有scale数据
    搬运scale到寄存器
    FP8_E8M0 -> BF16（数据扩展，需2个寄存器）
    BF16 -> FP32（再次扩展，需4个寄存器）
    将4个FP32寄存器结果存入UB
```

### FP4场景
```
循环处理所有scale数据
    搬运scale到寄存器
    FP8_E8M0 -> BF16（数据扩展，需2个寄存器）
    将2个BF16寄存器结果存入UB
```

## 5. ComputeData（反量化计算）

### FP8场景
```
循环处理所有block
    // 双搬输入数据
    搬运512个FP8数据到2个寄存器（解交织）

    // 数据类型转换
    每个FP8寄存器 -> 4个FP32寄存器（共8个FP32寄存器）

    // 加载scale
    从UB加载2组FP32 scale（广播模式）

    // 反量化计算
    8个FP32寄存器分别与对应scale相乘

    // 输出转换
    if 输出是FP32
        直接写入输出UB
    else if 输出是BF16
        FP32 -> BF16，Pack+Add优化后写入UB
    else (输出是FP16)
        FP32 -> FP16，写入输出UB
```

### FP4场景
```
循环处理所有block
    // 单搬输入数据
    搬运256字节FP4数据到1个寄存器

    // 数据展开（FP4 -> BF16）
    1. FP4与0做交织，得到2个寄存器
    2. 提取低4bit，Cast为BF16（2个寄存器）
    3. 右移4bit，提取高4bit，Cast为BF16（2个寄存器）
    4. 低4bit结果与高4bit结果做交织，合并为4个BF16寄存器

    // 加载scale
    从UB加载2组BF16 scale（广播模式）

    // 反量化计算
    4个BF16寄存器分别与对应scale相乘

    // 输出转换
    if 输出是FP32
        BF16 -> FP32（每个寄存器扩展为2个FP32），写入UB
    else if 输出是BF16
        直接写入输出UB
    else (输出是FP16)
        BF16 -> FP16，写入输出UB
```
