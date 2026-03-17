# 精度验证报告: SwigluMxQuant

## 测试配置
- 平台: ascend950 (cannsim)
- 输入: bf16 [4, 256], random [-1.0, 1.0], seed=42
- activate_dim: -1, axis: -1
- dst_type: 40 (FP4_E2M1), block_size: 32, scale_alg: 0 (OCP), round_mode: rint
- 输出 y: fp4_e2m1 [4, 128] (256 bytes packed)
- 输出 mxscale: fp8_e8m0 [4, 2, 2] (16 bytes)

## 验证结果

### 输出 y (fp4_e2m1 packed)
- **状态: FAIL — 输出全为零**
- 总字节数: 256
- 匹配字节数: 6（均为 0x00 巧合匹配）
- 不匹配字节数: 250
- Golden reference 有合理非零值（nibbles 包含 0-14 的值）

### 输出 mxscale (fp8_e8m0)
- **状态: FAIL — 输出全为零**
- 总元素数: 16
- 匹配: 0
- Golden reference: scales 在 123-124 范围（合理，对应 [-1,1] 范围的 bf16 数据）

## 诊断分析

### 模式: "输出全为零"
这是典型的"运行时计算错误"模式，不是精度容差问题。

### 已排除的原因
1. **编译问题** — 8 个 kernel .o 均编译成功
2. **kernel 未执行** — log_ca 显示 1726 条指令，VF 调用完成
3. **MTE3 未写出** — 日志显示 MOV_SRC_TO_DST_ALIGNv2 已执行
4. **core 跳过** — blkDim=4, core0 确认执行完成

### 可能的根因
1. **CopyIn 地址错误** — gate/up 数据可能未从正确的 GM 地址加载到 UB，导致处理零数据
2. **VF1 (SwiGLU) 计算异常** — 中间结果可能为零（如 sigmoid 溢出或除法问题）
3. **VF2 (MxQuantTailAxis) 数据寻址错误** — 从 UB swigluBuffer 读取的地址可能偏移错误
4. **CopyOut 地址错误** — 数据可能写入了错误的 GM 位置
5. **Tiling 参数错误** — postAxisSize/preAxisSize/inputHalfDim 等可能计算错误导致零次循环

### 需要的后续调试
- 检查 tiling 输出参数是否正确（usedCoreNum, blockFactor, dataLen, blockCount）
- 检查 CopyIn 的 GM offset 是否与 tiling 匹配
- 检查 VF1 中间结果（swigluBuffer）是否非零
- 检查 CopyOut 的目标地址是否正确

## Golden Reference
- 脚本: output/SwigluMxQuant/golden_swiglu_mx_quant.py
- Golden y 前 8 字节: [0x91, 0x0a, 0x20, 0x90, 0x11, 0x22, 0x21, 0x3a]
- Golden mxscale: [124, 124, 124, 124, 124, 123, 123, 124, 124, 124, 124, 123, 124, 124, 123, 123]
