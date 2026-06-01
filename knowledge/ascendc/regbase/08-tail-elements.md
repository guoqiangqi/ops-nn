# 尾部元素处理与 UpdateMask

当数据量不是向量长度（VL）的整数倍时，最后一个迭代需要处理尾部元素。使用 `UpdateMask` 生成正确的尾部掩码。

## 示例：GELU（含尾部处理）

```cpp
__simd_vf__ inline void GeluVfBasic(__ubuf__ float* xAddr,
                                     __ubuf__ float* yAddr,
                                     uint32_t n, uint32_t loopNum)
{
    constexpr uint32_t oneRepeatSize = AscendC::GetVecLen() / sizeof(float);
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::RegTensor<float> xReg, yReg;

    for (uint16_t i = 0; i < loopNum; ++i) {
        // UpdateMask 在 n < oneRepeatSize 时生成正确的尾部掩码
        mask = AscendC::Reg::UpdateMask<float>(n);

        AscendC::Reg::LoadAlign(xReg, xAddr + i * oneRepeatSize);

        // 全部在寄存器中融合——中间结果不写回 UB
        AscendC::Reg::Mul(yReg, xReg, xReg, mask);
        AscendC::Reg::Mul(yReg, yReg, xReg, mask);
        AscendC::Reg::Muls(yReg, yReg, COEFF_A, mask);
        AscendC::Reg::Add(yReg, xReg, yReg, mask);
        AscendC::Reg::Muls(yReg, yReg, COEFF_B, mask);
        AscendC::Reg::Exp(yReg, yReg, mask);
        AscendC::Reg::Adds(yReg, yReg, 1.0f, mask);
        AscendC::Reg::Div(yReg, xReg, yReg, mask);

        AscendC::Reg::StoreAlign(yAddr + i * oneRepeatSize, yReg, mask);
    }
}
```

## UpdateMask 工作原理

`UpdateMask` 接收一个引用计数器 `n`，每次调用时递减。当 `n >= oneRepeatSize` 时返回全掩码（ALL）；当 `n < oneRepeatSize` 时，返回仅前 n 个 lane 有效的掩码，处理尾部元素。
