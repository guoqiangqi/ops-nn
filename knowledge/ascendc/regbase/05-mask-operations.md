# 掩码/谓词操作

定义在 `kernel_reg_compute_maskreg_intf.h` 和 `kernel_reg_compute_gather_mask_intf.h`。

## 创建掩码

```cpp
// 根据计数器值创建/更新 mask（根据剩余元素数量）
template <typename T, const RegTrait& regTrait>
MaskReg UpdateMask(uint32_t& scalarValue);

// 创建固定模式 mask
template <typename T, MaskPattern mode, const RegTrait& regTrait>
MaskReg CreateMask();
```

`MaskPattern` 枚举：

| 值 | 含义 |
|----|------|
| `ALL` | 所有 lane 活跃（全掩码） |
| `VL1` ~ `VL128` | 指定向量长度（1/2/3/4/8/16/32/64/128） |
| `M3`, `M4`, `H`, `Q` | 特定模式 |
| `ALLF` = 15 | 所有 lane（替代常量） |

## 掩码逻辑操作

```cpp
void Not(MaskReg& dst, MaskReg& src, MaskReg& mask);
void And(MaskReg& dst, MaskReg& src0, MaskReg& src1, MaskReg& mask);
void Or(MaskReg& dst, MaskReg& src0, MaskReg& src1, MaskReg& mask);
void Xor(MaskReg& dst, MaskReg& src0, MaskReg& src1, MaskReg& mask);
void Move(MaskReg& dst, MaskReg& src, MaskReg& mask);
void Move(MaskReg& dst, MaskReg& src);  // 无条件
```

## 掩码操作

```cpp
// 从 RegTensor 值生成掩码（用于基于条件的掩码生成）
template <typename T, int16_t offset, typename U>
void MaskGenWithRegTensor(MaskReg& dst, U& srcReg);

// 掩码交错/反交错
template <typename T>
void Interleave(MaskReg& dst0, MaskReg& dst1, MaskReg& src0, MaskReg& src1);
template <typename T>
void DeInterleave(MaskReg& dst0, MaskReg& dst1, MaskReg& src0, MaskReg& src1);

// 掩码打包/解包
template <HighLowPart part>
void Pack(MaskReg& dst, MaskReg& src);
template <HighLowPart part>
void UnPack(MaskReg& dst, MaskReg& src);

// 掩码选择
void Select(MaskReg& dst, MaskReg& src0, MaskReg& src1, MaskReg& mask);

// 获取/移动当前活跃掩码
template <typename T>
MaskReg MoveMask();
```

## Squeeze / Unsqueeze

用于压缩/展开寄存器中的有效元素：

```cpp
// Squeeze：将 mask==1 的元素压缩到连续 lane
template <typename T, GatherMaskMode store, typename U>
void Squeeze(U& dstReg, U& srcReg, MaskReg& mask);

// Unsqueeze：将连续 lane 的元素展开回原始位置（使用 mask）
template <typename T, typename U>
void Unsqueeze(U& dstReg, MaskReg& mask);
```

## 特殊功能

```cpp
// 获取/清除特殊用途寄存器（Special Purpose Register）
template <SpecialPurposeReg spr>
int64_t GetSpr();
template <SpecialPurposeReg spr>
void ClearSpr();
```
