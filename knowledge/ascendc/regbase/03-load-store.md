# 数据搬运（Load/Store）

所有数据搬运函数位于 `kernel_reg_compute_datacopy_intf.h`。命名空间：`AscendC::Reg::`。

## 对齐 Load（Aligned Load）

```cpp
// 基础对齐加载（UB 地址 → 寄存器）
template <typename T, LoadDist dist, typename U>
void LoadAlign(U& dstReg, __ubuf__ T* srcAddr);

// 带后增量（加载后 srcAddr 自动偏移）
template <typename T, PostLiteral postMode, LoadDist dist, typename U>
void LoadAlign(U& dstReg, __ubuf__ T*& srcAddr, int32_t postUpdateStride);

// 带地址寄存器偏移
template <typename T, LoadDist dist, typename U>
void LoadAlign(U& dstReg, __ubuf__ T* srcAddr, AddrReg offset);

// 双加载（加载连续两块数据到两个寄存器）
template <typename T, LoadDist dist, typename U>
void LoadAlign(U& dstReg0, U& dstReg1, __ubuf__ T* srcAddr);
```

## 对齐 Store（Aligned Store）

```cpp
// 基础对齐存储（寄存器 → UB 地址），由 mask 谓词化
template <typename T, StoreDist dist, typename U>
void StoreAlign(__ubuf__ T* dstAddr, U& srcReg, MaskReg& mask);

// 带后增量
template <typename T, PostLiteral postMode, StoreDist dist, typename U>
void StoreAlign(__ubuf__ T*& dstAddr, U& srcReg,
                int32_t postUpdateStride, MaskReg& mask);

// 带地址寄存器偏移
template <typename T, StoreDist dist, typename U>
void StoreAlign(__ubuf__ T* dstAddr, U& srcReg,
                AddrReg offset, MaskReg& mask);

// 双存储
template <typename T, StoreDist dist, typename U>
void StoreAlign(__ubuf__ T* dstAddr, U& srcReg0, U& srcReg1, MaskReg& mask);
```

## 非对齐 Load/Store

```cpp
// 准备非对齐加载
template <typename T>
void LoadUnAlignPre(UnalignRegForLoad& ureg, __ubuf__ T* srcAddr);

// 执行非对齐加载
template <typename T, typename U>
void LoadUnAlign(U& dstReg, UnalignRegForLoad& ureg, __ubuf__ T* srcAddr);

// 非对齐存储
template <typename T, PostLiteral postMode, typename U>
void StoreUnAlign(__ubuf__ T*& dstAddr, U& srcReg,
                  UnalignRegForStore& ureg, uint32_t postUpdateStride);
```

## 简化 Load/Store 封装

```cpp
template <typename T, typename U>
void Load(U& dstReg, __ubuf__ T* srcAddr);    // 无需 mask

template <typename T, typename U>
void Store(__ubuf__ T* dstAddr, U& srcReg);   // 无需 mask

template <typename T, typename U>
void Store(__ubuf__ T* dstAddr, U& srcReg, uint32_t count);  // 指定数量
```

## Mask Load/Store

```cpp
template <typename T, MaskDist dist>
void LoadAlign(MaskReg& mask, __ubuf__ T* srcAddr);

template <typename T, MaskDist dist>
void StoreAlign(__ubuf__ T* dstAddr, MaskReg& mask);
```

## Gather/Scatter（索引式访问）

```cpp
// vgather2：从 UB 索引式收集
template <typename T0, typename T1, typename T2, typename T3, typename T4>
void Gather(T3& dstReg, __ubuf__ T1* baseAddr, T4& index, MaskReg& mask);

// vgatherb：字节粒度收集
template <typename T, typename U, typename S>
void GatherB(U& dstReg, __ubuf__ T* baseAddr, S& index, MaskReg& mask);

// vscatter：索引式分散到 UB
template <typename T, typename U, typename S, typename V>
void Scatter(__ubuf__ T* baseAddr, S& srcReg, V& index, MaskReg& mask);
```

## LoadDist / StoreDist 分布模式

| 模式 | 用途 |
|------|------|
| `DIST_NORM` | 正常/连续 |
| `DIST_BRC_B8/B16/B32` | 广播 |
| `DIST_UNPACK_B8/B16/B32` | 解包 |
| `DIST_DINTLV_B8/B16/B32` | 反交错 |
| `DIST_INTLV_B8/B16/B32` | 交错 |
| `DIST_PACK_B16/B32/B64` | 打包 |
| `DIST_MRG4CHN_B8` / `DIST_SPLT4CHN_B8` | 通道合并/拆分 |

## 内存屏障

```cpp
template <MemType src, MemType dst>
void LocalMemBar();

// 常用：
AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE,
                           AscendC::Reg::MemType::VEC_LOAD>();
```

`MemType` 选项：`VEC_STORE`、`VEC_LOAD`、`SCALAR_STORE`、`SCALAR_LOAD`。关键作用：确保向量存储在后续向量加载之前可见（WAR/RAW 排序）。
