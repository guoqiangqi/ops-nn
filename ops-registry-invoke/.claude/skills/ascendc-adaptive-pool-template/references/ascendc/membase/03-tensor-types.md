# Tensor 类型与内存模型

## GlobalTensor<T>

表示 **Global Memory（HBM）** 中的数据。

### 关键方法

```cpp
// 绑定到 GM 地址
void SetGlobalBuffer(__gm__ PrimType* buffer, uint64_t bufferSize);

// 读写元素
PrimType GetValue(uint64_t offset);
void SetValue(uint64_t offset, PrimType v);

// 获取大小
uint64_t GetSize();

// 切片/偏移
GlobalTensor operator[](uint64_t offset);

// 设置形状信息
void SetShapeInfo(ShapeInfo);

// L2 缓存控制
void SetL2CacheHint(CacheMode);
```

## LocalTensor<T>

表示 **Local Memory**（UB、L1、L0A/B/C）中的数据。

### 构造

```cpp
LocalTensor<T>(TPosition pos, uint32_t addr, uint32_t tileSize);
```

### 关键方法

```cpp
// 元素访问
PrimType GetValue(uint32_t index);
PrimType& operator()(uint32_t offset);

// 内存管理
uint32_t GetSize();
void SetSize(uint32_t size);
void SetBufferLen(uint32_t dataLen);

// 类型重解释
LocalTensor<U> ReinterpretCast<U>();

// 符号运算符重载（表达式模板）
SymbolOverrideAdd<T> operator+(const LocalTensor<T>& src1);
SymbolOverrideMul<T> operator*(const LocalTensor<T>& src1);
// ... 其他（Add, Sub, Mul, Div, Or, And, Compare）

// 形状/格式
void SetShapeInfo(ShapeInfo);
ShapeInfo GetShapeInfo();
```

## ShapeInfo 结构体

```cpp
struct ShapeInfo {
    uint64_t shape[K_MAX_SHAPE_DIM];           // 当前张量维度
    uint64_t originalShape[K_MAX_SHAPE_DIM];    // 原始维度（NZ 变换前）
    DataFormat dataFormat;                      // ND 或 NZ（分形格式）
};
```

## 物理地址获取

```cpp
// 获取 LocalTensor 的物理 UB 地址（用于 Regbase 混合编程）
__ubuf__ T* addr = reinterpret_cast<__ubuf__ T*>(localTensor.GetPhyAddr());
```
