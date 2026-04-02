# Matmul Tensor API (FP16)

## 描述

本算子基于 cann-samples 的 Tensor API 写法实现 FP16 矩阵乘法，参考了 ops-nn 仓库中 aclnnBatchMatMul 的实现思路。

## 关键特性

- **Tensor API**: 使用 AscendC::Te 命名空间下的 Tensor API
- **FP16 支持**: 专门针对 FP16 数据类型优化
- **多核并行**: 支持多核并行计算
- **流水线优化**: 使用 MTE1/MTE2/FIX_M 硬件事件实现流水线
- **内存层次**: GM → L1 → L0 三级内存层次优化
- **Kernel 直调**: 支持 `<<<blocks, nullptr, stream>>>` 直调方式

## 实现要点

### 1. Tensor 创建
```cpp
// GM Tensor
auto layoutA = AscendC::Te::MakeNDLayout<T>(m, k);
auto tensorAgm = AscendC::Te::MakeTensor(AscendC::Te::MakeGMmemPtr((__gm__ T*)aGm), layoutA);

// L1 Tensor (NZ/Zn Layout)
auto layoutAL1 = AscendC::Te::MakeNzLayout<T>(curM, curGmAKL1);
auto tensorAL1 = AscendC::Te::MakeTensor(AscendC::Te::MakeL1memPtr<T>(l1BufferAOffset), layoutAL1);

// L0 Tensor
auto layoutAL0 = AscendC::Te::MakeNzLayout<T>(curM, curKL0);
auto tensorAL0 = AscendC::Te::MakeTensor(AscendC::Te::MakeL0AmemPtr<T>(0), layoutAL0);
```

### 2. 数据拷贝
```cpp
// GM → L1
auto copyGM2L1 = AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1{});
AscendC::Te::Copy(copyGM2L1, tensorAL1, tensorAGmTile);

// L1 → L0
auto copyL12L0 = AscendC::Te::MakeCopy(AscendC::Te::CopyL12L0{});
AscendC::Te::Copy(copyL12L0, tensorAL0, tensorAL1Tile);

// L0C → GM
auto copyL0C2GM = AscendC::Te::MakeCopy(AscendC::Te::CopyL0C2GM{});
AscendC::Te::Copy(copyL0C2GM, tensorCGmBlock, tensorL0C);
```

### 3. 矩阵乘法
```cpp
AscendC::MmadParams para;
para.cmatrixInitVal = (iter1 == 0 && iter0 == 0);
para.m = curM;
para.n = curN;
para.k = curKL0;

auto MadOp = AscendC::Te::MakeMad(AscendC::Te::MmadOperation{}, AscendC::Te::MmadTraitDefault{});
AscendC::Te::Mad(MadOp, tensorL0C, tensorAL0, tensorBL0, para);
```

### 4. 流水线同步
```cpp
AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(tool::ZERO_FLAG);
AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(tool::ZERO_FLAG);
```

## Tiling 策略

- **M/N 维度**: baseM = 256, baseN = 256
- **K 维度**: baseK = 256 / sizeof(T) = 256 / 2 = 128 (FP16)
- **L1 K 维度**: kL1 = 1024 / sizeof(T) = 1024 / 2 = 512 (FP16)

## 编译运行

### 1. 编译

```bash
cmake --build build --target matmul_tensor_api
```

### 2. 运行

```bash
cd build/matmul_tensor_api/
./matmul_tensor_api 1024 2048 4096
```

### 3. 参数说明

- `m`: 矩阵 A 的行数
- `k`: 矩阵 A 的列数 / 矩阵 B 的行数
- `n`: 矩阵 B 的列数

## 验证

算子会自动进行精度验证，与 CPU 实现的 golden 结果对比：

```bash
# 成功输出
matmul run successfully!

# 失败输出（显示错误索引）
error index: 123, output: 1.234, golden: 1.235
matmul run failed!
```

## 支持架构

NPU ARCH 3510 (DAV-3510)

## 与 ops-nn 的区别

| 特性 | 本实现 | ops-nn aclnnBatchMatMul |
|------|--------|------------------------|
| **接口** | Kernel 直调 | aclnn 两段式接口 |
| **API** | Tensor API | 传统 API + Tensor API |
| **复杂度** | 简单直接 | 完整计算图 |
| **用途** | 教学示例 | 生产环境 |
| **优化** | 基础优化 | 高度优化（多种 Tiling 策略） |

## 参考

- cann-samples: `D:\cann\cann-samples\Samples\0_Introduction\matmul\main.cpp`
- ops-nn: `D:\cann\ops-nn\matmul\batch_mat_mul_v3\op_host\op_api\aclnn_batch_matmul.cpp`
