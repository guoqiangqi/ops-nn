# PR2751 修改说明（伪代码版）

目标文件：

- `matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_apt.cpp`
- `matmul/common/cmct/block/block_mmad_mx.h`

本文只用伪代码表达“这个 PR 改了什么逻辑”。

---

## 1) `quant_batch_matmul_v3_apt.cpp`：模板派发伪代码

## 1.1 MX 判定宏变化

### 修改前（概念）

```cpp
IS_MXFP8 =
  (x1 in {fp8_e4m3, fp8_e5m2}) &&
  (x2 in {fp8_e4m3, fp8_e5m2}) &&
  (scale == fp8_e8m0)
```

### 修改后（概念）

```cpp
IS_MX =
  (x1 in {fp8_e4m3, fp8_e5m2, fp4_e2m1}) &&
  (x2 in {fp8_e4m3, fp8_e5m2, fp4_e2m1}) &&
  (scale == fp8_e8m0)
```

核心含义：MXFP4 被纳入 MX 路径。

## 1.2 内核入口派发（简化伪代码）

```cpp
kernel quant_batch_matmul_v3(...) {
  // 1) 前置处理（workspace/user1/部分平台预处理）省略

  if (IsMxType(scale_dtype)) {
    // 只有 scale 是 MX 类型，才尝试走 MX 内核
    if (IS_MX) {
      // IS_MX: x1/x2 组合满足 MX dtype 条件（PR后包含 FP4）
      if (format_x2 == NZ) {
        // PR后只保留 ATRANS=0 的组合（已验证，避免未适配路径误入）
        if (kernel_type == NO_VEC_MMAPI) {
          // fullLoad = 0: 常规载入模式
          if (atrans == 0 && btrans == 0) launch MX_CMCT(RowMajor, Nz,  RowMajorAlign, fullLoad=0);
          if (atrans == 0 && btrans == 1) launch MX_CMCT(RowMajor, Zn,  RowMajorAlign, fullLoad=0);
        } else if (kernel_type == NO_VEC_MMAPI_AL1_FULLLOAD) {
          // fullLoad = A_FULL_LOAD_MODE: A 走 full-load 模式
          if (atrans == 0 && btrans == 0) launch MX_CMCT(RowMajor, Nz,  RowMajorAlign, fullLoad=A_FULL_LOAD_MODE);
          if (atrans == 0 && btrans == 1) launch MX_CMCT(RowMajor, Zn,  RowMajorAlign, fullLoad=A_FULL_LOAD_MODE);
        }
      } else { // format_x2 != NZ
        // 非NZ场景仍保留4种(transA, transB)组合
        if (kernel_type == NO_VEC_MMAPI) {
          dispatch 4 combos of (atrans,btrans) to MX_CMCT(..., fullLoad=0)
        } else if (kernel_type == NO_VEC_MMAPI_AL1_FULLLOAD) {
          dispatch 4 combos of (atrans,btrans) to MX_CMCT(..., fullLoad=A_FULL_LOAD_MODE)
        }
      }
    }
  } else {
    // 非MX路径（CUBE/其他模板）走原有分支
  }
}
```

## 1.3 PR 在这个文件的实质动作（伪代码视角）

```cpp
replace IS_MXFP8 -> IS_MX
add fp4_e2m1 into MX type set

if (format_x2 == NZ) {
  remove branches (atrans==1, btrans==0/1)
}

remove old fallback block under !IS_MXFP8
```

---

## 2) `block_mmad_mx.h`：搬运与步长伪代码

## 2.1 新增编译期开关

```cpp
IS_FP4   = (AType == fp4x2_e2m1_t)
MIN_STEP = IS_FP4 ? B4_MIN_STEP : B8_MIN_STEP
```

目的：把原来写死 FP8 的路径改成 FP4/FP8 共用框架。

## 2.2 L1 offset 计算（关键伪代码）

### fullLoadMode == 0

```cpp
for bufferId in [0 .. l1BufNum-1]:
  // B8: 用 half L1 空间切 ping-pong
  // B4: 由于单位差异，偏移换算不同
  // 目的：让 A/B 的 buffer 在 FP4 下也能落到正确地址
  l1Offset = IS_FP4 ? TOTAL_L1_SIZE * (bufferId & 1)
                    : (TOTAL_L1_SIZE >> 1) * (bufferId & 1)

  AOffset[bufferId] = l1Offset + aL1OneBuffer * (bufferId >> 1)
  BOffset[bufferId] = l1Offset + aL1OneBuffer * (l1BufNum >> 1) + bL1OneBuffer * (bufferId >> 1)

for scaleBuf in [0,1]:
  // FP4 对 scale 地址做 >>1，是因为相关 tensor 的寻址单位与 B8 不同
  scaleAOffset[scaleBuf] = IS_FP4
      ? ((BOffset[scaleBuf] + bL1OneBuffer * (l1BufNum >> 1)) >> 1)
      :  (BOffset[scaleBuf] + bL1OneBuffer * (l1BufNum >> 1))

  scaleBOffset[scaleBuf] = scaleAOffset[scaleBuf] + scaleAL1OneBuffer
  biasOffset[scaleBuf]   = scaleBOffset[scaleBuf] + scaleBL1OneBuffer
```

### fullLoadMode != 0

```cpp
AOffset[0] = IS_FP4
    ? (bL1OneBuffer*(l1BufNum>>1) + ((scaleBL1OneBuffer + biasL1OneBuffer) << 1))
    : (bL1OneBuffer*(l1BufNum>>1) +  (scaleBL1OneBuffer + biasL1OneBuffer))

scaleAOffset[0] = IS_FP4 ? ((AOffset[0] + aL1OneBuffer) >> 1)
                         :  (AOffset[0] + aL1OneBuffer)

b1Offset = max(scaleAOffset[0] + scaleAL1OneBuffer, TOTAL_L1_SIZE >> 1)
if (IS_FP4) b1Offset <<= 1
// b1Offset 在 FP4 下左移，保证 B buffer 起点仍按真实物理布局对齐

for bufferId in [0 .. l1BufNum-1]:
  BOffset[bufferId] = b1Offset*(bufferId & 1) + bL1OneBuffer*(bufferId >> 1)

for scaleBuf in [0,1]:
  scaleBOffset[scaleBuf] = IS_FP4
      ? ((BOffset[scaleBuf] + bL1OneBuffer*(l1BufNum>>1)) >> 1)
      :  (BOffset[scaleBuf] + bL1OneBuffer*(l1BufNum>>1))
  biasOffset[scaleBuf] = scaleBOffset[scaleBuf] + scaleBL1OneBuffer
```

## 2.3 A/B 拷入参数在 FP4 下缩放

### `CopyInA1`/`CopyInB1`

```cpp
nd2nz.dValue   = logical_d
nd2nz.srcDValue= logical_src_d

if (IS_FP4) {
  // FP4 数据更紧凑：同样逻辑长度对应更小的物理拷贝长度
  nd2nz.dValue    /= 2
  nd2nz.srcDValue /= 2
}

DataCopy(dstL1, srcGM, nd2nz)
```

### `CopyInB1WeightNz`

```cpp
blockLen  = logical_block_len
srcStride = logical_src_stride
if (IS_FP4) {
  // WeightNZ 路径同样要按 FP4 物理存储缩放
  blockLen  /= 2
  srcStride /= 2
}
DataCopyPad(dstL1, srcGM, blockLen, srcStride, ...)
```

## 2.4 `LoadData` 步长与补加载

```cpp
if (transpose_path) {
  if (tile_is_even_enough_for_dtype) {
    // 对齐好时，使用更高效的大步长
    step = align(...)
  } else {
    // 对齐不足时使用最小安全步长；PR后由 dtype 决定
    step = MIN_STEP   // PR前很多地方是 B8_MIN_STEP
  }
}

LoadData(...)

if (need_patch_load) {
  // 主 LoadData 无法完整覆盖时，做补加载兜底
  loadTimes = ceil(ceil(curKL0 / BLOCK_CUBE) / MIN_STEP)
  for i in [1 .. loadTimes-1]:
    mStart = MIN_STEP * i + baseStart
    LoadData(patch_dst_offset(i), ...)
}
```

## 2.5 Init 条件变化

```cpp
// A 路径
if (!(IS_FP4 && !transA)) {
  // 该条件不满足时才初始化，避免 FP4+特定布局下无效/冲突 init
  InitA1(...)
}
CopyInA1(...)

// B 路径
if (!(IS_FP4 && transB)) {
  // 同理，FP4+transB 组合下跳过 InitB1
  InitB1(...)
}
CopyInB1(...)
```

含义：某些 FP4 + 转置组合不再执行 Init，避免不必要/不匹配初始化。

## 2.6 L0 双缓冲 offset

```cpp
l0Offset = HALF_L0_SIZE * pingpong
if (IS_FP4) {
  // FP4 下修正双缓冲切换偏移，避免 L0 A/B 访问错位
  l0Offset = (HALF_L0_SIZE << 1) * pingpong
}
```

---

## 3) 两文件连起来看（一段总伪代码）

```cpp
if (apt: IsMxType(scale) && IS_MX) {
  launch QbmmMxBasicApiKernel(...)

  // kernel内部进入 BlockMmadMx
  IS_FP4 = (AType is fp4)
  choose MIN_STEP by dtype
  compute L1 offsets with FP4-aware convert
  copy A/B/Scale with FP4-aware params
  load L1->L0 with MIN_STEP
  mmad accumulate
  copy out
}
```

---

## 4) 一眼判断 PR 是否生效（检查点）

```cpp
check_1: APT里 IS_MX 是否包含 fp4_e2m1
check_2: NZ分支是否仅保留 ATRANS=0 组合
check_3: Block里是否使用 MIN_STEP 而非硬编码 B8_MIN_STEP
check_4: FP4分支是否对 dValue/srcDValue/blockLen/srcStride 做 /2
check_5: L0/L1 offset 在 FP4 下是否有对应 <<1 / >>1
```

