# 冲突解决报告

**合并方向**: `upstream/master` → `origin/master`  
**合并 commit**: `014ecafc9`  
**日期**: 2026-07-10

---

## 冲突汇总

共 2 个文件、4 处冲突，均为 upstream 引入 NHWC layout 支持和 DoCopyOut 重构导致。

| # | 文件 | 函数 | 冲突原因 |
|---|------|------|----------|
| 1 | `conv2d_small_kernel.h` | `LoadFmapL1` | upstream 加 NHWC 分支，我们加 group 偏移 |
| 2 | `conv2d_small_kernel.h` | `DoCopyOut` | upstream 将 DoCopyOut0/1 合并为模板函数，我们加 group 偏移 |
| 3 | `conv2d_small_kernel.h` | `DoCopyOut1` | upstream 删除（合并到 DoCopyOut），我们的版本需迁移 |
| 4 | `conv2d_small_kernel_parallelism.h` | `Process` | upstream 改 batchFmapOff 计算，我们加 group 偏移 |

---

## 逐条解决详情

### 冲突 1: `LoadFmapL1` — NCHW 分支集成 group 偏移

**upstream 变更**: 增加 `if constexpr (isNHWCin)` 分支 + `Nd2NzParams` NHWC 路径；NCHW 路径保持 `tiling_->cin`。  
**我们的变更**: 替换 `tiling_->cin` 为 `cinAligned_`，加 `paddedCin` / `groupFmapCinOff`。

**解决方案**: NHWC 分支保持 upstream 逻辑不变（group conv 非 NHWC 场景）；NCHW 分支集成我们的 group conv 偏移：

```cpp
} else {
    uint64_t batchFmapOff = static_cast<uint64_t>(batchIdx_) * paddedCin * hwIn;  // ← 我们的
    fmapGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ FmapT*>(x) + batchFmapOff + groupFmapCinOff * hwIn +  // ← 我们的
            static_cast<uint64_t>(hiLoadStart_) * orgWin_,
        cinAligned_ * hwIn);  // ← 我们的
    Dn2NzParams p; ...
    p.dValue = static_cast<uint32_t>(cinAligned_);  // ← 我们的
    ...
}
```

### 冲突 2 & 3: `DoCopyOut` 统一模板 — 集成 group 偏移

**upstream 变更**: `DoCopyOut0` + `DoCopyOut1` 合并为 `DoCopyOut<OutputT, FixpipeIdx>` 模板函数，增加 `isNHWCout` 布局切换。  
**我们的变更**: 两个函数各加了 `groupCoutOff`。

**解决方案**: 在统一模板函数的开头计算 `groupCoutOff`，然后分别在 NHWC/NCHW 分支加到 `nOutOff` 中：

```cpp
// 新增 group 偏移（我们的代码）
uint32_t groupCout = tiling_->cout / tiling_->groups;
uint32_t groupsPerCore = tiling_->groups / tiling_->groupDim;
uint64_t groupCoutOff = static_cast<uint64_t>(groupIdx_) * groupsPerCore * groupCout;

if constexpr (isNHWCout) {
    nOutOff = groupCoutOff + nIdx_ * sCo;           // ← NHWC 也加了
} else {
    nOutOff = groupCoutOff * hwOut + nIdx_ * sCo * hwOut;  // ← NCHW 加了
}
```

### 冲突 4: parallelism `Process` — group 偏移

**upstream 变更**: `batchFmapOff` 改为 `batchIdx * H * W * cin`。  
**我们的变更**: 使用 `paddedCin` + `groupFmapCinOff`，`filterGm` 加 `groupWtOff`。

**解决方案**: 保留我们的 group 偏移逻辑，因为 parallelism kernel 也需要 per-group GM 地址。

---

## 合并后 diff 统计

```
3 files changed, 75 insertions(+), 32 deletions(-)
```

| 文件 | 修改量 |
|------|--------|
| `conv2d_v2_base_tiling_tilingkey.cpp` | -1/+3 |
| `conv2d_small_kernel.h` | -27/+56 |
| `conv2d_small_kernel_parallelism.h` | -4/+16 |

---

## 风险点评估

1. **NHWC group conv 未经测试** — `isNHWCin=true` 分支未叠加 group 偏移（但 group conv 当前不使用 NHWC）
2. **DoCopyOut 的双输出路径** — `FixpipeIdx==1` 时 `yAddr` 指向 `extendParams->y1`，group 偏移逻辑一致，应无问题
3. **upstream 新增的 `DoCopyOut` 模板参数** — `CFG_ROW_MAJOR` / `CFG_COLUMN_MAJOR` 传参已确认正确
