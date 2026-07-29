# ISSUE-002：多 soc 列表构建触发 cmake func.cmake:652 未加引号缺陷（共享构建系统）

- **发现阶段**：阶段二 Wave 1（A5 host+kernel 全量构建验证）
- **发现时间**：2026-07-28
- **严重级别**：中（有稳定 workaround，不阻塞 A5 开发）
- **归属**：共享构建系统（非 fused_sgd 算子代码），仓根 `cmake/func.cmake`

## 现象

在仓根用 `build.sh` 以**多 soc 列表**（`--soc=ascend910b,ascend910_93,ascend950`）执行全量/打包构建时失败：

```
cp: cannot stat '.../build/tbe/dynamic/*.py': No such file or directory
→ ascendc_bin_ascend910b_fused_sgd Error 1
```

## 根因链

1. `cmake/func.cmake:652` 的 `if(DEFINED ${cache_key})`，其中
   `cache_key="kernel_src_<op>_${ASCEND_COMPUTE_UNIT}"`。当 `ASCEND_COMPUTE_UNIT`
   为分号分隔的多值 `ascend910b;ascend910_93;ascend950` 时，`${cache_key}` 展开成多参数，
   `if(DEFINED ...)` 收到多参数触发 CMake 报错（全 op 配置下由无关算子 `gemm_v2` 先触发）。
2. autogen `aic-<soc>-ops-info.ini` 布局被破坏 → `ascendc_impl_build.py` 读不到 op-info
   → 不生成 `tbe/dynamic/fused_sgd.py` → kernel prepare 阶段 `cp *.py` 失败。
3. host/kernel 分离构建（`ENABLE_CREATE_LIB=FALSE`）时 fused_sgd 的 aclnnExc opdef 对象
   未编译（`No aclnnExc srcs, skip`），进一步导致 op_build 未产出 ops-info.ini。

## Workaround（已用于本次 A5 构建，未改任何源码/CMake）

按 soc **分别**执行 scoped 打包构建（单值 `ASCEND_COMPUTE_UNIT`，autogen 布局正确）：

```bash
bash build.sh --pkg --ops=fused_sgd --soc=ascend950    -j16
bash build.sh --pkg --ops=fused_sgd --soc=ascend910b   -j16
bash build.sh --pkg --ops=fused_sgd --soc=ascend910_93 -j16
```

三 soc 全链路（host → impl_gen → kernel → pkg）均一次通过。

## 建议修复（上游）

`cmake/func.cmake:652` 的 `if(DEFINED ${cache_key})` 对 `cache_key` 变量名加引号
/ 用 `if(DEFINED CACHE{...})` 或规范化 `ASCEND_COMPUTE_UNIT` 分隔，使多 soc 列表安全。
此为构建框架问题，不属 fused_sgd 算子范畴，建议转交构建系统维护方。
