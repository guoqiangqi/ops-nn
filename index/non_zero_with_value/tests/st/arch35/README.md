# NonZeroWithValue Ascend 950 ST 补充设计

## 测试入口

`ttk_kernel_non_zero_with_value_st.csv` 通过 TTK Kernel 通路验证空输入、分核、UB 切分和浮点特殊值。用例名称中的 `_nonfinite` 触发 `tests/assets/golden.py` 的固定输入置换。每种浮点类型的 2×4 用例使用全 1 作为底值，再把前四项置为 NaN、正无穷、负无穷、负零。期望 count 为 7，有效坐标依次为 (0,0)、(0,1)、(0,2)、(1,0)、(1,1)、(1,2)、(1,3)。检查输入 dump 可以确认实际注入，也可以发现后端是否把 NaN 漏算或把负零计为非零。

`ttk_geir_non_zero_with_value_st.csv` 使用相同的 2×3 全 1 输入，分别显式设置、省略 dtype、省略 transpose 和同时省略两者。四条用例预期逐输出一致，count 为 6，index 和 count 均为 INT32。执行前部署包含新默认值的 OPP，默认值应从实际执行入口解析。

从 ops-test-kit 工作目录运行，`ST_DIR` 是本目录，`GOLDEN` 是本算子 `tests/assets/golden.py` 的绝对路径。

```bash
python3 -m ttk kernel -i "$ST_DIR/ttk_kernel_non_zero_with_value_st.csv" \
  --plugin "$GOLDEN" --compare binary --dump in,out --dump-format npy --run=1 --dl=0
python3 -m ttk geir -i "$ST_DIR/ttk_geir_non_zero_with_value_st.csv" \
  --plugin "$GOLDEN" --compare binary --run=1 --dl=0
```

## 参考切分参数与核对方法

参考参数取同算子的 Host Tiling UT 平台配置。coreNum=64，ubSize=253952 字节，vRegSize=256 字节。上板时根据设备的实际编译信息重算阈值，读取本轮 tiling 数据确认分支命中。

- 空输入进入 key=1000 的 null 路径。非空输入进入 key=1020 的 general 路径。
- 令 N=row×col，numPerCore=ceil(N/coreNum)，realCoreNum=ceil(N/numPerCore)，numTailCore=N-(realCoreNum-1)×numPerCore。
- 令 B 为输入 dtype 字节数。availUb=ubSize-2304-2304，bytesPerElem=3×B+16，vfElems=vRegSize/B。ubFactorNum 向下取到 vfElems 的整数倍，计算基数是 floor(availUb/bytesPerElem)。对齐结果为 0 时使用 vfElems。
- beforeNumO 向下取到 64 的整数倍，最小取 64。计数遍与输出遍分别以 ubFactorNum、beforeNumO 做除法，商是整轮数，余数是尾轮元素数。主核使用 numPerCore，尾核使用 numTailCore。
- 参考配置下 FLOAT32 的 ubFactorNum 和 beforeNumO 均为 8896。若设备参数不同，以实际 tiling 的商和余数归档。

| 用例 | 参考命中条件 |
| --- | --- |
| `nzv_empty` | N=0，null |
| `nzv_single_core`、`nzv_two_cores` | 非空时 1 个和 2 个实际核 |
| `nzv_core_boundary`、`nzv_tail_core` | 跨过 N=64。N=65 时 numPerCore=2，numTailCore=1 |
| `nzv_no_tail_core` | N=128，numPerCore 与 numTailCore 均为 2 |
| `nzv_ub_before_boundary` | N=569343，主核 8896 个元素并执行一整轮，尾核 8895 个元素并执行一尾轮 |
| `nzv_ub_exact_boundary` | N=569344，主核与尾核各 8896 个，计数和输出各一整轮 |
| `nzv_ub_after_boundary` | N=569345，主核 8897 个，计数和输出各一整轮加一个元素的尾轮 |

## 异常拒绝分层

执行异常用例时记录入口、图或回调返回状态、首条错误及其阶段。框架层错误需要从 GE 构图或框架日志中确认。直接调用 Host 回调可以证明该回调的校验，但不能证明框架入口会先到达哪一层。Golden 生成失败、输出声明不匹配导致的广播错误和比较失败单独记录。

| 场景 | 代表输入 | 用例执行与预期 |
| --- | --- | --- |
| 输入规格不在 OpDef 注册集合 | 例如 COMPLEX128 输入 | GE 入口按有效输入描述确认框架拒绝。需要单独核对 format 用例是否在 Normalize 或转布局后才进入算子，不能用 CSV 原始 format 猜测拒绝阶段 |
| 非 2D | rank=0 的标量。rank=1、rank=3 同一守卫 | 独立 InferShape 回调返回 GRAPH_FAILED 并上报 EZ0012。直接 Tiling 调用也有 rank 校验 |
| 元素数超过 INT32 上限 | [65536,65536] | 使用 TilingContextFaker，只构造描述和 tiling 缓冲区。Tiling 返回 GRAPH_FAILED 并上报 EZ0015 |
| transpose 显式为 false | 合法二维输入 | dtype 和 shape 合法时，直接 Tiling 返回 GRAPH_FAILED 并上报 EZ0026 |
| dtype 属性不等于 INT32 | dtype=0 | InferDataType 返回 GRAPH_FAILED 并上报 EZ0026。属性校验与输入 x 的 Tensor dtype 校验分开 |
| 合法容量上界 | [1,2147483647] | Host Tiling UT 验证接收和 tiling 参数。value 最大 shape 为 [2147483647]，index 最大 shape 为 [4294967294]。用例只构造描述，完整设备运行仍需足够显存及支持对应输出维度的测试工具 |

对应记录 8624、8638、8639、8640、8642、14184、14185、14187、14188。
