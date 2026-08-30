# LpNormReduce 测试记录

## 验收范围

| 项目 | 内容 |
| --- | --- |
| 目标 SoC | Ascend950PR、Ascend950DT（DAV_3510 / arch35） |
| dtype / format | FLOAT16、FLOAT、BFLOAT16 / ND |
| rank | 0–8，含动态 shape/rank 和空 Tensor |
| 调用层 | GEIR、Kernel；无 aclnn |
| 旧链语义 | Reduce 只输出 `sum(abs(x)^p)` 等中间量，Update 再完成根运算和 epsilon 下限 |

`p=0/1/2/3/其他非负 int64/INT32_MAX/INT32_MIN`、轴规范化、keepdim、两类空 Tensor、
有限负 p 拒绝和无穷空归约拒绝均在 Host 或设备用例中覆盖。Reduce 的 `epsilon` 是 ABI 保留
属性，不参与数值计算。

## 编译、Host UT 与覆盖率

Ascend 950 Kernel 的 FP16、FP32、BF16 三种 release binary 均编译、打包和部署成功，打包产物与
vendor 目录中的三种 binary 逐文件一致。Host 定向回归共 37 例：25 个 tiling 用例和 12 个
shape/dtype 推导用例，37/37 PASS。

| 指标 | LpNormReduce | Reduce + Update 聚合 | 目标 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 行覆盖率 | 218/218 = 100% | 482/482 = 100% | >=80% | PASS |
| 函数覆盖率 | 24/24 = 100% | 37/37 = 100% | >=80% | PASS |

```bash
bash /tmp/lp_norm_local_cann_env.sh bash build.sh \
  --ops=lp_norm_reduce --soc=ascend950 --opkernel -j8

bash /tmp/lp_norm_local_cann_env.sh bash build.sh -u --ophost \
  --cov --soc=ascend950 --ops=lp_norm_reduce,lp_norm_update -j8
```

## 正式设备、A100 与 GEIR 结果

正式用例在结果产生前冻结并记录 manifest/SHA256；没有按结果筛除样本。性能采用 release binary
NPU 设备耗时和 A100 编译模式设备耗时，统计 `fold(G/N, 1.444)`。

| 验证项 | 用例数 | 结果 |
| --- | ---: | --- |
| release binary 泛化 | 1143 | 1143/1143 PASS，全部 `BINARY_MATCH`、memory OOB PASS；含原冻结 1138 例和可选属性缺省扩展 5 例 |
| NPU / CPU Golden / A100 三方精度 | 120 | 120/120 PASS，mare/mere/rmse 门槛通过 |
| NPU / A100 正式性能 | 200 | 200/200 PASS；均值 21.886405，中位数 4.962846，最小值 0.956558，最大值 655.393226 |
| GEIR 常量图 + 动态图通路 | 100 | 100/100 PASS；均值 4.962758，中位数 5.050047，最小值 0.847684，最大值 10.414021 |
| `p=0` 非空 ST 位级专项 | 9 | 9/9 PASS；`BIN_GOLD=100%`、`BINARY_MATCH`、OOB PASS |
| p=4 的 Inf/NaN 三 dtype 专项 | 3 | 3/3 PASS；release binary 与 OOB 均通过 |
| `p/axes/keepdim/epsilon` 缺省兼容专项 | 5 | release binary 5/5、GEIR 常量图/动态图 5/5 PASS；覆盖分别省略和四项同时省略 |
| 最新 TTK GEIR 定向兼容回归 | 1 | 常量图、动态图、release binary、cross-check 全部 PASS |
| `LpNormReduce -> LpNormUpdate` 完整旧链 | 7 | p=0/1/2/3/4/±inf 共 7/7 PASS |

`p=0` 是离散计数，专项必须显式使用 TTK CLI `--compare binary`；TTK 结果中的内部比较标准名为
`binary_equal`。该专项覆盖三种 dtype、尾块、大归约域和不同轴布局，不能用 CSV 容差字段替代。
一般浮点分支按 `ops-precision-standard` 的 mixed tolerance 验收。

设备回归使用的 TTK 分支为 `add_ops_onto_master`，SHA
`3f57a6abb3514d74a734a302f8e37f2cc780114c`。更新引入 GEIR compile-only 和调用方动态输出描述后，
相关 TTK 单元测试 43/43 PASS；随后两算子均完成最新版本定向 GEIR 回归。缺省属性专项还将三方
标杆的构造参数改为关键字专用，避免省略前置属性时被测试框架位置错绑。完整旧链显式设置 Reduce
和 Update 的输出 TensorDesc，可覆盖客户旧图直接固化该链路的调用方式。

```bash
# p=0 的 9 个非空 ST 点，必须使用位级比较
python3 -m ttk kernel \
  -i norm/lp_norm_reduce/tests/st/arch35/ttk_kernel_lp_norm_reduce_p0_exact_st.csv \
  -d=false -b=release --compare binary --run 3 --warmup false --seed 42 --pc=1 \
  --plugin norm/lp_norm_reduce/tests/assets

# 正式 GEIR 通路；用例文件、config 和输出路径见工作区 formal_validation/LpNormReduce
python3 -m ttk geir -i cases/invoke_geir_100_ttk.csv \
  -c=true -d=true -b=release --compare cross_check --xpu-perf \
  --run 3 --warmup false --seed 42 --pc=1 --task-prof=true \
  --config ttk.conf.yaml --plugin norm/lp_norm_reduce/tests/assets

# 完整旧链先由仓库官方 graph example 流程编译，再让 7 个场景在独立进程中执行
bash build.sh --run_example lp_norm_reduce graph \
  --example_name=lp_norm_legacy_chain --soc=ascend950
```

## 结论

- 主动兼容实现保持了旧 `LpNormReduce` 中间量语义，并由完整 Update 链路验证。
- Host、release binary、正式三方精度、性能、GEIR 静态/动态和完整旧链均通过。
- 本轮没有发生精度改码循环；优化后只执行受影响的必要定向回归。
