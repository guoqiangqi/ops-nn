# LpNormUpdate 测试记录

## 验收范围

| 项目 | 内容 |
| --- | --- |
| 目标 SoC | Ascend950PR、Ascend950DT（DAV_3510 / arch35） |
| dtype / format | FLOAT16、FLOAT、BFLOAT16 / ND |
| rank | 0–8，含动态 shape/rank 和空 Tensor |
| 调用层 | GEIR、Kernel；无 aclnn |
| 旧链职责 | 对 Reduce 中间量执行 identity / sqrt / 正整数根，并应用 epsilon 下限 |

用例覆盖 `p=0/1/2/3/4/INT32_MAX/INT32_MIN/INT32_MAX+1/INT64_MAX`、完整 int64 属性、
identity/sqrt/power、epsilon 边界、负输入保护、标量、空 Tensor、尾块和多核。

## 编译、Host UT 与覆盖率

Ascend 950 Kernel 的 FP16、FP32、BF16 三种 release binary 均编译、打包和部署成功。Host 定向
回归共 13 例：10 个 tiling 用例和 3 个 shape/dtype 推导用例，13/13 PASS；注册用例实际调用并
校验空 `TilingParseForLpNormUpdate` 回调。

| 指标 | LpNormUpdate | Reduce + Update 聚合 | 目标 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 行覆盖率 | 264/264 = 100% | 482/482 = 100% | >=80% | PASS |
| 函数覆盖率 | 13/13 = 100% | 37/37 = 100% | >=80% | PASS |

```bash
bash /tmp/lp_norm_local_cann_env.sh bash build.sh \
  --ops=lp_norm_update --soc=ascend950 --opkernel -j8

bash /tmp/lp_norm_local_cann_env.sh bash build.sh -u --ophost \
  --cov --soc=ascend950 --ops=lp_norm_reduce,lp_norm_update -j8
```

## 正式设备、A100 与 GEIR 结果

正式用例在结果产生前冻结并记录 manifest/SHA256；没有按结果筛除样本。性能采用 release binary
NPU 设备耗时和 A100 编译模式设备耗时，统计 `fold(G/N, 1.444)`。

| 验证项 | 用例数 | 结果 |
| --- | ---: | --- |
| release binary 泛化 | 1003 | 1003/1003 PASS，全部 `BINARY_MATCH`、memory OOB PASS；含原冻结 1000 例和可选属性缺省扩展 3 例 |
| NPU / CPU Golden / A100 三方精度 | 108 | 108/108 PASS；105 个非空点 A100 device_us 为正，3 个空 Tensor 明确为 N/A |
| NPU / A100 正式性能 | 200 | 200/200 PASS；均值 5.471620，中位数 5.732270，最小值 0.992526，最大值 15.725600 |
| GEIR 常量图 + 动态图通路 | 100 | 100/100 PASS；均值 3.772949，中位数 3.910640，最小值 0.779902，最大值 12.194540 |
| p=4 的 Inf/NaN 三 dtype 专项 | 3 | 3/3 PASS；release binary 与 OOB 均通过 |
| `p/epsilon` 缺省兼容专项 | 3 | release binary 3/3、GEIR 常量图/动态图 3/3 PASS；覆盖分别省略和两项同时省略 |
| 最新 TTK GEIR 定向兼容回归 | 1 | 常量图、动态图、release binary、cross-check 全部 PASS |
| 作为完整旧链第二段 | 7 | p=0/1/2/3/4/±inf 共 7/7 PASS |

设备回归使用的 TTK 分支为 `add_ops_onto_master`，SHA
`3f57a6abb3514d74a734a302f8e37f2cc780114c`。更新引入 GEIR compile-only 和调用方动态输出描述后，
相关 TTK 单元测试 43/43 PASS；随后 Update 的代表点及 3 个缺省属性点在最新版本上完成常量图、
动态图、release binary 和 cross-check 回归。三方标杆构造参数采用关键字专用形式，省略前置 `p`
时不会被后置 `epsilon` 位置错绑。完整旧链显式设置 Update 输出 TensorDesc，证明其可作为历史链路第二段
直接执行，而不是只验证单算子 Kernel。

```bash
# 正式 GEIR 通路；用例文件、config 和输出路径见工作区 formal_validation/LpNormUpdate
python3 -m ttk geir -i cases/invoke_geir_100_ttk.csv \
  -c=true -d=true -b=release --compare cross_check --xpu-perf \
  --run 3 --warmup false --seed 42 --pc=1 --task-prof=true \
  --config ttk.conf.yaml --plugin norm/lp_norm_update/tests/assets

# Inf/NaN 三 dtype 定向回归
python3 -m ttk kernel -i cases/infnan_targeted_ttk.csv \
  -d=false -b=release --compare stat_rel_err --run 3 --warmup false --seed 42 --pc=1 \
  --config ttk.conf.yaml --plugin norm/lp_norm_update/tests/assets
```

## 结论

- Update 的 identity/sqrt/power、epsilon 和完整 int64 分支均由 Host 与设备用例覆盖。
- release binary、正式三方精度、性能、GEIR 静态/动态和完整旧链均通过。
- 本轮没有发生精度改码循环；只执行了必要的定向兼容回归。
