# MaxPool2dWithMask 自测说明

## 编译算子包

```bash
cd /path/to/ops-nn
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh --pkg --soc=ascend910b --experimental --ops=max_pool2d_with_mask
```

## 安装算子包

```bash
./build_out/cann-ops-nn-custom_linux-aarch64.run --install-path=/usr/local/Ascend/cann-9.1.0/opp --quiet
source /usr/local/Ascend/cann-9.1.0/opp/vendors/custom_nn/bin/set_env.bash
```

## 运行自测

`tests/test_runner.cpp` 读取任务提供的 `max_pool2d_with_mask_cases.json`，
对 153 个用例逐条生成输入、调用 `aclnnMaxPool2dWithMask` 执行，
并与内嵌的 C++ golden（与 `max_pool2d_with_mask_golden_func.py` 语义一致）对比
`out`（阈值 1e-5）与 `indices`（int32 argmax 精确匹配）。

```bash
mkdir -p /tmp/mpwm_test && cd /tmp/mpwm_test
VENDOR=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_nn
INC=/usr/local/Ascend/cann-9.1.0/aarch64-linux/include
g++ -O2 -std=c++17 <ops-nn>/experimental/pooling/max_pool2d_with_mask/tests/test_runner.cpp \
  -I $VENDOR/op_api/include -I $INC -I $INC/aclnnop \
  -I <ops-nn>/third_party/lib_cache/json/single_include \
  -L $VENDOR/op_api/lib -L /usr/local/Ascend/cann-9.1.0/lib64 \
  -lcust_opapi -lopapi_math -lascendcl -lnnopbase -lacl_op_compiler \
  -Wl,-rpath=$VENDOR/op_api/lib:/usr/local/Ascend/cann-9.1.0/lib64 \
  -o test_runner
./test_runner <cases.json 路径>
```

输出示例：`PASS=153 FAIL=0`。

## 精度/性能 case 说明

- 精度 case：`F001~F218`（float16 / float / bfloat16 × 3D/4D × kernel{2,3,7} × stride{1,2} × padding{0,1,3}）。
- 性能 case：以大 shape（如 `[1,3,224,224]`、`[32,512,7,7]`）为主，使用同一 runner 的耗时作为性能对比基准。
