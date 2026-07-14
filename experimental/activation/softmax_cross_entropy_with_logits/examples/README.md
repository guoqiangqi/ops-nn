# SoftmaxCrossEntropyWithLogits ACLNN Examples

Each `AclNNInvocation_*` directory is directly executable with `bash run.sh`. The examples use the CANN Toolkit ACLNN header and `libopapi.so`; the custom operator is discovered through `ASCEND_CUSTOM_OPP_PATH`.

```bash
bash -c 'source /path/to/cann/set_env.sh && DEVICE_ID=0 bash examples/AclNNInvocation_float32_1x1024/run.sh'
```

Run every case sequentially with independent logs and a CSV summary:

```bash
bash examples/run_all.sh
```

The data generator depends only on NumPy. It creates reproducible probability labels and stable log-softmax golden outputs for FP32, FP16, and BF16.
