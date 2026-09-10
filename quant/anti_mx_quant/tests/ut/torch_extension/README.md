# AntiMxQuant torch extension migration tests

These tests call `torch.ops.cann_ops_nn.anti_mx_quant`. The eager golden cases
also assert that the dispatcher enters this operator's `builder.load()` so a
legacy-only wrapper cannot satisfy the migration checks.

| Path | Coverage |
| --- | --- |
| CPU oracle | FP4 E2M1/E1M2 nibble order and signs; E8M0 scale boundaries |
| Schema | Optional integers; omitted `src_type=292` versus explicit `src_type=None` selecting 296 |
| Meta/FakeTensor | FP8 and packed FP4 shapes; output dtype aliases; invalid axis, input dtype, scale dtype, rank and FP4 layout |
| NPU eager | Independent golden, FP8 noncontiguous view, FP4 1D/tiny input, nonzero storage offset, empty tensor and nondefault stream |
| Legacy comparison | Separate FP8/FP4/default/None cases when the installed torch_npu registers the old operator |
| GE converter | Actual graph registration, AntiMxQuant dtype/attributes, packed shape expression and uint8 scale Bitcast |
| NPU graph | FP8/FP4 graph output versus eager and independent golden |

The finite input values and powers-of-two scales are exactly representable in
FP16, BF16 and FP32; golden comparisons require `rtol=0, atol=0`. FP4 decodes the
low nibble as the even logical element and the high nibble as the odd element.
Scale bytes cycle through 125, 127 and 129 for nonidentity per-block scaling.

The default package is `cann_ops_nn`. Set `ANTI_MX_QUANT_TEST_PACKAGE` for a
single-operator vendor wheel; the dispatcher namespace remains `cann_ops_nn`.
The configured device defaults to `npu:0` and can be selected with
`ANTI_MX_QUANT_TEST_DEVICE`.

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yanzhi
source /home/yanzhi/Ascend/cann/set_env.sh
cd quant/anti_mx_quant/tests/ut/torch_extension
ANTI_MX_QUANT_TEST_PACKAGE=cann_ops_nn_anti python -m pytest -q -rs test_anti_mx_quant_torch_extension.py
```

For CPU/Meta-only validation, add `-k 'not npu and not graph'`. Running in this
test directory also avoids importing the source repository's category package
initializers during pytest setup.

A missing explicitly configured package is a failure. A missing default wheel,
absent NPU, unsupported SoC, missing legacy registration, or unimportable
torchair dependency is reported as a skip. Import failures in an installed
adapter, converter failures and NPU execution errors remain failures. The
legacy and graph skips cannot suppress successful independent golden cases.
