# AntiMxQuant torch extension migration tests

These tests call `torch.ops.cann_ops_nn.anti_mx_quant`. The eager golden cases
also assert that the dispatcher enters this operator's `builder.load()` so a
legacy-only wrapper cannot satisfy the migration checks.

| Path | Coverage |
| --- | --- |
| CPU oracle | FP4 E2M1/E1M2 nibble order and signs; E8M0 scale boundaries |
| Schema | Optional integers; omitted `src_type=292` versus explicit `src_type=None` selecting 296 |
| Meta/FakeTensor | FP8 and packed FP4 shapes; output dtype aliases; invalid axis, source/destination dtype, rank and FP4 shape overflow |
| NPU eager | Independent golden, FP8 noncontiguous view, FP4 1D/tiny/singleton input, nonzero storage offset, empty tensor and nondefault stream |
| Legacy comparison | Separate FP8/FP4/default/None cases when the installed torch_npu registers the old operator |
| GE converter | Actual graph registration, AntiMxQuant dtype/attributes, packed shape expression and uint8 scale Bitcast |
| NPU graph | Both FP8 formats, both FP4 formats, default/None/dtype aliases, FP4 offset and singleton shapes versus eager and independent golden |

The finite input values and powers-of-two scales are exactly representable in
FP16, BF16 and FP32; golden comparisons require `rtol=0, atol=0`. FP4 decodes the
low nibble as the even logical element and the high nibble as the odd element.
Scale bytes cycle through 125, 127 and 129 for nonidentity per-block scaling.

FP4 shapes in this suite describe packed `uint8` storage. A packed last
dimension of 1 is valid: `(1, 1)` unpacks to `(1, 2)`, and `(2, 1, 1)` unpacks
to `(2, 1, 2)`. The ACLNN constraint that the logical FP4 last dimension is
even does not require an even packed byte count.

The adapter directly wraps the original input: neither singleton stride
adjustments nor a nonzero-offset clone are applied. Upstream op-plugin fixed
the V1 packed-axis selection in commit `4f0d2f8c`; the installed
`torch_npu 2.12.0+git0a8af57` still has the older V1 behavior. Its V1 and V2
converters also mishandle nonzero FP4 offsets, producing incorrect values.
Both compatibility branches were removed at the user's request; all singleton
and offset cases remain unchanged and are not marked as skips or xfails.
`TASK_QUEUE_ENABLE=2` avoids the old singleton issue but does not fix offsets.
The full suite requires an upstream version containing both fixes to pass.

The default package is `cann_ops_nn`. Set `ANTI_MX_QUANT_TEST_PACKAGE` for a
single-operator vendor wheel; the dispatcher namespace remains `cann_ops_nn`.
The configured device defaults to `npu:0` and can be selected with
`ANTI_MX_QUANT_TEST_DEVICE`.

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yanzhi
source /home/yanzhi/Ascend/cann/set_env.sh
cd quant/anti_mx_quant/tests/ut/torch_extension
TASK_QUEUE_ENABLE=2 ANTI_MX_QUANT_TEST_PACKAGE=cann_ops_nn_anti \
TORCH_EXTENSIONS_DIR=/tmp/anti_mx_quant_ext_exec_release \
  python run_tests.py -q -rs -p no:cacheprovider
```

The runner changes to this test directory before invoking pytest, avoiding
the source repository's category package initializers. It tests the installed
wheel; rebuild and reinstall the wheel after adapter source changes.

For CPU/Meta-only validation, add `-k 'not npu and not graph'`. To require
TorchAir imports for graph tests, add `--require-graph`. In the supplied
`yanzhi` environment the bundled TorchAir still imports PyTorch's old
`hint_int` name; opt into the same `optimization_hint` alias used by the
supplied TorchAir source:

```bash
TASK_QUEUE_ENABLE=2 ANTI_MX_QUANT_TEST_PACKAGE=cann_ops_nn_anti \
TORCH_EXTENSIONS_DIR=/tmp/anti_mx_quant_ext_exec_release \
  python run_tests.py --torchair-hint-compat --require-graph -q -rs \
  -p no:cacheprovider \
  --junitxml=../../reports/torch_extension_results_no_fp4_workarounds_full.xml
```

On the current installation, a limited zero-offset FP8/FP4 eager/graph smoke
check can be run with the following explicit selection. This does not validate
the full matrix or the upstream offset fix:

```bash
TASK_QUEUE_ENABLE=2 ANTI_MX_QUANT_TEST_PACKAGE=cann_ops_nn_anti \
TORCH_EXTENSIONS_DIR=/tmp/anti_mx_quant_ext_exec_release \
  python run_tests.py --torchair-hint-compat --require-graph -q -rs \
  -p no:cacheprovider \
  -k '(test_npu_migrated_extension_matches_independent_golden or test_npu_graph_matches_eager_and_independent_golden) and (fp8_schema_defaults or fp4_e1_fp16)' \
  --junitxml=../../reports/torch_extension_results_no_fp4_workarounds_smoke.xml
```

The alias applies only to this test process and is installed before importing
TorchAir or the adapter. It changes no installed files or operator/converter
logic. A compatible TorchAir installation needs no compatibility flag.

Graph tests initialize the real GE runtime on the selected NPU through
`GeConcreteGraph` using the same default compiler options as `torch.compile`.
This must precede direct converter calls: otherwise the CANN compatibility
cache records missing OperatorFactory registrations before GE initialization
and can make later graph compilation fail in the same process. The tests
neither replace compatibility queries nor clear cached failures. GE
initialization and converter execution errors remain failures.

Nine structural converter cases run before six NPU graph cases in the full
suite. The numerical graph matrix is:

| Case | Packed/input shape | Output dtype |
| --- | --- | --- |
| FP8 E4M3FN, schema defaults | `(2, 70)` | BF16 |
| FP8 E5M2, source/output enum aliases | `(1, 33)` | FP16 |
| FP4 E2M1, nonzero storage offset | `(2, 35)` | BF16 |
| FP4 E1M2, native E8M0 scale | `(3, 35)` | FP16 |
| FP4 E2M1, explicit `None` | `(1, 1)` | BF16 |
| FP4 E2M1, singleton dimensions | `(2, 1, 1)` | FP32 |

The public execution macro selects different tensor conversion paths for task
queue modes 1 and 2. For a focused FP4 eager/stream check in a fresh V2 process,
reuse the same JIT directory:

```bash
TASK_QUEUE_ENABLE=2 ANTI_MX_QUANT_TEST_PACKAGE=cann_ops_nn_anti \
TORCH_EXTENSIONS_DIR=/tmp/anti_mx_quant_ext_exec_release \
  python run_tests.py --torchair-hint-compat -q -rs -p no:cacheprovider \
  -k 'not graph and not legacy and npu and (fp4 or stream)' \
  --junitxml=../../reports/torch_extension_results_no_fp4_workarounds_v2_fp4.xml
```

This selects seven independent golden checks, including the offset case that
fails on the current library. It also covers one-dimensional, tiny and
three-dimensional singleton FP4 tensors. After installing torch_npu with both
upstream fixes, set `TASK_QUEUE_ENABLE=1` to validate V1 and use a separate
result filename. Existing `*_current.xml` and `*_task_queue_2.xml` files record
the version with both compatibility branches; `*_no_singleton_compat_v2.xml`
records the version that still cloned offset views. These historical files
are not validation evidence for removing both branches.

A missing explicitly configured package is a failure. A missing default wheel,
absent NPU, unsupported SoC, missing legacy registration, or unimportable
TorchAir dependency is reported as a skip. With `--require-graph`, unavailable
TorchAir dependencies fail instead. The real GE initialization requires an
available supported NPU. Import failures in an installed adapter, converter
failures and NPU execution errors remain failures. The legacy and graph skips
cannot suppress successful independent golden cases.
