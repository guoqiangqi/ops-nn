# FusedWeightQuantMatmul

GEIR-only FP16 × INT4 per-group matmul with a VC implementation. The public
contract is registered in [the GEIR definition](op_graph/fused_weight_quant_matmul_proto.h).
There is no ACLNN API or Torch extension.

The Vector core unpacks INT4 and evaluates `(weight + antiquant_offset) *
antiquant_scale` in FP32, then converts to FP16. The Cube accumulates FP16
matmul in FP32. The final Vector step applies optional FP16 bias, optional ReLU,
and FP16 or INT8 conversion. UINT64 `quant_scale` already contains the output
scale and offset; the retained `quant_offset` input **must be absent**.

## Implementation and tests

| Component | Entry |
|---|---|
| GEIR inputs and attributes | [op_graph](op_graph/fused_weight_quant_matmul_proto.h) |
| Registration and platform selection | [OpDef](op_host/fused_weight_quant_matmul_def.cpp) |
| Shape and dtype inference | [inference](op_host/fused_weight_quant_matmul_infershape.cpp) |
| Validation and tiling | [tiling](op_host/fused_weight_quant_matmul_tiling.cpp) |
| Host/device ABI | [tiling data](op_kernel/fused_weight_quant_matmul_tiling_data.h) |
| VC pipeline and general group processing | [kernel](op_kernel/fused_weight_quant_matmul_vc.h) |
| Contiguous ND fast VF | [fast VF](op_kernel/fused_weight_quant_matmul_fast_vf.h) |
| Independent Golden, generated cases and GE execution | [test instructions](tests/README.md) |

Production registration is `mc62`, with the DAV_RESV capability check on the
host. Build with a target toolkit that supplies this platform:

```bash
bash build.sh --pkg --ops=fused_weight_quant_matmul --soc=mc62 --noaicpu -j8
```

A local toolkit without the `mc62` platform cannot validate the 1952 package.
The option `FWQM_ENABLE_950_TEST_CONFIG` explicitly enables 950/350
compatibility registration and a 1:2 physical launch with only one Vector
subblock active. Production uses a 1:1 launch. Compatibility tests are not
1952 execution evidence. For a local 950 test package, use the explicit opt-in
(the build script recreates the CMake cache):

```bash
FWQM_ENABLE_950_TEST_CONFIG=1 bash build.sh --pkg \
  --ops=fused_weight_quant_matmul --soc=ascend950 --noaicpu -j8
```

The current correctness baseline uses fixed Cube tiles of 32 × 128 × 128,
cyclic output tile assignment over at most 16 cores, two W slots and two L0
slots. It handles arbitrary valid group boundaries inside each K tile. This
baseline does not yet implement the complete MatmulV3 SWAT tiling and wider
load/multiple-consumption policy from the performance design; it must not be
used to claim that design's projected performance.
