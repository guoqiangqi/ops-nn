# QuantMaxV2 (first implementation)

Independent A5 operator under `quant/quant_max_v2`. It does not modify or call V1.

Inputs: `x`, optional `scale` (FP32), optional cumulative `group_list` (INT64). Outputs: `y`, `amax` (mandatory) and optional `y_scale` (FLOAT, dynamic mode only). Attributes: `round_mode`, `dst_type`, `dst_type_max`.

- `scale` present: static quantization with one x pass. `scale` is the multiplicative inverse of the conventional quantization scale.
- `scale` absent: dynamic quantization. The first pass computes per-core maxima; after `SyncAll`, each core merges the maxima for the groups it owns, derives `q = dst_type_max / amax` (zero for a zero group), and quantizes on a second pass. `y_scale[g] = amax[g] / dst_type_max`.
- `amax` is always emitted, one entry per group, with the same dtype as `x`. `y_scale` is emitted only in dynamic mode; static mode passes a null output.
- `group_list` absent: one group covers all of `x`. Empty groups have zero `amax`.
- `dst_type_max` is validated against the range the requested `dst_type` can represent: HIFLOAT8 32768, FLOAT8_E5M2 57344, FLOAT8_E4M3FN 448. A value outside that range is rejected rather than silently saturating `y`.

Python binding: `cann_ops_nn.quant_max`, returning `(y, amax, y_scale)`. `y_scale` is `None` in static mode.

The V1-derived test files in this directory have been migrated to the V2 interface. No A5 build or device run has been completed in this Windows environment; see `docs/quant_max_v2_review.md` for the outstanding verification work.
