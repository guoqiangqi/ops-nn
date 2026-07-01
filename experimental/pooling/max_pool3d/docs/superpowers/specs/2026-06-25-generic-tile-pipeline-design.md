# MaxPool3d Generic Tile Pipeline Design

## Goal

Add a reusable high-performance execution framework to the existing Ascend C
operator without removing the validated format, dtype, padding, dilation, and
scalar fallback paths.

## Architecture

Host tiling selects a strategy and emits explicit tile metadata. The kernel
dispatches eligible FP32/FP16 inputs to a tiled pipeline and keeps the current
paths as compatibility fallbacks.

The shared tiled path has three responsibilities:

1. Split output work into contiguous spatial tiles.
2. Load the complete input span needed by a tile once and reuse shifted views
   of that span for all overlapping output windows.
3. Use two queue slots so consecutive tiles can rotate through UB buffers
   without reallocating a single global scratch area.

NDHWC and NCDHW retain separate address adapters because their contiguous
dimensions differ. The scheduling, tile ownership, coordinate progression,
queue depth, and fallback policy remain shared.

## Host Tiling

`MaxPool3dTilingData` gains:

- `strategyId`
- `tileOutputW`
- `tileChannel`
- `tileInputW`
- `tilesPerCore`
- `bufferNum`

The host chooses tile sizes from dtype width, format, channel alignment, kernel
width, stride, dilation, output width, and a conservative UB budget. Block
selection uses tile count rather than raw output element count when the generic
tile strategy is active.

## Kernel

The optimized NDHWC path supports FP32 and FP16 when the complete W input span
and output tile fit in UB. One input span is copied for each KD/KH plane, then
shifted channel vectors are reduced into the output tile.

The optimized NCDHW path copies one contiguous input W span for each KD/KH
plane and reduces shifted W vectors. Coordinate division is performed once per
row tile; W coordinates advance by addition.

Unsupported layouts, unaligned transfers, oversized spans, BF16, and complex
tails retain their current paths.

## Safety

- Existing kernel ABI and operator registration do not change.
- Existing direct accuracy cases remain available.
- New fields are appended to the tiling structure.
- Strategy predicates reject any case that cannot be represented by contiguous
  aligned DataCopy operations.
- Old paths remain the source of truth for rejected cases.

## Verification

Local verification consists of the project static checker and source-level
invariants. Full compilation and accuracy/performance tests require the
Ascend 910B3 server toolchain.
