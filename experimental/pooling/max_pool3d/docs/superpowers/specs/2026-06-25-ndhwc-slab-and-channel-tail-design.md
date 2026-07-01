# MaxPool3d NDHWC Slab And Channel-Tail Design

## Goal

Extend the generic framework by data category rather than fixed test shape:

- small channels whose point width is below 32 bytes;
- non-aligned channels with an aligned vector body and scalar tail;
- very large NDHWC workloads that benefit from H/D window reuse.

## Routing

The existing routes remain unchanged for aligned medium workloads. The new
slab strategy is selected only when:

- NDHWC data is fully in bounds and uses FP32 or FP16;
- channel bytes are below 32, are not a multiple of 32, or the total output
  work exceeds the large-workload threshold;
- an output D/H/W tile and its required input slab both fit in one 32 KiB queue
  slot.

Small FP32 workloads continue using the legacy path.

## Packed UB Layout

Each spatial point uses an aligned channel stride:

```text
paddedChannel = align_up(channelBytes, 32) / dtypeBytes
```

Aligned inputs use row DataCopy. Non-aligned inputs are packed once into UB.
The aligned channel body uses vector Max; residual channels use UB scalar
updates. No scalar GM read is performed inside the pooling-window loop.

## Slab Reuse

Host searches divisor tiles for output D/H/W. The corresponding input slab is:

```text
tileInputD = (tileOutputD - 1) * strideD + (kernelD - 1) * dilationD + 1
tileInputH = (tileOutputH - 1) * strideH + (kernelH - 1) * dilationH + 1
tileInputW = (tileOutputW - 1) * strideW + (kernelW - 1) * dilationW + 1
```

One input slab is loaded and reused for every output point in that tile.
Two-dimensional tiles are naturally selected when a three-dimensional tile
does not fit UB.

## Safety

- Existing NDHWC W-Tile code is not modified.
- BF16 and padding cases keep their existing paths.
- Tile dimensions divide output dimensions, avoiding partial slab boundaries.
- Output cache-line ownership remains grouped for non-aligned channel rows.
