# MatMulV3 Arch31 kernel

This directory owns the shipping Kirin9030 implementation for the declared
FP16 rank-2 `ND,ND -> ND` product contract. The repository host tiler owns its
280-byte tiling record, one-block launch decision, and workspace size.

The heavier numerical and performance qualification harness is maintained
outside the product repository. Shared changes to argument order, supported
shapes, transpose policy, tiling fields, workspace layout, or tolerance must be
ported deliberately to both implementations and validated on both routes.
