"""Load one prepared FP32 gate/beta tile with the original tail zeroing."""
from cannbotdsl import dtypes
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import update_mask, vdups, vmem_bar, vstore
from cannbotdsl.tensor import tile_slice

@jit
def load_prepared_fp32_tile(dst, src, tile_idx, column_idx, sequence_length, has_tail):
    rows, cols = dst.shape
    source = tile_slice(src, (rows, cols), (tile_idx, column_idx))
    if const_expr(has_tail):
        first = tile_idx * rows
        if first + rows <= sequence_length:
            mem_copy(dst, source)
        else:
            with vf(mode='simd'):
                for offset in range(0, rows * cols, 64):
                    mask, _ = update_mask(rows * cols - offset, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=mask)
                    vstore(dst, offset, zero, mask)
                vmem_bar('vst_vld')
            if first < sequence_length:
                valid = sequence_length - first
                mem_copy(dst[:valid, None], source[:valid, None])
    else:
        mem_copy(dst, source)
