import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def diag_embed_kernel(
    input_ptr,
    output_ptr,
    n,
    offset,
    output_size,
):
    """
    Kernel to create a diagonal matrix from a 1D input vector.
    Places input elements along the diagonal with specified offset.
    """
    pid = tl.program_id(0)
    
    # Each core handles a portion of the diagonal elements
    # For diag_embed, we need to process each element of the input vector
    # and place it at the correct position in the output matrix
    
    # Calculate diagonal position in output matrix
    if offset >= 0:
        # Upper diagonal: element i goes to [i, i + offset]
        row_start = pid
        col_start = pid + offset
    else:
        # Lower diagonal: element i goes to [i - offset, i]
        row_start = pid - offset
        col_start = pid
    
    # Only process if this core has valid work
    if pid < n:
        # Load one element from input
        x_ub = tl.alloc_ub(1, dtype=tl.float32)
        
        with tl.copyin():
            tl.load(input_ptr + pid, x_ub)
        
        # Store to output at diagonal position
        # Output is output_size x output_size matrix
        out_pos = row_start * output_size + col_start
        
        with tl.copyout():
            tl.store(output_ptr + out_pos, x_ub)


def diag_embed_host(x: torch.Tensor, output: torch.Tensor, offset: int = 0):
    """
    Host function for diag_embed operation.
    Creates a diagonal matrix from input vector x.
    """
    n = x.numel()
    
    # Calculate output matrix size
    # For offset >= 0: output is (n + offset) x (n + offset)
    # For offset < 0: output is (n - offset) x (n - offset)
    output_size = n + abs(offset)
    
    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    # Each core handles one diagonal element (one input element)
    n_cores = min(n, 16)  # Use at most 16 cores, or fewer if n is small
    
    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    # For diag_embed, each input element maps to one output element
    # No complex tiling needed - each core handles elements_per_core input elements
    elements_per_core = n // n_cores
    
    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    diag_embed_kernel[n_cores](
        x,
        output,
        n,
        offset,
        output_size,
    )
