"""Run on NPU after loading the rebuilt op-api library; repeat with the old library.

The empty-index out test uses a sentinel so a missing write fails deterministically.
This script does not install or select CANN libraries.
"""
import torch
import torch_npu


def check():
    count = 0
    for dtype in (torch.float32, torch.float16, torch.int32):
        for noncontiguous in (False, True):
            cpu = torch.arange(1, 16, dtype=dtype).reshape(5, 3)
            x = cpu.to("npu")
            if noncontiguous:
                x = x.t()
            expected = x.cpu().clone()
            for dim in (0, 1, -1, -2):
                for index_dtype in (torch.int64, torch.int32):
                    index = torch.empty(0, dtype=index_dtype, device="npu")
                    shape = list(x.shape)
                    shape[dim] = 0
                    source = torch.empty(shape, dtype=dtype, device="npu")
                    y = x.index_copy(dim, index, source)
                    assert torch.equal(y.cpu(), expected), (dtype, noncontiguous, dim, "functional")
                    assert y.data_ptr() != x.data_ptr(), "functional result aliases input"
                    # A transposed output explicitly covers strided destination copies.
                    out = torch.full((x.shape[1], x.shape[0]), -7, dtype=dtype, device="npu").t()
                    torch.index_copy(x, dim, index, source, out=out)
                    assert torch.equal(out.cpu(), expected), (dtype, noncontiguous, dim, "out")
                    z = x.clone()
                    z.index_copy_(dim, index, source)
                    assert torch.equal(z.cpu(), expected), "inplace changed self"
                    assert torch.equal(x.cpu(), expected), "functional call changed self"
                    count += 1
            # Nonempty-index control against CPU, also checking self preservation.
            index = torch.tensor([0], dtype=torch.int64)
            source = torch.full((1, x.shape[1]), -3, dtype=dtype)
            y = x.index_copy(0, index.to("npu"), source.to("npu"))
            assert torch.equal(y.cpu(), expected.index_copy(0, index, source))
            assert torch.equal(x.cpu(), expected)
    x = torch.empty((0, 3), device="npu")
    index = torch.empty(0, dtype=torch.int64, device="npu")
    assert x.index_copy(0, index, x).shape == x.shape
    torch.npu.synchronize()
    print(f"PASS: {count} empty-index combinations, nonempty controls and empty self")


if __name__ == "__main__":
    print(f"torch={torch.__version__}, torch_npu={torch_npu.__version__}")
    check()
