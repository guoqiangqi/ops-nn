import torch


def calculate_metrics(result, expected, rtol=1e-3, atol=1e-3):
    result_cpu = result.cpu() if result.device.type != "cpu" else result
    if result_cpu.dtype != expected.dtype:
        result_cpu = result_cpu.float()
        expected = expected.float()
    max_diff = (result_cpu - expected).abs().max().item()
    mean_diff = (result_cpu - expected).abs().mean().item()
    allclose = torch.allclose(result_cpu, expected, rtol=rtol, atol=atol)
    return {
        "max_diff": max_diff,
        "mean_diff": mean_diff,
        "allclose": allclose,
    }
